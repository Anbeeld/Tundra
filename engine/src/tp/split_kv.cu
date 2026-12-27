// SPDX-License-Identifier: MIT
#include "strata/tp/split_kv.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>

namespace strata::tp {
namespace {
constexpr int threads = 128;
__global__ void post_softmax(float* dst, const float* values, const float* stats,
                             size_t v, size_t m) {
    for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<v+m; i+=size_t(gridDim.x)*blockDim.x)
        dst[i]=i<v ? values[i] : stats[i-v];
}
__global__ void gather(const uint4* lat, const uint4* pe, int nl, int nr, int capacity,
                       const int* positions, int rows, const int* prefix, int count,
                       uint4* local_lat, uint4* local_pe, int* slots) {
    const int width=prefix ? count+rows : capacity;
    const int i=blockIdx.x*(threads/32)+threadIdx.x/32, lane=threadIdx.x%32;
    if (i>=width) return;
    const int p=prefix ? (i<count ? prefix[i] : positions[i-count]) : i;
    const bool valid=p>=0 && p<capacity && p<=positions[rows-1];
    if (prefix) for (int t=lane;t<rows;t+=32)
        slots[t*width+i]=valid && p<=positions[t] ? i : -1;
    if (!valid) return;
    for (int j=lane;j<nl;j+=32) local_lat[size_t(i)*nl+j]=lat[size_t(p)*nl+j];
    for (int j=lane;j<nr;j+=32) local_pe[size_t(i)*nr+j]=pe[size_t(p)*nr+j];
}

__global__ void append(PositionShard dst, const uint4* lat, const uint4* pe, const int* positions,
                       int rows, const int* selected, int count, int* lengths, int* list) {
    __shared__ int begin, end, reset;
    const bool sparse=dst.present && selected && !dst.metadata_only;
    if (!threadIdx.x) {
        const int base = positions[0], last = positions[rows-1] + 1;
        const int cursor = dst.committed>=0 ? dst.committed : dst.cursors[blockIdx.x];
        // A negative cursor denotes an incomplete sparse prefix. Switching
        // back to dense attention requires a complete rebuild.
        const int old = cursor>=0 ? cursor : (sparse ? ~cursor : 0);
        reset = sparse && (cursor>=0 || old>base);
        // The same CTA owns these vector indices on every replay. Refresh
        // all stripes after a rewind, including a rewind into a partial tile.
        const int start = sparse ? base : (old>base ? 0 : old);
        begin = (start + dst.ranks - 1 - dst.rank) / dst.ranks;
        end = min(dst.capacity, (last + dst.ranks - 1 - dst.rank) / dst.ranks);
        if (dst.committed<0) dst.cursors[blockIdx.x] = sparse ? ~base : base;
    }
    __syncthreads();
    const int i = blockIdx.x * threads + threadIdx.x;
    if (reset) for (int j=i; j<1+(dst.capacity-1)/32; j+=threads*kv_stripes)
        dst.present[j]=0;
    const int n = dst.latent_bytes / 16, w = n + dst.rotary_bytes / 16;
    for (int j=i; !dst.metadata_only && j<(end-begin)*w; j+=threads*kv_stripes) {
        const int local = begin + j/w, p = local*dst.ranks + dst.rank, k = j%w;
        if (k<n) static_cast<uint4*>(dst.latent)[local*n+k] = lat[p*n+k];
        else static_cast<uint4*>(dst.rotary)[local*(w-n)+k-n] = pe[p*(w-n)+k-n];
    }
    const int lane = threadIdx.x & 31;
    for (int t=i/32; t<rows; t+=threads*kv_stripes/32) {
        const int len = positions[t]+1;
        if (!lane) lengths[t] = min(dst.capacity,(len + dst.ranks - 1 - dst.rank) / dst.ranks);
        if (!selected) continue;
        int used = 0;
        for (int s=0; s<count; s+=32) {
            int p = s+lane<count ? selected[t*count+s+lane] : -1;
            bool keep = p>=0 && p<len && p%dst.ranks == dst.rank;
            unsigned mask = __ballot_sync(0xffffffffu,keep);
            if (keep) list[t*count+used+__popc(mask & ((1u<<lane)-1))] = p/dst.ranks;
            used += __popc(mask);
        }
        for (int s=used+lane; s<count; s+=32) list[t*count+s] = -1;
    }
}

// Consume the compacted rank-local lists. One warp claims each unique
// prefix row, even when several queries select it. Readers on the same
// stream wait for every producer by kernel completion. Never tag the
// speculative tail, which append refreshes on every graph replay.
__global__ void materialize(PositionShard dst, const uint4* lat, const uint4* pe,
                            const int* positions, const int* list, int total) {
    const int lane=threadIdx.x%32;
    const int i=blockIdx.x*(threads/32)+threadIdx.x/32;
    if (i>=total) return;
    int row=-1;
    if (!lane) {
        const int j=list[i];
        if (j>=0 && j<dst.capacity && j*dst.ranks+dst.rank<positions[0]) {
            const unsigned mask=1u<<(j%32);
            if (!(atomicOr(dst.present+j/32,mask)&mask)) row=j;
        }
    }
    row=__shfl_sync(0xffffffffu,row,0);
    if (row<0) return;
    const int p=row*dst.ranks+dst.rank;
    const int nl=dst.latent_bytes/16, nr=dst.rotary_bytes/16;
    for (int j=lane;j<nl;j+=32)
        static_cast<uint4*>(dst.latent)[size_t(row)*nl+j]=lat[size_t(p)*nl+j];
    for (int j=lane;j<nr;j+=32)
        static_cast<uint4*>(dst.rotary)[size_t(row)*nr+j]=pe[size_t(p)*nr+j];
}

// A packet folds local split-K tiles first. Pack leaves the denominator
// separate so that no partial result is divided and then rescaled again.
template<bool Pack>
__global__ void combine(const float* values, const float* stats, const float* sinks,
                        int parts, int width, int queries, int rows, float* out) {
    const int q = blockIdx.x, i = threadIdx.x;
    const int packet_stride = queries*(width+2);
    const int source_stride = Pack ? width : packet_stride;
    const int stat_stride = Pack ? 2 : packet_stride;
    const float* base = values + q*(Pack ? parts : 1)*width;
    const float* md = stats + q*(Pack ? parts : 1)*2;
    __shared__ float weight[32], inv;
    if (i<32) {
        float den = i<parts ? md[i*stat_stride+1] : 0.f;
        float m = den>0.f ? md[i*stat_stride] : -INFINITY;
        float hi = m;
        for (int d=16; d; d/=2) hi=fmaxf(hi,__shfl_xor_sync(0xffffffffu,hi,d));
        const float sink = sinks ? sinks[q/rows] : -INFINITY;
        hi=fmaxf(hi,sink);
        float w = den>0.f ? __expf(m-hi) : 0.f;
        weight[i] = w;
        den *= w;
        for (int d=16; d; d/=2) den+=__shfl_xor_sync(0xffffffffu,den,d);
        if (!i) {
            if (Pack) {
                out[queries*width+q*2] = hi;
                out[queries*width+q*2+1] = den;
                inv = 1.f;
            } else {
                if (sink != -INFINITY) den+=__expf(sink-hi);
                inv = den>0.f ? 1.f/den : 0.f;
            }
        }
    }
    __syncthreads();
    const int dest = Pack ? q : (q%rows)*(queries/rows)+q/rows;
    for (int k=i; k<width; k+=blockDim.x) {
        float sum = 0.f;
        for (int s=0; s<parts; ++s)
            if (weight[s]!=0.f) sum+=weight[s]*base[s*source_stride+k];
        out[dest*width+k] = sum*inv;
    }
}
} // namespace

cudaError_t gather_window(const void* latent, const void* rotary, int latent_bytes, int rotary_bytes,
                          int capacity, const int* positions, int rows, const int* prefix, int count,
                          void* local_latent, void* local_rotary, int* slots, cudaStream_t stream) {
    if (!latent || !rotary || !positions || !local_latent || !local_rotary || rows<=0 ||
        capacity<=0 || latent_bytes<=0 || rotary_bytes<=0 || (latent_bytes|rotary_bytes)%16 ||
        (prefix ? (!slots || count<1 || count>INT_MAX/rows-rows) : count!=0)) return cudaErrorInvalidValue;
    const int n=prefix ? count+rows : capacity;
    gather<<<1+(n-1)/(threads/32),threads,0,stream>>>(static_cast<const uint4*>(latent),
        static_cast<const uint4*>(rotary),latent_bytes/16,rotary_bytes/16,capacity,positions,rows,
        prefix,count,static_cast<uint4*>(local_latent),static_cast<uint4*>(local_rotary),slots);
    return cudaPeekAtLastError();
}

cudaError_t update_position_shard(PositionShard dst, const void* latent, const void* rotary,
                                  const int* positions, int rows, const int* selected, int count,
                                  int* lengths, int* list, cudaStream_t stream) {
    if (!latent || !rotary || (!dst.metadata_only && (!dst.latent || !dst.rotary)) ||
        (dst.committed<0 && !dst.cursors) || !positions || !lengths ||
        dst.rank<0 || dst.rank>=dst.ranks || dst.capacity<1 || rows<1 || dst.latent_bytes<=0 ||
        dst.rotary_bytes<=0 || (dst.latent_bytes|dst.rotary_bytes)%16 ||
        (dst.present && dst.committed>=0) || (selected && (!list || count<1 || count>INT_MAX/rows)))
        return cudaErrorInvalidValue;
    append<<<kv_stripes,threads,0,stream>>>(dst,static_cast<const uint4*>(latent),
        static_cast<const uint4*>(rotary),positions,rows,selected,count,lengths,list);
    if (dst.present && selected && !dst.metadata_only) {
        const int total=rows*count;
        materialize<<<1+(total-1)/(threads/32),threads,0,stream>>>(dst,
            static_cast<const uint4*>(latent),static_cast<const uint4*>(rotary),positions,list,total);
    }
    return cudaPeekAtLastError();
}

cudaError_t pack_softmax(const float* parts, const float* stats, int splits, int width,
                         int queries, float* packet, cudaStream_t stream) {
    if (!parts || !stats || !packet || splits<1 || splits>32 || queries<1 || width<1)
        return cudaErrorInvalidValue;
    combine<true><<<queries,256,0,stream>>>(parts,stats,nullptr,splits,width,queries,1,packet);
    return cudaPeekAtLastError();
}

cudaError_t exchange_softmax(const float* values, const float* stats, int source,
                             int ranks, int width, int queries, float* const* inbox,
                             cudaStream_t stream) {
    if (!values || !stats || !inbox || source<0 || source>=ranks ||
        (ranks!=2 && ranks!=4) || width<=0 || queries<=0 || queries%ranks)
        return cudaErrorInvalidValue;
    const size_t n=queries/ranks, v=n*width;
    for (int hop=0; hop<ranks; ++hop) {
        const int d=source^hop;
        if (!inbox[d]) return cudaErrorInvalidValue;
        float* dst=inbox[d]+source*(v+2*n);
        cudaPointerAttributes attr{};
        auto err=cudaPointerGetAttributes(&attr,dst);
        if (err!=cudaSuccess) return err;
        if (attr.devicePointer) {
            const int blocks=int(std::min<size_t>(65535,1+(v+2*n-1)/threads));
            post_softmax<<<blocks,threads,0,stream>>>(static_cast<float*>(attr.devicePointer),
                                                      values+d*v,stats+d*2*n,v,2*n);
            err=cudaPeekAtLastError();
        } else {
            // With peer access disabled the runtime stages peer DMA via
            // host memory. Do not invalidate an active capture on this path.
            cudaStreamCaptureStatus capture{};
            if ((err=cudaStreamIsCapturing(stream,&capture))!=cudaSuccess) return err;
            if (capture!=cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
            int device;
            if ((err=cudaGetDevice(&device))!=cudaSuccess) return err;
            err=cudaMemcpyPeerAsync(dst,attr.device,values+d*v,device,v*sizeof(float),stream);
            if (err!=cudaSuccess) return err;
            err=cudaMemcpyPeerAsync(dst+v,attr.device,stats+d*2*n,device,2*n*sizeof(float),stream);
        }
        if (err!=cudaSuccess) return err;
    }
    return cudaSuccess;
}

cudaError_t merge_softmax(const float* packets, int ranks, int width, int heads, int rows,
                          const float* sinks, float* output, cudaStream_t stream) {
    if (!packets || !output || ranks<1 || ranks>32 || rows<1 || heads<1 || width<1)
        return cudaErrorInvalidValue;
    combine<false><<<heads*rows,256,0,stream>>>(packets,packets+heads*rows*width,sinks,
                                                ranks,width,heads*rows,rows,output);
    return cudaPeekAtLastError();
}
} // namespace strata::tp
