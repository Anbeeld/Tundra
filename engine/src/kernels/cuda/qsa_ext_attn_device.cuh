// SPDX-License-Identifier: MIT
#pragma once
#include "strata/core/kv_ext_runtime.hpp"
#include "strata/core/kv_kvarn.hpp"
#include <cuda_fp16.h>
#include <math_constants.h>

namespace strata::core::ext_attn {
constexpr int G = kCompiledGeometry.n_head / kCompiledGeometry.n_head_kv;
constexpr int heads = G*2;
struct View {
    const half* ring;
    const uint8_t *k, *v;
    int64_t cap, tail;
    int kb, vb;
};

// Each lane unpacks four consecutive channels. A slice row is word aligned,
// and a second word is needed only when the four codes straddle a word.
__device__ inline float4 unpack4(const uint8_t* pool, int bits, int t, int h, int slice, int lane) {
    const auto* p=pool+(size_t(t/128)*4+h*2+slice)*kvarn_slice_bytes(bits);
    const auto* header=(const half*)p;
    const int row=t%128, bit=lane*4*bits, shift=bit%32;
    const auto* words=(const unsigned*)(p+kKvarnHeaderBytes+row*16*bits)+bit/32;
    unsigned codes=words[0]>>shift;
    if (shift+4*bits>32) codes|=words[1]<<(32-shift);
    const unsigned mask=(1u<<bits)-1;
    const float lo=float(header[128+row]), step=float(header[256+row]);
    const half2* scales=(const half2*)header+lane*2;
    const float2 a=__half22float2(scales[0]), b=__half22float2(scales[1]);
    return make_float4(a.x*(lo+step*(codes&mask)), a.y*(lo+step*((codes>>bits)&mask)),
                       b.x*(lo+step*((codes>>(2*bits))&mask)), b.y*(lo+step*((codes>>(3*bits))&mask)));
}

// Each lane holds four channels per slice, separated by 32.
__device__ inline void hadamard(float* x) {
#pragma unroll
    for (int i=0; i<8; ++i) {
#pragma unroll
        for (int b=1; b<32; b*=2) {
            float y = __shfl_xor_sync(0xffffffff, x[i], b);
            x[i] = (threadIdx.x & b) ? y-x[i] : x[i]+y;
        }
    }
#pragma unroll
    for (int i=0; i<8; i+=4) {
        float a=x[i]+x[i+1], b=x[i]-x[i+1], c=x[i+2]+x[i+3], d=x[i+2]-x[i+3];
        x[i]=(a+c)*kvarn_detail::norm;
        x[i+1]=(b+d)*kvarn_detail::norm;
        x[i+2]=(a-c)*kvarn_detail::norm;
        x[i+3]=(b-d)*kvarn_detail::norm;
    }
}

__device__ inline float standard(const kernels::QsaAttnPools& p, bool v, size_t r, int d) {
    if (const auto* base = v ? p.v_q4 : p.k_q4) {
        const auto* block = base + (r*8+d/32)*18;
        const int code = (block[2+d%16] >> (4*((d/16)%2))) & 15;
        return (code-8)*float(*(const half*)block);
    }
    const auto code = (v ? p.v_q : p.k_q)[r*256+d];
    const auto scale = ((const half*)(v ? p.v_scale : p.k_scale))[r*4+d/64];
    return float(scale)*(kernels::qsa_pools_fp8(p) ? kernels::kv_fp8_to_f32<true>(uint8_t(code)) : float(code));
}

// Each producer warp stages one selected row. Paired prompt queries can share
// a slot only if both the token and its storage (ring vs pool) agree.
// Reserve room for 768 threads per SM in both geometries.
template<bool KVarN, int BQ>
__global__ __launch_bounds__(384*BQ, 2/BQ) void partial(
        const float* q, kernels::QsaAttnPools p, View s, const int* ids,
        const int* steps, const int* committed_step, int cap, int page, float* scratch, int n) {
    constexpr int R=8;
    __shared__ __align__(16) float rows[BQ*R][512];
    __shared__ int slots[BQ*R];
    const int lane=threadIdx.x%32, warp=threadIdx.x/32, kh=blockIdx.y;
    const int first=blockIdx.z*BQ, z=first+warp/G, h=kh*G+warp%G;
    const int pos=steps[first*kernels::kStepCount+kernels::kStepPos];
    const int width=steps[first*kernels::kStepCount+kernels::kStepWidth];
    const int width2=BQ==2 && first+1<n ? steps[(first+1)*kernels::kStepCount+kernels::kStepWidth] : 0;
    const int sealed=kv_ext_kvarn_commit_boundary(committed_step[kernels::kStepPos],s.tail);
    const int boundary=KVarN ? min(sealed,int(kv_ext_kvarn_attn_boundary(pos,s.tail))) :
                               int(kv_ext_std_attn_boundary(pos,s.tail));
    const int begin=blockIdx.x*64, stop=min(begin+64,max(width,width2));
    auto* dst=scratch+((size_t(min(z,n-1))*heads+h)*gridDim.x+blockIdx.x)*258;
    if (begin>=stop) {
        if (!lane && z<n) dst[257]=0;
        return;
    }
    float query[8], rotated[8], acc[8]={}, exact[8]={};
#pragma unroll
    for (int i=0;i<8;++i)
        rotated[i]=query[i]=q[(min(z,n-1)*heads+h)*256+i*32+lane];
    if constexpr (KVarN) hadamard(rotated);
    float m=-CUDART_INF_F, sum=0;
    // Both paths round the accumulator rescale before adding a weighted
    // value so prompt pairs and standalone decode agree bit for bit.
    // For a fully sealed split, coalesce all ID reads before the first
    // unpack. Each lane carries two IDs and broadcasts them as needed.
    bool all_cold=false;
    if constexpr (KVarN) {
        if (begin+64<=width && (BQ==1 || begin+64<=width2)) {
            const int* src=ids+size_t(first)*cap+begin+lane;
            const int a0=src[0], a1=src[32];
            const int b0=BQ==2 ? src[cap] : a0, b1=BQ==2 ? src[cap+32] : a1;
            all_cold=__all_sync(0xffffffff, unsigned(a0)<unsigned(boundary) &&
                unsigned(a1)<unsigned(boundary) && unsigned(b0)<unsigned(boundary) &&
                unsigned(b1)<unsigned(boundary));
            if (all_cold) {
                const unsigned same0=__ballot_sync(0xffffffff,a0==b0);
                const unsigned same1=__ballot_sync(0xffffffff,a1==b1);
#pragma unroll 1
                for (int base=0;base<64;base+=R) {
                    const unsigned same=(base<32 ? same0 : same1)>>(base%32);
                    const int id=warp<R ? (base<32 ? a0 : a1) : (base<32 ? b0 : b1);
                    const int t=__shfl_sync(0xffffffff,id,base%32+warp%R);
                    __syncthreads();
                    if (warp<R || (warp<BQ*R && !(same&(1u<<(warp%R))))) {
#pragma unroll
                        for (int slice=0;slice<2;++slice) {
                            auto* dst4=(float4*)rows[warp]+slice*32+lane;
                            dst4[0]=unpack4(s.k,s.kb,t,kh,slice,lane);
                            dst4[64]=unpack4(s.v,s.vb,t,kh,slice,lane);
                        }
                    }
                    __syncthreads();
#pragma unroll 1
                    for (int j=0;j<R;j+=4) {
                        float scores[4], next=m;
#pragma unroll
                        for (int u=0;u<4;++u) {
                            const int slot=j+u+((same>>(j+u))&1 ? 0 : warp/G*R);
                            float score=0;
#pragma unroll
                            for (int i=0;i<8;++i) score+=rows[slot][i*32+lane]*rotated[i];
#pragma unroll
                            for (int b=16;b;b/=2) score+=__shfl_xor_sync(0xffffffff,score,b);
                            scores[u]=score*0.0625f;
                            next=fmaxf(next,scores[u]);
                        }
                        const float scale=__expf(m-next);
                        m=next;
                        sum=__fmul_rn(sum,scale);
#pragma unroll
                        for (int i=0;i<8;++i) acc[i]=__fmul_rn(acc[i],scale);
#pragma unroll
                        for (int u=0;u<4;++u) {
                            const int slot=j+u+((same>>(j+u))&1 ? 0 : warp/G*R);
                            const float w=__expf(scores[u]-next);
                            sum+=w;
#pragma unroll
                            for (int i=0;i<8;++i) acc[i]+=w*rows[slot][256+i*32+lane];
                        }
                    }
                }
            }
        }
    }
    for (int base=all_cold ? stop : begin;base<stop;base+=R) {
        const int j=base+warp%R;
        const int t0=j<stop && j<width ? ids[size_t(first)*cap+j] : -1;
        int t=t0, limit=pos, cut=boundary;
        if (warp>=R) {
            t=j<stop && warp<BQ*R && j<width2 ? ids[size_t(first+1)*cap+j] : -1;
            if (width2) limit=steps[(first+1)*kernels::kStepCount+kernels::kStepPos];
            if constexpr (!KVarN) cut=kv_ext_std_attn_boundary(limit,s.tail);
        }
        const bool cold=t<cut;
        const bool reuse=warp>=R && t==t0 && t<=pos && cold==(t<boundary);
        int slot=t<0 || t>limit ? -1 : (reuse ? warp-R : warp);
        size_t row=0;
        if (!KVarN && slot>=0 && cold) {
            const int physical=p.page_table[t/page];
            if (physical<0) slot=-1;
            else row=(size_t(physical)*2+kh)*page+t%page;
        }
        __syncthreads();
        if (!lane && warp<BQ*R) slots[warp]=slot<0 ? -1 : slot+(cold && KVarN ? BQ*R : 0);
        if (warp<BQ*R && slot==warp) {
            if (!cold) {
                const auto* r=s.ring+(t%s.cap)*512+kh*256+lane;
#pragma unroll
                for (int i=0;i<8;++i) {
                    rows[warp][32*i+lane]=float(r[i*32]);
                    rows[warp][256+32*i+lane]=float(r[s.cap*512+i*32]);
                }
            } else if constexpr (KVarN) {
#pragma unroll
                for (int slice=0;slice<2;++slice) {
                    auto* dst4=(float4*)rows[warp]+slice*32+lane;
                    dst4[0]=unpack4(s.k,s.kb,t,kh,slice,lane);
                    dst4[64]=unpack4(s.v,s.vb,t,kh,slice,lane);
                }
            } else {
#pragma unroll 2
                for (int i=0;i<8;++i) {
                    const int d=i*32+lane;
                    rows[warp][d]=standard(p,false,row,d);
                    rows[warp][256+d]=standard(p,true,row,d);
                }
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int j=0;j<R;j+=4) {
            // Four independent dot products amortize the online rescaling.
            float scores[4], next=m;
            int tags[4];
#pragma unroll
            for (int u=0;u<4;++u) {
                int tag=tags[u]=slots[warp/G*R+j+u];
                float score=-CUDART_INF_F;
                if (tag>=0) {
                    const bool transformed=KVarN && tag>=BQ*R;
                    const float* r=rows[tag%(BQ*R)]+lane;
                    score=0;
#pragma unroll
                    for (int i=0;i<8;++i) score+=r[i*32]*(transformed ? rotated[i] : query[i]);
#pragma unroll
                    for (int b=16;b;b/=2) score+=__shfl_xor_sync(0xffffffff,score,b);
                    score*=0.0625f;
                }
                scores[u]=score;
                next=fmaxf(next,score);
            }
            if (next==-CUDART_INF_F) continue;
            const float a=__expf(m-next);
            sum=__fmul_rn(sum,a);
            m=next;
#pragma unroll
            for (int i=0;i<8;++i) {
                acc[i]=__fmul_rn(acc[i],a);
                exact[i]*=a;
            }
#pragma unroll
            for (int u=0;u<4;++u) {
                const int tag=tags[u];
                if (tag<0) continue;
                const float w=__expf(scores[u]-next);
                sum+=w;
                const float* v=rows[tag%(BQ*R)]+256+lane;
#pragma unroll
                for (int i=0;i<8;++i) {
                    if (KVarN && tag>=BQ*R) acc[i]+=w*v[i*32];
                    else exact[i]+=w*v[i*32];
                }
            }
        }
    }
    if (z>=n) return;
    if constexpr (KVarN) hadamard(acc);
#pragma unroll
    for (int i=0;i<8;++i) dst[i*32+lane]=acc[i]+exact[i];
    if (!lane) { dst[256]=m; dst[257]=sum; }
}

__global__ void merge(const float*, int, float*);
}

namespace strata::core {
template<int BQ>
inline bool grouped(const float* q, kernels::QsaAttnPools p, const int* ids, const int* steps,
                    int cap, int page, float* scratch, float* out, int n, void* stream,
                    const int* committed_step) {
    if (!committed_step) committed_step=steps;
    using namespace ext_attn;
    const auto& s=*p.ext;
    const auto& c=s.config;
    View view{(half*)s.ring,s.keys,s.values,s.ring_cap,c.pt_tokens,c.k_bits,c.v_bits};
    p.ext=nullptr;
    dim3 grid((cap+63)/64,2,(n+BQ-1)/BQ);
    if (c.is_kvarn_codec())
        partial<true,BQ><<<grid,32*G*BQ,0,(cudaStream_t)stream>>>(q,p,view,ids,steps,committed_step,cap,page,scratch,n);
    else
        partial<false,BQ><<<grid,32*G*BQ,0,(cudaStream_t)stream>>>(q,p,view,ids,steps,committed_step,cap,page,scratch,n);
    if (cudaGetLastError()!=cudaSuccess) return false;
    merge<<<n*heads,256,0,(cudaStream_t)stream>>>(scratch,grid.x,out);
    return cudaGetLastError()==cudaSuccess;
}
}
