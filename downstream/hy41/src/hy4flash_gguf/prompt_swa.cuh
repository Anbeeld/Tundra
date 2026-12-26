// SPDX-License-Identifier: MIT
#pragma once
#include "pgemm/dense_gemm.hpp"
#include "strata/hy41/attention.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <stdexcept>

namespace strata::hy41_flash::peer::prompt_swa {
constexpr int width=512, rotary=64, pitch=width+rotary;

template<int Inner>
static __global__ void pack_rows(const float* x,__half* out,int h,int m) {
    const int row=blockIdx.x;
    const int src=Inner==192 ? ((row%m)*h+row/m)*256 : row*Inner;
    for (int j=threadIdx.x;j<Inner;j+=blockDim.x) out[row*Inner+j]=__float2half_rn(x[src+j]);
}

// Both products read a different matrix per head. Keep the absorbed
// queries and the output of the value product in head-major order.
template<int Inner,int Cols>
inline bool product(pgemm::DenseGemm& gemm,const float* x,const void* weights,int type,int h,int m,
                    float* out,void* scratch,size_t bytes,cudaStream_t s) {
    if (!pgemm::dequant_supported(type) || size_t(h)*Inner*(m+Cols)*2>bytes) return false;
    auto* rows=static_cast<__half*>(scratch);
    auto* image=reinterpret_cast<uint16_t*>(rows+size_t(h)*m*Inner);
    if (!pgemm::dequant_f16(type,weights,0,h*Cols,Inner,image,s)) return false;
    pack_rows<Inner><<<h*m,256,0,s>>>(x,rows,h,m);
    if (!gemm.batched(image,true,Inner,rows,m*Inner,out,m*Cols,h,m,Cols,Inner,1.f,Cols*Inner))
        throw std::runtime_error("TP per-head projection");
    return true;
}

// Gather the two query planes just once, in token order for each head.
static __global__ void queries(const float* latent,const float* rope,__half* dst,int heads,int tokens) {
    const int r=blockIdx.x;
    const int index=(r%tokens)*heads+r/tokens;
    for (int c=threadIdx.x;c<pitch;c+=blockDim.x)
        dst[r*pitch+c]=__float2half_rn(c<width ? latent[r*width+c] : rope[index*rotary+c-width]);
}

// The oldest key for row zero becomes key zero. Padding at either end
// never reads a stale ring slot. The value product reuses columns 0..511.
static __global__ void keys(const signed char* latent,const __half* pe,__half* dst,
                            int base,int mask,int tokens) {
    const int r=blockIdx.x, p=base-width+1+r, slot=p&mask;
    const auto* row=latent+slot*544;
    const auto* scales=reinterpret_cast<const __half*>(row+width);
    for (int c=threadIdx.x;c<pitch;c+=blockDim.x) {
        __half v=__float2half_rn(0.f);
        if (p>=0 && p<base+tokens)
            v=c<width ? __float2half_rn(float(row[c])*__half2float(scales[c/32])) :
                        pe[slot*rotary+c-width];
        dst[r*pitch+c]=v;
    }
}

template<bool Max>
static __device__ float fold(float v) {
    __shared__ float group[4];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    for (int d=16;d;d/=2) {
        const float b=__shfl_xor_sync(0xffffffffu,v,d);
        v=Max ? fmaxf(v,b) : v+b;
    }
    if (!lane) group[warp]=v;
    __syncthreads();
    v=Max ? fmaxf(fmaxf(group[0],group[1]),fmaxf(group[2],group[3])) :
            (group[0]+group[1])+(group[2]+group[3]);
    return v;
}

static __global__ void normalize(const float* scores,const float* sinks,__half* prob,
                                 int base,int rows,int keys) {
    const int i=blockIdx.x, t=i%rows, off=i*keys;
    const float sink=sinks ? sinks[i/rows] : -INFINITY;
    const int left=max(t,width-1-base);
    float x[4], top=sink;
    // The visible span is at most 512 even if the rectangular GEMM spans
    // a much larger union. Store zero in its prefix and causal tail.
    #pragma unroll
    for (int j=0;j<4;++j) {
        const int k=t+threadIdx.x+128*j;
        x[j]=k>=left ? scores[off+k] : -INFINITY;
        top=fmaxf(top,x[j]);
    }
    top=fold<true>(top);
    float sum=0.f;
    #pragma unroll
    for (int j=0;j<4;++j) {
        x[j]=__expf(x[j]-top);
        sum+=x[j];
    }
    const float inv=1.f/(fold<false>(sum)+__expf(sink-top));
    for (int k=threadIdx.x;k<t;k+=128) prob[off+k]=__float2half_rn(0.f);
    for (int k=t+width+threadIdx.x;k<keys;k+=128) prob[off+k]=__float2half_rn(0.f);
    #pragma unroll
    for (int j=0;j<4;++j) prob[off+t+threadIdx.x+128*j]=__float2half_rn(x[j]*inv);
}

// For a long prompt, K and V can be materialized once per key instead
// of projecting each query into latent space and projecting it back.
constexpr int channels=256, plain=channels-rotary, step=256;
inline size_t expanded_floats(int h,int m) {
    const size_t q=size_t(m)*h, keys=m+width+15;
    // Retain Q, rotary Q and Y. Reuse Q as the FP32 output of PV
    // after the complete query tile has been packed into half precision.
    return q*(576+channels/2) + keys*(pitch/2+h*channels) +
           std::max(size_t(h)*width*channels/2,size_t(h)*step*(step+width)*3/2);
}

static __global__ void expand_queries(const float* q,const float* rope,__half* packed,int h,int m) {
    const int r=blockIdx.x, c=threadIdx.x, src=(r%m)*h+r/m;
    const float x=c<plain ? q[src*channels+c] : rope[src*rotary+c-plain];
    packed[r*channels+c]=__float2half_rn(x);
}

static __global__ void expand_rotary(const __half* image,__half* k,int keys) {
    const int r=blockIdx.x;
    k[r*channels+plain+threadIdx.x]=image[(r%keys)*pitch+width+threadIdx.x];
}

inline void expanded(pgemm::DenseGemm& gemm,float* arena,const float* rope,const void* lat,
                     const void* pe,int base,int mask,int h,int m,const float* sinks,
                     const void* kb,int kt,const void* vb,int vt,float* y,cudaStream_t s) {
    const size_t q=size_t(h)*m;
    const int count=m+width+15, stride=count*channels;
    auto* packed=reinterpret_cast<__half*>(arena+q*576);
    auto* image=packed+q*channels;
    auto* key=image+size_t(count)*pitch;
    auto* val=key+size_t(h)*stride;
    auto* weight=reinterpret_cast<uint16_t*>(val+size_t(h)*stride);
    expand_queries<<<q,channels,0,s>>>(arena,rope,packed,h,m);
    keys<<<count,256,0,s>>>(static_cast<const signed char*>(lat),
        static_cast<const __half*>(pe),image,base,mask,m);
    if (!pgemm::dequant_f16(kt,kb,0,h*width,plain,weight,s) ||
        !gemm.expand_heads(weight,false,image,pitch,key,channels,h,count,plain,width))
        throw std::runtime_error("TP prompt key expansion");
    expand_rotary<<<count*h,rotary,0,s>>>(image,key,count);
    if (!pgemm::dequant_f16(vt,vb,0,h*channels,width,weight,s) ||
        !gemm.expand_heads(weight,true,image,pitch,val,channels,h,count,channels,width))
        throw std::runtime_error("TP prompt value expansion");
    auto* scores=reinterpret_cast<float*>(weight);
    auto* prob=reinterpret_cast<__half*>(scores+size_t(h)*step*(step+width));
    for (int t=0;t<m;t+=step) {
        const int rows=std::min(m-t,step), cols=(rows+width+14)&~15;
        if (!gemm.batched(key+t*channels,true,channels,packed+t*channels,m*channels,
                          scores,rows*cols,h,rows,cols,channels,1.f/16,stride))
            throw std::runtime_error("TP expanded score GEMM");
        normalize<<<rows*h,128,0,s>>>(scores,sinks,prob,base+t,rows,cols);
        if (!gemm.batched(val+t*channels,false,channels,prob,rows*cols,
                          arena+t*channels,m*channels,h,rows,channels,cols,1.f,stride))
            throw std::runtime_error("TP expanded value GEMM");
    }
    mla_unpack_queries(arena,y,channels,h,m,s);
}

struct WindowLayout {
    int step, columns;
    bool direct, fits;
};

inline WindowLayout plan(int h,int m,int vt,size_t room,bool batched_value) {
    // The projected queries occupy at most 1088 floats per head and row.
    // Once converted, reuse the absorbed FP32 plane for the value result.
    const size_t q=size_t(m)*h;
    const int n=std::min(m,m>=2048 ? 128 : 256), k=(n+width+14)&~15;
    const auto need=q*(1088+pitch/2)+size_t(m+width+15)*pitch/2+size_t(h)*n*k*3/2;
    const bool direct=batched_value && pgemm::dequant_supported(vt) &&
        q*1088+size_t(h)*256*(m+256)<=room;
    return {n,k,direct,need<=room && (direct || q*(1088+512+256)+mla_absorb_scratch_bytes(512,m,h)/4+4<=room)};
}

inline bool apply(pgemm::DenseGemm& gemm,float* arena,size_t room,float* qa,const float* rope,
                  const void* lat,const void* pe,int base,int mask,int h,int m,const float* sinks,
                  const void* vb,int vt,float* y,cudaStream_t s,bool batched_value) {
    const auto layout=plan(h,m,vt,room,batched_value);
    if (!layout.fits) return false;
    const size_t q=size_t(m)*h;
    const int n=layout.step, k=layout.columns;
    auto* packed=reinterpret_cast<__half*>(arena+q*1088);
    auto* matrix=packed+q*pitch;
    auto* scores=reinterpret_cast<float*>(matrix+(m+width+15)*pitch);
    auto* prob=reinterpret_cast<__half*>(scores+size_t(h)*n*k);
    queries<<<q,256,0,s>>>(qa,rope,packed,h,m);
    keys<<<m+width+15,256,0,s>>>(static_cast<const signed char*>(lat),
        static_cast<const __half*>(pe),matrix,base,mask,m);
    for (int t=0;t<m;t+=n) {
        const int rows=std::min(m-t,n), cols=(rows+width+14)&~15;
        if (!gemm.batched(matrix+t*pitch,true,pitch,packed+t*pitch,m*pitch,
                          scores,rows*cols,h,rows,cols,pitch,1.f/16))
            throw std::runtime_error("TP window score GEMM");
        normalize<<<rows*h,128,0,s>>>(scores,sinks,prob,base+t,rows,cols);
        if (!gemm.batched(matrix+t*pitch,false,pitch,prob,rows*cols,
                          qa+t*width,m*width,h,rows,width,cols,1.f))
            throw std::runtime_error("TP window value GEMM");
    }
    auto* rows=arena+q*1088;
    if (layout.direct) {
        // The initial QB result is dead. Its 256 floats per row end
        // before the output plane, so this transpose cannot alias it.
        if (!product<512,256>(gemm,qa,vb,vt,h,m,arena,rows,(room-q*1088)*4,s))
            throw std::runtime_error("TP value projection layout");
        mla_unpack_queries(arena,y,256,h,m,s);
        return true;
    }
    auto* product=rows+q*512;
    mla_unpack_queries(qa,rows,512,h,m,s);
    mla_absorb(rows,vb,vt,512,512,256,h,m,product,product+q*256,s);
    mla_unpack_queries(product,y,256,h,m,s);
    return true;
}
} // namespace strata::hy41_flash::peer::prompt_swa
