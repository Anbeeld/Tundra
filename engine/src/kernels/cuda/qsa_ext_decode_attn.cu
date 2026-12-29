// SPDX-License-Identifier: MIT
#include "qsa_ext_attn_device.cuh"
#include <math_constants.h>

namespace strata::core {
namespace ext_attn {
template<bool KVarN>
__global__ void partial(const float* q, kernels::QsaAttnPools p, View s, const int* ids,
                        const int* steps, const int* committed_step, int cap, int page, float* scratch) {
    const int lane = threadIdx.x, h = blockIdx.y, kh = h/G, z = blockIdx.z;
    // Split groups advance steps independently but share the window's committed frontier.
    const auto sealed = kv_ext_kvarn_commit_boundary(committed_step[kernels::kStepPos],s.tail);
    steps += z*kernels::kStepCount;
    const int pos = steps[kernels::kStepPos];
    const int boundary = KVarN ? kv_ext_kvarn_attn_boundary(pos,s.tail) : kv_ext_std_attn_boundary(pos,s.tail);
    float query[8], rotated[8], acc[8]={};
#pragma unroll
    for (int i=0;i<8;++i) rotated[i]=query[i]=q[(z*heads+h)*256+i*32+lane];
    if constexpr (KVarN) hadamard(rotated);
    float m=-CUDART_INF_F, sum=0;
    const int stop = min(int(blockIdx.x+1)*64,steps[kernels::kStepWidth]);
    for (int j=blockIdx.x*64;j<stop;++j) {
        const int t=ids[size_t(z)*cap+j];
        if (t<0 || t>pos) continue;
        const bool cold=t<boundary && (!KVarN || t<sealed);
        size_t row=0;
        if (!KVarN && cold) {
            const int physical=p.page_table[t/page];
            if (physical<0) continue;
            row=(size_t(physical)*2+kh)*page+t%page;
        }
        float score=0, v[8];
#pragma unroll
        for (int i=0;i<8;++i) {
            const int d=i*32+lane;
            float k;
            if (!cold) {
                const auto* r=s.ring+(t%s.cap)*512+kh*256+d;
                k=float(*r);
                v[i]=float(r[s.cap*512]);
            } else if constexpr (KVarN) {
                k=tile(s.k,s.kb,t,kh,d);
                v[i]=tile(s.v,s.vb,t,kh,d);
            } else {
                k=standard(p,false,row,d);
                v[i]=standard(p,true,row,d);
            }
            score += k*(KVarN && cold ? rotated[i] : query[i]);
        }
        if (KVarN && cold) hadamard(v);
#pragma unroll
        for (int b=16;b;b/=2) score+=__shfl_xor_sync(0xffffffff,score,b);
        score *= 0.0625f;
        const float next=fmaxf(m,score), a=expf(m-next), w=expf(score-next);
        sum=sum*a+w;
        m=next;
#pragma unroll
        for (int i=0;i<8;++i) acc[i]=a*acc[i]+w*v[i];
    }
    auto* dst=scratch+((size_t(z)*heads+h)*gridDim.x+blockIdx.x)*258;
#pragma unroll
    for (int i=0;i<8;++i) dst[i*32+lane]=acc[i];
    if (!lane) { dst[256]=m; dst[257]=sum; }
}

__global__ void merge(const float* scratch, int chunks, float* out) {
    const int d=threadIdx.x;
    float m=-CUDART_INF_F, sum=0, acc=0;
    scratch+=size_t(blockIdx.x)*chunks*258;
    for (int j=0;j<chunks;++j,scratch+=258) {
        if (!scratch[257]) continue;
        const float next=fmaxf(m,scratch[256]), a=expf(m-next), b=expf(scratch[256]-next);
        acc=a*acc+b*scratch[d];
        sum=a*sum+b*scratch[257];
        m=next;
    }
    out[blockIdx.x*256+d]=sum ? acc/sum : 0;
}
}

bool qsa_ext_decode(const float* q, kernels::QsaAttnPools p, const int* ids, const int* steps,
                    int cap, int page, float* scratch, float* out, int n, void* stream,
                    const int* committed_step) {
    if (!committed_step) committed_step=steps;
    using namespace ext_attn;
    const auto& s=*p.ext;
    const auto& c=s.config;
    View view{(half*)s.ring,s.keys,s.values,s.ring_cap,c.pt_tokens,c.k_bits,c.v_bits};
    p.ext=nullptr;
    dim3 grid((cap+63)/64,heads,n);
    if (c.is_kvarn_codec())
        partial<true><<<grid,32,0,(cudaStream_t)stream>>>(q,p,view,ids,steps,committed_step,cap,page,scratch);
    else
        partial<false><<<grid,32,0,(cudaStream_t)stream>>>(q,p,view,ids,steps,committed_step,cap,page,scratch);
    if (cudaGetLastError()!=cudaSuccess) return false;
    merge<<<n*heads,256,0,(cudaStream_t)stream>>>(scratch,grid.x,out);
    return cudaGetLastError()==cudaSuccess;
}
}
