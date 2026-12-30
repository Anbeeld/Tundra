// SPDX-License-Identifier: MIT
#include "strata/core/on_device.hpp"
#include "qsa_ext_attn_device.cuh"
#include <math_constants.h>

namespace strata::core {
namespace ext_attn {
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
    const OnDevice on(p.ext->device);
    return grouped<1>(q,p,ids,steps,cap,page,scratch,out,n,stream,committed_step);
}
}
