// SPDX-License-Identifier: MIT
#define NC_KV_ENCODER_ONLY
#include "nc_kv_codec.cuh"
#include "../kernels/cuda/kv_ext_fwht.cuh"
#include <cuda_bf16.h>

namespace strata::nemochonk::nc_kv {
namespace {
using namespace core::kvarn_detail;
constexpr int pitch = N+1;
constexpr int shared_bytes = (N*pitch+2*N)*sizeof(float);

__global__ void encode_tiles(State a) {
    const int group = a.committed_groups + blockIdx.x;
    const int side = blockIdx.y, slice = blockIdx.z;
    const int bits = side ? a.cfg.v : a.cfg.k;
    const B* input = side ? a.ev : a.ek;
    auto dst = (side ? a.pv : a.pk) + (size_t(blockIdx.x)*2+slice)*core::kvarn_slice_bytes(bits);
    extern __shared__ float x[];
    float* rs = x+N*pitch;
    float* cs = rs+N;
    const int t = threadIdx.x;
    float* row = x+t*pitch;
    for (int i=0;i<N;++i) {
        const size_t offset = size_t((group*N+i)%a.ring)*256+slice*N+t;
        x[i*pitch+t] = float(input[offset]);
    }
    __syncthreads();
    fwht_cuda(row);
    rs[t] = 1;
    __syncthreads();
    for (int j=0;j<16;++j) {
        cs[t] = fit(x+t,pitch,rs);
        __syncthreads();
        rs[t] = fit(row,1,cs);
        __syncthreads();
    }
    cs[t] = store_half(dst,t,cs[t]);
    __syncthreads();
    pack_row(row,cs,t,bits,dst);
}

}

cudaError_t init_encoder() {
    return cudaFuncSetAttribute(encode_tiles,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
}

void encode(State a, int count, cudaStream_t stream) {
    encode_tiles<<<dim3(count,2,2),128,shared_bytes,stream>>>(a);
}
}
