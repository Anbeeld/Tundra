// SPDX-License-Identifier: MIT
#include "glimmer_kv_ext.hpp"
#include "../kernels/cuda/kv_ext_fwht.cuh"
#include <cuda_bf16.h>

namespace strata::glimmer {
namespace {
using namespace core::kvarn_detail;
constexpr int pitch = N+1;
constexpr int shared_bytes = (N*pitch+2*N)*sizeof(float);

__global__ void encode_glimmer(GlimmerLayerKvExt a, const int* pos, int rows, bool seal) {
    if (a.error && *a.error) return;
    const int base = pos ? max(0,*pos-a.cfg.tail)/128 : a.committed_groups;
    const int first = seal && pos ? max(0,*pos-*a.accepted-a.cfg.tail)/128 : base;
    const int end = pos ? (seal ? base : max(0,*pos+rows-1-a.cfg.tail)/128)
                        : max(0,rows-a.cfg.tail)/128;
    const int group = first+blockIdx.x;
    if (group >= end) return;
    const int side = blockIdx.y, head = blockIdx.z;
    const int bits = side ? a.cfg.v : a.cfg.k;
    const int slot = seal ? group%a.groups : int(blockIdx.x);
    // Select scalar parameters so indexing a member array never materializes
    // a thread-local copy of the entire layer descriptor.
    void* input = side ? a.exact[1] : a.exact[0];
    auto dst = (seal ? (side ? a.tiles[1] : a.tiles[0])
                     : (side ? a.preview[1] : a.preview[0])) +
               (size_t(slot)*2+head)*core::kvarn_slice_bytes(bits);
    extern __shared__ float x[];
    float* rs = x+N*pitch;
    float* cs = rs+N;
    const int t = threadIdx.x;
    float* row = x+t*pitch;
    for (int i=0;i<N;++i) {
        const int offset = ((group*N+i)%a.ring*2+head)*N+t;
        x[i*pitch+t] = a.accepted ? float(static_cast<__nv_bfloat16*>(input)[offset])
                                : float(static_cast<half*>(input)[offset]);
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

cudaError_t init_ext_encoder() {
    return cudaFuncSetAttribute(encode_glimmer,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
}

cudaError_t encode_ext(GlimmerLayerKvExt a, const int* pos, int rows, cudaStream_t s) {
    if (!a.groups) return cudaSuccess;
    const int count = pos ? (rows+126)/128 : a.boundary(rows)-a.committed_groups;
    if (count>0)
        encode_glimmer<<<dim3(count,2,2),128,shared_bytes,s>>>(a,pos,rows,!pos);
    return cudaGetLastError();
}
}
