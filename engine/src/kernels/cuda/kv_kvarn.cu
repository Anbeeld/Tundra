// SPDX-License-Identifier: MIT
#include "kv_ext_fwht.cuh"

namespace strata::core {
namespace {
using namespace kvarn_detail;
constexpr int stride = N + 1;
constexpr int scratch_bytes = (N * stride + 2 * N) * sizeof(float);

__global__ void encode_slice(const float* input, uint8_t* dst, int dim, int bits, int iters) {
    extern __shared__ float x[];
    float* rows = x + N * stride;
    float* cols = rows + N;
    const int t = threadIdx.x;
    float* row = x + t * stride;
    input += blockIdx.x * N;
    dst += blockIdx.x * kvarn_slice_bytes(bits);
    for (int i = 0; i < N; ++i) x[i*stride+t] = input[i*dim+t];
    __syncthreads();
    fwht_cuda(row);
    rows[t] = 1;
    __syncthreads();
    for (int j = 0; j < iters; ++j) {
        cols[t] = fit(x+t, stride, rows);
        __syncthreads();
        rows[t] = fit(row, 1, cols);
        __syncthreads();
    }
    cols[t] = store_half(dst, t, cols[t]);
    __syncthreads();
    pack_row(row, cols, t, bits, dst);
}
}  // namespace

cudaError_t kv_kvarn_encode_slices_cuda(const float* input, uint8_t* dst, int head_dim,
                                        int bits, int iters, cudaStream_t stream) {
    if (!input || !dst || !kvarn_tile_bytes(head_dim, bits) || (iters != 8 && iters != 16))
        return cudaErrorInvalidValue;
    const auto status = cudaFuncSetAttribute(encode_slice, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             scratch_bytes);
    if (status != cudaSuccess) return status;
    encode_slice<<<head_dim / N, N, scratch_bytes, stream>>>(input, dst, head_dim, bits, iters);
    return cudaGetLastError();
}
}  // namespace strata::core
