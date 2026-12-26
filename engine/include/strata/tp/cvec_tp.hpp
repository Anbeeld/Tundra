// SPDX-License-Identifier: MIT
#pragma once
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace strata::tp {
struct Cvec {
    const float* basis = nullptr;
    int rank = 0;
    float scale = 1.f;
};

// Apply on each rank after reduction, on that rank's current device and
// stream. Basis and state live on the same device. Addresses stay fixed.
void project_cvec(float* state, int rows, int width, Cvec cv, void* stream);

#if defined(__CUDACC__)
// Exactly 512 threads own one stream. Accumulate the whole projection
// from the original row, even for rank > 1. No scratch in global memory.
template<int Items>
__device__ __forceinline__ void project_cvec(float (&x)[Items], Cvec cv, float* partial) {
    float delta[Items] = {};
    const int i = threadIdx.x;
    for (int r = 0; r < cv.rank; ++r) {
        float dot = 0.f, u[Items];
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            u[j] = cv.basis[r * (Items * 512) + j * 512 + i];
            dot = __fmaf_rn(x[j], u[j], dot);
        }
#pragma unroll
        for (int m = 16; m; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        if (!(i & 31)) partial[i >> 5] = dot;
        __syncthreads();
        dot = (i & 31) < 16 ? partial[i & 31] : 0.f;
#pragma unroll
        for (int m = 16; m; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Items; ++j) delta[j] = __fmaf_rn(dot, u[j], delta[j]);
    }
#pragma unroll
    for (int j = 0; j < Items; ++j) x[j] = __fmaf_rn(-cv.scale, delta[j], x[j]);
}

#endif
}  // namespace strata::tp
