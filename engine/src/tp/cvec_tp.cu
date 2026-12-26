// SPDX-License-Identifier: MIT
#include "strata/tp/cvec_tp.hpp"
#include <stdexcept>

namespace strata::tp {
namespace {
template<int Items>
__global__ void project_rows(float* state, Cvec cv) {
    __shared__ float partial[16];
    float x[Items];
    auto* row = state + size_t(blockIdx.x) * Items * 512 + threadIdx.x;
#pragma unroll
    for (int j = 0; j < Items; ++j) x[j] = row[j * 512];
    project_cvec(x, cv, partial);
#pragma unroll
    for (int j = 0; j < Items; ++j) row[j * 512] = x[j];
}
}

void project_cvec(float* state, int rows, int width, Cvec cv, void* stream) {
    if (!cv.rank) return;
    if (!state || !cv.basis || rows < 1 || cv.rank < 0 || width % 512)
        throw std::invalid_argument("invalid TP control vector");
    const auto s = static_cast<cudaStream_t>(stream);
#define STRATA_PROJECT(N) case N * 512: project_rows<N><<<rows, 512, 0, s>>>(state, cv); break
    switch (width) {
        STRATA_PROJECT(1); STRATA_PROJECT(2); STRATA_PROJECT(3); STRATA_PROJECT(4);
        STRATA_PROJECT(5); STRATA_PROJECT(6); STRATA_PROJECT(7); STRATA_PROJECT(8);
        STRATA_PROJECT(9); STRATA_PROJECT(10); STRATA_PROJECT(12); STRATA_PROJECT(14);
        STRATA_PROJECT(16);
        default: throw std::invalid_argument("unsupported TP control vector width");
    }
#undef STRATA_PROJECT
}
}  // namespace strata::tp
