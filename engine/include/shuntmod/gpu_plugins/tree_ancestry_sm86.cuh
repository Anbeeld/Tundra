// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace shuntmod::gpu_plugins {

// A row attends to itself and all its ancestors. The root is row zero.
// A zero mask denotes a malformed parent chain, never an attention row.
template<class Bits>
__device__ __forceinline__ Bits ancestry(const int* parent, int row) {
    static_assert(std::is_same_v<Bits, uint8_t> || std::is_same_v<Bits, uint16_t> ||
                  std::is_same_v<Bits, uint32_t>);
    uint32_t bits = 0;
    while (row > 0) {
        bits |= 1u << row;
        int next = parent[row];
        if (next < 0 || next >= row) return 0;
        row = next;
    }
    return parent[0] == -1 ? Bits(bits | 1u) : Bits(0);
}

template<class Bits>
__global__ void ancestry_kernel(const int* parent, int rows, Bits* masks) {
    int row = threadIdx.x;
    if (row < rows) masks[row] = ancestry<Bits>(parent, row);
}

template<class Bits>
cudaError_t build_ancestry(const int* parent, int rows, Bits* masks, cudaStream_t stream) {
    if (!parent || !masks || rows < 1 || rows > 16 || rows > int(8 * sizeof(Bits)))
        return cudaErrorInvalidValue;
    ancestry_kernel<<<1, 32, 0, stream>>>(parent, rows, masks);
    return cudaGetLastError();
}
} // namespace shuntmod::gpu_plugins
