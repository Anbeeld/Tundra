// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/parallel/parallel_engine.hpp"

namespace shuntmod::parallel::detail {
struct Channels {
    int n;
    strata::tp::Worker* worker[4];
    float* scratch[4];
    cudaStream_t select(int i) const;
    void fork() const;
    void barrier() const;
    void join() const;
};

// All transfers are issued as stores on the source device: peer DMA nodes
// cannot be captured on all supported CUDA runtimes.
void post(void* dst, const void* src, size_t bytes, cudaStream_t stream);
void sum(float* data, const float* inbox, int n, int rank, int count, cudaStream_t stream);
} // namespace shuntmod::parallel::detail
