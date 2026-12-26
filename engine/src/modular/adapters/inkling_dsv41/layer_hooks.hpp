// SPDX-License-Identifier: MIT
#pragma once

// Host callbacks only. Native builds need neither the modular registry nor
// CUDA headers. Buffers are borrowed on the producing stream, never staged.
namespace shuntmod::adapters {
struct LayerHooks {
    virtual ~LayerHooks() = default;
    virtual void before_route(int layer, int visit, float* input, int rows, int dim, void* stream) = 0;
    virtual void after_layer(int layer, int visit, float* residual, int rows, int dim, void* stream) = 0;
};
} // namespace shuntmod::adapters
