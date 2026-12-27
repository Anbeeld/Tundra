// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/core/execution_config.hpp"
#include "shuntmod/plugins/plugin_api.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <vector>

namespace shuntmod::gpu_plugins {

enum class HiddenType : int {
    FP32 = plugins::kHiddenF32, FP16 = plugins::kHiddenF16, BF16 = plugins::kHiddenBF16
};

// Construct on each rank's CUDA device. Pass {0, global_width} for a
// replicated residual or the precise [offset, offset+width) of a TP shard.
// Layer ranges are inclusive. The bank must outlive captured graphs.
class ControlBankGPU final : public plugins::IControlVectorPlugin {
public:
    ControlBankGPU(const plugins::ControlBank&, int offset = 0, int width = 0);
    ControlBankGPU(const std::vector<core::ControlVecSpec>& vectors, int layers,
                   int global_width, int offset = 0, int width = 0);
    ~ControlBankGPU() override;
    std::string_view name() const noexcept override { return "controlbank"; }
    plugins::LayerSet layers() const noexcept override;
    void on_layer_residual(int layer, void* hidden, int rows, int dim, int dtype, void* stream) override;
    ControlBankGPU(const ControlBankGPU&) = delete;
    ControlBankGPU& operator=(const ControlBankGPU&) = delete;
    bool covers(int layer) const noexcept;
    cudaError_t apply(int layer, void* hidden, HiddenType type, int rows,
                      size_t row_stride, cudaStream_t stream) const;
private:
    struct Slot { size_t offset; int rank; };
    void upload(const std::vector<float>&);
    int width_;
    int device_ = -1;
    std::vector<Slot> slots_;
    float* slab_ = nullptr;
};
} // namespace shuntmod::gpu_plugins
