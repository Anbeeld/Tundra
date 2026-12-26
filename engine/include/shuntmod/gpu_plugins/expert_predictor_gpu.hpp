// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/gpu_plugins/control_bank_gpu.hpp"
#include <memory>

namespace shuntmod::experts { class TieredExpertStore; }
namespace shuntmod::gpu_plugins {

// GGUF v3: blk.<target>.weight [hidden,experts], or .w1.weight
// [hidden,rank] and .w2.weight [rank,experts]. Optional matching .bias
// vectors. F32, F16 and Q8_0 are independently selected by each tensor.
// expert_predictor.activation: silu (default), relu or linear.
// expert_predictor.lookahead, if present, must match the requested distance.
// Models with other naming conventions may specify the per-layer stems
// explicitly (without ".weight" / ".w1.weight" / ".w2.weight").
struct PredictorShape {
    int layers, hidden, experts, top_k;
    int lookahead = 1;
    std::vector<std::string> stems{};
    HiddenType input_type = HiddenType::FP32;
};

// One producer per rank. Store outlives predictor. Neither this object nor
// the caller may keep an unfenced ring pointer; use store.with_device_view
// or store.project for consumption so live readers pin the selected slot.
class ExpertPredictorGPU final : public plugins::IExpertPredictorPlugin {
public:
    ExpertPredictorGPU(const std::string& gguf, PredictorShape shape, experts::TieredExpertStore&);
    ~ExpertPredictorGPU() override;
    std::string_view name() const noexcept override { return "expertnet"; }
    int lookahead() const noexcept override;
    plugins::LayerSet trigger_layers() const noexcept override;
    plugins::ExpertPrediction on_layer_lookahead(int layer, const void* hidden, int rows, void* stream) override;
    ExpertPredictorGPU(const ExpertPredictorGPU&) = delete;
    ExpertPredictorGPU& operator=(const ExpertPredictorGPU&) = delete;
    // Enqueue a snapshot of a single residual row on compute. Optional hints
    // are dropped rather than blocking decode if both staging buffers are busy.
    bool predict(int layer, const void* hidden, HiddenType, cudaStream_t compute);
    // Optional explicit join: wait for all IDs to be submitted to the store,
    // then order the consumer after H2D completion, without a device-wide sync.
    void join(cudaStream_t consumer);
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
} // namespace shuntmod::gpu_plugins
