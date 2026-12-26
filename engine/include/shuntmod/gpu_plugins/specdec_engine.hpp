// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/core/execution_config.hpp"
#include "shuntmod/plugins/plugin_api.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace shuntmod::gpu_plugins {

// Device arrays, in topological row order. Root is the already emitted token.
// Target logits are [rows, vocab], conditioned on each row. For sampling,
// proposal logits row i describes the law used to draw child i (row 0 unused),
// conditional on its parent and any earlier proposals. Use the same temperature
// and nucleus cutoff when drawing proposals. Uniforms [0,1) are independent:
// [i] for child acceptance, [rows + parent] for the bonus/residual draw.
struct DraftTree {
    int rows, vocab;
    const int* parent;
    const int* tokens;
    const float* target;
    const float* proposal = nullptr;
    const float* uniforms = nullptr;
    float temperature = 0;
    float top_p = 1;
};

struct AcceptedPath {
    int valid;             // exactly 1 on success, 0 on invalid tree or distribution
    int accepted;          // drafts, not counting root
    int indices[16];       // commit [0..accepted], including root
    int tokens[16];        // accepted drafts followed by one uncached bonus token
};

// Non-overlapping device buffers: staging has one row per tree node.
// KV uses linear slots, SWA wraps around capacity, GDN keeps the final snapshot.
enum class StateKind { KV, SWA, GDN };
struct StateCommit {
    StateKind kind;
    const void* staging;
    void* destination;
    size_t row_bytes;
    size_t capacity;
    size_t first_slot = 0;
    // Optional device output. A rejected tree or short linear KV span writes
    // zero, with no partial mutation. A wrapped SWA counts distinct slots.
    int* rows_written = nullptr;
};

// Native proposal inference belongs to the adapter. The same verifier can
// consume GPU-native rows directly, or wrap a host HookChain drafter and
// translate its zero-based node IDs to/from the root-inclusive CUDA rows.
class SpecDecEngineGPU final : public plugins::ISpecDrafterPlugin {
public:
    SpecDecEngineGPU(const core::ExecutionConfig&, core::SpecDecKind native,
                     plugins::ISpecDrafterPlugin* proposal = nullptr);
    core::SpecDecKind backend() const noexcept { return kind_; }
    std::string_view name() const noexcept override;
    plugins::DrafterTraits traits() const noexcept override;
    void on_reset(size_t keep_prefix) override;
    int propose_tree(const plugins::DraftRequest&, plugins::DraftTree*) override;
    void commit_accepted(const plugins::DraftTree&, const int32_t*, int, int32_t) override;
    static cudaError_t upload_tree(const plugins::DraftTree&, int root, int* parents, int* tokens,
                                   cudaStream_t);
    void advance(const plugins::DraftTree&, const AcceptedPath& host_result);
    int budget(int suffix = 0) const noexcept;
    // Call after a completed round, including plain decode steps for K=0 probes.
    void observe(int verified, int accepted, float hot_fraction = 1.f) noexcept;
    // The caller owns scratch until stream completion. No allocation or host
    // synchronization on the verification path; the result stays on device.
    static size_t workspace_bytes(const DraftTree&) noexcept;
    cudaError_t verify(const DraftTree&, void* workspace, size_t bytes,
                       AcceptedPath* result, cudaStream_t stream) const;
    static cudaError_t commit(const AcceptedPath*, StateCommit, cudaStream_t);
private:
    core::SpecDecKind kind_;
    plugins::ISpecDrafterPlugin* proposal_;
    int cap_, width_, rounds_ = 0;
    float rate_ = .6f, hot_ = 1.f;
};

// Pass to PluginHost::instantiate as backend_context. One instance per rank;
// store and native_drafter remain adapter-owned for the session lifetime.
struct GPUPluginContext {
    experts::TieredExpertStore* store = nullptr;
    plugins::ISpecDrafterPlugin* native_drafter = nullptr;
    int max_draft = 0;
    int hidden_offset = 0, local_width = 0;
    int predictor_dtype = plugins::kHiddenF32;
};

bool register_gpu_plugins(plugins::PluginRegistry&, std::string* error = nullptr);
} // namespace shuntmod::gpu_plugins
