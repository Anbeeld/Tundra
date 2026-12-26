// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/core/model_adapter.hpp"

namespace shuntmod::adapters {

// Native Glimmer has a dense 19,968-wide SwiGLU, not a routed expert table.
// Nano has 28 MoE blocks and one replicated MQA KV head.
struct RankShard {
    int device, query_begin, query_count, kv_begin, kv_count;
    int ffn_begin, ffn_count, expert_begin, expert_count;
};

enum class NativeLayout { Dense, Split, PeerExperts, TensorFour };
struct AdapterPlan {
    core::ExecutionConfig config;
    std::vector<RankShard> ranks;
    NativeLayout layout = NativeLayout::Dense;
};

class GlimmerAdapter final : public core::IModelAdapter {
public:
    core::ModelCapabilities capabilities() const noexcept override;
    bool probe_gguf(std::string_view arch, std::string_view path) const override;
    AdapterPlan plan(const core::RuntimeContext&) const;
    std::unique_ptr<core::IModelSession> create_session(const core::RuntimeContext&) override;
};

} // namespace shuntmod::adapters
