// SPDX-License-Identifier: MIT
#pragma once
#include "qwen4_adapter.hpp"
#include "shuntmod/plugins/hook_chain.hpp"
#include <stdexcept>

#ifdef SHUNTMOD_QWEN4_GPU_RUNTIME
#include "shuntmod/parallel/ep_dispatch.cuh"
#include "shuntmod/experts/tiered_expert_store.hpp"
#endif
#ifdef SHUNTMOD_QWEN4_GPU_PLUGINS
#include "shuntmod/gpu_plugins/expert_predictor_gpu.hpp"
#endif

namespace shuntmod::adapters {

#ifdef SHUNTMOD_QWEN4_GPU_PLUGINS
// A caller-supplied chain already owns its plugin policy. Only create the
// default chain when the caller left it empty and explicitly requested one.
class Qwen4SessionHooks final : public plugins::HookChain {
    std::unique_ptr<gpu_plugins::ControlBankGPU> bank_;
    std::unique_ptr<gpu_plugins::ExpertPredictorGPU> predictor_;
public:
    Qwen4SessionHooks(const Qwen4Plan& plan, experts::TieredExpertStore* store) {
        const auto& c = plan.config;
        const auto& s = plan.shards.front();
        std::string error;
        if (!c.control_vectors.empty()) {
            bank_ = std::make_unique<gpu_plugins::ControlBankGPU>(c.control_vectors, s.layers, s.hidden);
            if (!attach(bank_.get(), &error)) throw std::runtime_error(error);
        }
        if (!c.expert_predictor_path.empty()) {
            if (!store) throw std::invalid_argument("Qwen4 predictor needs a tiered expert store");
            gpu_plugins::PredictorShape shape{s.layers, s.hidden, s.experts, s.top_k};
            predictor_ = std::make_unique<gpu_plugins::ExpertPredictorGPU>(c.expert_predictor_path, shape, *store);
            if (!attach(predictor_.get(), &error)) throw std::runtime_error(error);
        }
    }
    ~Qwen4SessionHooks() { clear(); }
};
#endif

// Pass the returned value as EngineOptions::layer_hooks before graph capture.
// The normalized router input has N rows; the HC residual has N * hc rows.
inline strata::q4lite::LayerHooks qwen4_layer_hooks(plugins::HookChain* chain) {
    strata::q4lite::LayerHooks h{};
    if (!chain || chain->empty()) return h;
    h.user = chain;
    if (chain->has_predictor())
        h.predict = [](void* user, int l, const float* x, int n, void* stream) {
            static_cast<plugins::HookChain*>(user)->layer_lookahead(l, x, n, stream);
        };
    if (chain->has_control_vector())
        h.residual = [](void* user, int l, float* r, int rows, int width, void* stream) {
            static_cast<plugins::HookChain*>(user)->layer_residual(l, r, rows, width, plugins::kHiddenF32, stream);
        };
    return h;
}

inline plugins::ISpecDrafterPlugin* qwen4_drafter(const Qwen4Plan& p, plugins::HookChain* chain) {
    if (!chain || !chain->has_drafter() || p.config.specdec_kind == core::SpecDecKind::Off) return nullptr;
    auto* draft = chain->drafter();
    auto kind = draft->traits().kind;
    if ((kind == plugins::DrafterKind::DFlash2 && p.config.specdec_kind == core::SpecDecKind::DFlash2) ||
        (kind == plugins::DrafterKind::MTP && p.config.specdec_kind == core::SpecDecKind::MTP)) return draft;
    throw std::invalid_argument("Qwen4: incompatible drafter hook");
}

#ifdef SHUNTMOD_QWEN4_GPU_RUNTIME
// One per device, set up before graph capture. Logical rank groups may
// overlap (e.g. TP4/EP4 on four cards); never index shards by CUDA ordinal.
class Qwen4GpuRank {
    parallel::ParallelismEngine& engine_;
    experts::TieredExpertStore* store_;
    parallel::RankGroup tensor_, expert_;
    Qwen4ShardPlan shard_;
    static int ordinal(const parallel::RankGroup& group, int rank) {
        if (group.size < 1 || group.size > static_cast<int>(group.rank.size()))
            throw std::invalid_argument("Qwen4: invalid group size");
        for (int i = 0; i < group.size; ++i) if (group.rank[i] == rank) return i;
        throw std::invalid_argument("Qwen4: rank is outside its group");
    }
public:
    Qwen4GpuRank(parallel::ParallelismEngine& engine, experts::TieredExpertStore* store,
                 const Qwen4Plan& plan, int rank)
        : engine_(engine), store_(store), tensor_(engine.topology().tp_group(rank)),
          expert_(engine.topology().ep_group(rank)),
          shard_(plan.shards.at(ordinal(expert_, rank) * tensor_.size + ordinal(tensor_, rank))) {
        if (shard_.tp != tensor_.size || shard_.ep != expert_.size)
            throw std::invalid_argument("Qwen4: topology differs from the weight plan");
    }
    const Qwen4ShardPlan& shard() const noexcept { return shard_; }

    // Only the row-parallel output is reduced. Recurrent/KV state stays local.
    void combine_output(float* const* partials, std::size_t rows) {
        if (tensor_.size > 1) engine_.all_reduce(tensor_, partials, rows * shard_.hidden);
    }
    std::unique_ptr<parallel::ExpertDispatcher> prepare_moe(parallel::ExpertConfig cfg) {
        cfg.store = store_;
        cfg.width = shard_.hidden;
        cfg.top_k = shard_.top_k;
        if (cfg.owners.empty()) {
            cfg.owners.reserve(shard_.experts);
            for (int id = 0; id < shard_.experts; ++id)
                cfg.owners.push_back({shard_.expert_owner(id), id % shard_.expert_range.count});
        }
        if (cfg.owners.size() != std::size_t(shard_.experts))
            throw std::invalid_argument("Qwen4: incomplete MoE owner map");
        return engine_.prepare_experts(expert_, cfg);
    }
    // The tiered store schedules hits and CPU misses together and joins once
    // on the supplied stream. Keep a complete SwiGLU on the same tier.
    std::size_t routed_row(int layer, const experts::Route* routes, experts::SwiGLU weights,
                           const experts::Act32* cpu, const experts::Act32* gpu,
                           float* output, cudaStream_t stream) {
        if (!store_) throw std::logic_error("Qwen4: no expert store");
        return store_->swiglu(layer, routes, shard_.top_k, weights, cpu, gpu, output, stream);
    }
};

// The GGUF reader supplies the absolute tensor offset. No hardcoded model
// location and no assumption that the n-gram tensor lives in shard #2.
struct Qwen4PleRows {
    experts::NvmeDirectStream file;
    uint64_t base, rows;
    std::size_t stride;
    Qwen4PleRows(const core::ExecutionConfig& c, const std::string& path, uint64_t offset,
                 uint64_t count, std::size_t bytes)
        : file(path, bytes, c.nvme_direct_io), base(offset), rows(count), stride(bytes) {
        if (!bytes || !count || base > file.size() || count > (file.size()-base)/bytes)
            throw std::invalid_argument("Qwen4: truncated n-gram table");
    }
    void gather(const uint64_t* row_ids, std::size_t count, void* dest, cudaStream_t stream) {
        file.rows_async(base, rows, stride, row_ids, count, dest, stream);
    }
};
#endif
} // namespace shuntmod::adapters
