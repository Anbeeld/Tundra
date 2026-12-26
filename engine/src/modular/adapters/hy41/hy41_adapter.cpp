// SPDX-License-Identifier: MIT
#include "hy41_adapter.hpp"
#include "shuntmod/core/adapter_registry.hpp"
#include "strata/hy41/session_plan.hpp"
#include <filesystem>
#ifdef HY41_NATIVE_SESSION
#include "shuntmod/core/capabilities.hpp"
#include "shuntmod/parallel/parallel_engine.hpp"
#include "shuntmod/plugins/hook_chain.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy41/session_channel.hpp"
#include <atomic>
#include <thread>
#ifdef HY41_GPU_PLUGINS
#include "shuntmod/experts/tiered_expert_store.hpp"
#include "shuntmod/gpu_plugins/expert_predictor_gpu.hpp"
#endif
#endif

namespace shuntmod::adapters {
namespace native = strata::hy41_flash;
namespace fs = std::filesystem;

core::ModelCapabilities Hy41Adapter::capabilities() const noexcept {
    core::ModelCapabilities result{"hy41"};
    result.supports_vision = true;
    result.native_specdec = core::SpecDecKind::DFly;
    return result;
}

bool Hy41Adapter::probe_gguf(std::string_view arch, std::string_view path) const {
    if (arch == "hy41" || arch == "hy_v4_1_flash") return true;
    if (!arch.empty() && arch != "hy_v4_flash") return false;
    const auto name = fs::path(path).filename().string();
    if (name.find("DFly") != name.npos || name.starts_with("mmproj")) return false;
    return arch == "hy_v4_flash" || name.find("Hy4.1-Flash") != name.npos ||
           name.find("Hy4.1-flash") != name.npos;
}

#ifdef HY41_NATIVE_SESSION
namespace {
// Native TP and the graph caches are process-wide. Reject overlapping
// sessions instead of changing a live team's environment or device order.
struct NativeLease {
    static inline std::atomic_flag held{};
    NativeLease() {
        if (held.test_and_set()) throw std::runtime_error("Hy4.1 native runtime is already in use");
    }
    ~NativeLease() { held.clear(); }
};

class Session final : public core::IModelSession, private native::IExpertPredictor,
                      private native::ResidualControl, private native::RouterOverride,
                      private native::SpecDrafter {
    NativeLease lease_;
    native::SessionChannel port_;
    plugins::HookChain* chain_;
    experts::TieredExpertStore* store_;
    plugins::DraftNode nodes_[7]{};
    plugins::DraftTree tree_{};
    int32_t path_[7]{};
#ifdef HY41_GPU_PLUGINS
    std::unique_ptr<gpu_plugins::ExpertPredictorGPU> predictor_;
    std::unique_ptr<gpu_plugins::ControlBankGPU> bank_;
#endif
    std::thread worker_;

    void lookahead(const native::RouteTap& tap) override {
        if (chain_ && chain_->predictor_wants(tap.block)) {
            auto p = chain_->layer_lookahead(tap.block, tap.hidden, tap.tokens, tap.stream);
#ifdef HY41_GPU_PLUGINS
            if (store_ && !p.prefetch_submitted && !chain_->prefetch_sink() && p.count > 0 && p.expert_ids)
                store_->prefetch_async(p.target_layer, p.expert_ids, p.count, static_cast<cudaStream_t>(tap.stream));
#endif
        }
#ifdef HY41_GPU_PLUGINS
        if (predictor_ && tap.tokens > 0)
            predictor_->predict(tap.block, tap.hidden + (tap.tokens-1)*tap.hidden_dim,
                                gpu_plugins::HiddenType::FP32, static_cast<cudaStream_t>(tap.stream));
#endif
    }
    bool covers(int layer) const override {
#ifdef HY41_GPU_PLUGINS
        if (bank_ && bank_->covers(layer)) return true;
#endif
        return chain_ && chain_->steers_layer(layer);
    }
    void apply(int layer, float* state, int rows, void* stream) override {
        if (chain_ && chain_->steers_layer(layer))
            chain_->layer_residual(layer, state, rows, 3072, plugins::kHiddenF32, stream);
#ifdef HY41_GPU_PLUGINS
        if (bank_ && bank_->covers(layer) &&
            bank_->apply(layer, state, gpu_plugins::HiddenType::FP32, rows, 3072,
                         static_cast<cudaStream_t>(stream)) != cudaSuccess)
            throw std::runtime_error("Hy4.1 residual projection failed");
#endif
    }
    bool select(int layer, float* logits, int n, int experts, int k, int32_t* ids,
                float* weights, void* stream) override {
        return chain_->router_scores({layer, logits, n, experts, k, plugins::kHiddenF32, stream},
                                     {ids, weights}) == plugins::RouterAction::Selected;
    }
    std::vector<int32_t> propose(const std::vector<int32_t>& history, int limit) override {
        const auto traits = chain_->drafter()->traits();
        limit = std::min({limit, traits.max_nodes, traits.max_depth, 7});
        tree_ = {nodes_, limit, 0};
        if (limit <= 0) return {};
        plugins::DraftRequest req{history.data(), history.size(), nullptr, 0, plugins::kHiddenF32, limit, limit};
        const int n = chain_->drafter()->propose_tree(req, &tree_);
        if (n < 0 || n > limit || tree_.count != n || !plugins::validate_draft_tree(tree_, 120832))
            throw std::runtime_error("invalid Hy4.1 draft tree");
        std::vector<int32_t> result;
        // Verify one root-to-leaf path. Sibling guesses never enter live KV.
        for (int i = 0, parent = -1; i < n; ++i) if (nodes_[i].parent == parent) {
            path_[result.size()] = parent = i;
            result.push_back(nodes_[i].token);
        }
        return result;
    }
    void commit(int accepted, int32_t next) override {
        chain_->drafter()->commit_accepted(tree_, path_, accepted, next);
    }
public:
    Session(const core::RuntimeContext& ctx, core::ExecutionConfig config)
        : chain_(ctx.hooks), store_(ctx.expert_store) {
        const parallel::Topology topology(config);
        const auto& team = ctx.parallel ? ctx.parallel->topology() : topology;
        if (team.size() != topology.size() || team.ep_group().size != config.ep_degree ||
            team.tp_group().size != config.tp_degree) throw std::invalid_argument("Hy4.1 topology mismatch");
        for (int i = 0; i < team.size(); ++i)
            if (team.device(i) != topology.device(i) || (team.size() > 1 && team.device(i) != i))
                throw std::invalid_argument("select Hy4.1 TP ranks in CUDA_VISIBLE_DEVICES order");
        const auto dir = fs::path(config.model_path).parent_path();
        if (config.defaults.vision && config.vision_path.empty()) {
            config.vision_path = core::discover_vision_companion(config.model_path);
            const auto sibling = dir.parent_path() / "mmproj-Hy4.1-flash-bf16.gguf";
            if (config.vision_path.empty() && fs::is_regular_file(sibling)) config.vision_path = sibling.string();
        }
        const auto spec = config.specdec_kind;
        const bool external = chain_ && chain_->has_drafter() && spec != core::SpecDecKind::Off;
        if (external) {
            if (chain_->drafter()->traits().needs_target_hidden)
                throw std::invalid_argument("Hy4.1 external drafters require token-only proposals");
            config.specdec_kind = core::SpecDecKind::Off;
            port_.hooks.drafter = this;
        } else if (spec == core::SpecDecKind::Auto || spec == core::SpecDecKind::DFly) {
            for (const auto& root : {dir, dir.parent_path(), dir.parent_path().parent_path()}) {
                const auto file = root / "Hy4.1-flash-DFly2.1-Q8_0.gguf";
                if (config.drafter_path.empty() && fs::is_regular_file(file)) config.drafter_path = file.string();
            }
            if (spec == core::SpecDecKind::Auto && config.drafter_path.empty()) {
                const strata::GgufFile gguf(config.model_path);
                const auto* next = gguf.get("hy_v4_flash.nextn_predict_layers");
                config.specdec_kind = next && next->u == 1 ? core::SpecDecKind::MTP : core::SpecDecKind::Off;
            }
        }
        native::SessionPlan plan(config, team.size());
        if (team.size() == 1) plan.args.insert(plan.args.end(), {"--hy4-device", std::to_string(team.device(0))});
        if (external) plan.args.insert(plan.args.end(), {"--draft-tokens", std::to_string(
            config.specdec_max_draft ? config.specdec_max_draft : 7)});
        port_.settings = std::move(plan.settings);
        port_.cache_prompt = config.defaults.prompt_cache;
        if (chain_ && chain_->has_predictor()) port_.hooks.predictor = this;
        if (chain_ && chain_->has_control_vector()) port_.hooks.control = this;
        if (chain_ && chain_->has_router()) port_.hooks.router = this;
        if (!port_.hooks.router && !config.router_plugin_spec.empty())
            throw std::invalid_argument("requested Hy4.1 router is not attached");
        if (!config.looped_adapter_path.empty()) throw std::invalid_argument("Hy4.1 is not a looped model");
        if (!config.expert_predictor_path.empty() && !port_.hooks.predictor) {
            if (fs::path(config.expert_predictor_path).extension() == ".bin") {
                port_.settings["STRATA_HY4_EXPERTNET_PATH"] = config.expert_predictor_path;
                port_.settings["STRATA_HY4_EXPERTNET_PREFETCH"] = "1";
            } else {
#ifdef HY41_GPU_PLUGINS
                if (!store_) throw std::invalid_argument("Hy4.1 ExpertNet GGUF requires a tiered expert store");
                predictor_ = std::make_unique<gpu_plugins::ExpertPredictorGPU>(
                    config.expert_predictor_path, gpu_plugins::PredictorShape{42,3072,512,16}, *store_);
                port_.hooks.predictor = this;
#else
                throw std::invalid_argument("Hy4.1 needs a GPU predictor plugin");
#endif
            }
        }
        if (!config.control_vectors.empty() && !port_.hooks.control) {
#ifdef HY41_GPU_PLUGINS
            bank_ = std::make_unique<gpu_plugins::ControlBankGPU>(config.control_vectors, 42, 3072);
            port_.hooks.control = this;
#else
            throw std::invalid_argument("Hy4.1 needs a control vector plugin");
#endif
        }
        worker_ = std::thread([this, args = std::move(plan.args)]() mutable {
            try {
                std::vector<char*> argv;
                for (auto& arg : args) argv.push_back(arg.data());
                argv.push_back(nullptr);
                native::run_session(int(args.size()), argv.data(), port_);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "Hy4.1 session: %s\n", e.what());
            }
            port_.close();
        });
    }
    ~Session() override { port_.close(); worker_.join(); }
    bool prefill(const int32_t* ids, std::size_t count) override {
        return port_.submit(ids, count, native::SessionPlan::context);
    }
    int32_t decode_step(std::vector<int32_t>* accepted) override { return port_.take(accepted); }
    void reset_kv(std::size_t keep) override { port_.reset(keep); }
};
} // namespace
#endif

std::unique_ptr<core::IModelSession> Hy41Adapter::create_session(const core::RuntimeContext& ctx) {
    if (!ctx.config || !fs::is_regular_file(ctx.config->model_path))
        throw std::invalid_argument("Hy4.1 requires a readable model file");
#ifdef HY41_NATIVE_SESSION
    return std::make_unique<Session>(ctx, *ctx.config);
#else
    throw std::runtime_error("Hy4.1 requires the native CUDA direct engine");
#endif
}
} // namespace shuntmod::adapters

SHUNTMOD_REGISTER_ADAPTER(hy41, shuntmod::adapters::Hy41Adapter)
SHUNTMOD_ADAPTER_ANCHOR(hy41)
