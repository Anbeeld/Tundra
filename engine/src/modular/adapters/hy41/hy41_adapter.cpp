// SPDX-License-Identifier: MIT
#include "hy41_adapter.hpp"
#include "tundra/core/adapter_registry.hpp"
#include "strata/hy41/session_plan.hpp"
#include <filesystem>
#ifdef HY41_NATIVE_SESSION
#include "tundra/core/capabilities.hpp"
#include "tundra/parallel/parallel_engine.hpp"
#include "tundra/plugins/hook_chain.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy41/session_channel.hpp"
#include "strata/hy4flash_gguf/engine.hpp"
#include <atomic>
#include <thread>
#ifdef HY41_GPU_PLUGINS
#include "tundra/experts/tiered_expert_store.hpp"
#include "tundra/gpu_plugins/control_bank_gpu.hpp"
#endif
#endif

namespace tundra::adapters {
namespace native = strata::hy41_flash;
namespace fs = std::filesystem;

core::ModelCapabilities Hy41Adapter::capabilities() const noexcept {
    core::ModelCapabilities result{"hy41"};
    result.supports_vision = true;
    result.supports_hybrid_parallel = false;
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

#ifdef HY41_GPU_PLUGINS
struct DeviceScope {
    int previous;
    explicit DeviceScope(int device) {
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
            throw std::runtime_error("Hy4.1 cannot select the primary CUDA device");
    }
    ~DeviceScope() { cudaSetDevice(previous); }
};
#endif

class Session final : public core::IModelSession, private native::IExpertPredictor,
                      private native::ResidualControl, private native::RouterOverride,
                      private native::SpecDrafter {
    NativeLease lease_;
    // Control vectors can select a CUDA device before the worker enters run_session.
    strata::hy4_flash::ScopedEagerCudaModules modules_;
    native::SessionChannel port_;
    int context_;
    plugins::HookChain* chain_;
    experts::TieredExpertStore* store_;
    plugins::DraftNode nodes_[7]{};
    plugins::DraftTree tree_{};
    int32_t path_[7]{};
#ifdef HY41_GPU_PLUGINS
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
    Session(const core::RuntimeContext& ctx, core::ExecutionConfig config, std::optional<native::KvFormat> kv)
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
            if (config.drafter_path.empty()) config.drafter_path = native::find_dfly(config.model_path);
            if (spec == core::SpecDecKind::Auto && config.drafter_path.empty()) {
                const strata::GgufFile gguf(config.model_path);
                const auto* next = gguf.get("hy_v4_flash.nextn_predict_layers");
                config.specdec_kind = next && next->u == 1 ? core::SpecDecKind::MTP : core::SpecDecKind::Off;
            }
        }
        // A caller-supplied hook owns its predictor. A standalone GPU
        // predictor would prefetch into a store the native cache never reads.
        if (chain_ && chain_->has_predictor()) config.expert_predictor_path.clear();
        native::SessionPlan plan(config, team.size(), 0, kv);
        context_ = plan.context;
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
        if (!config.control_vectors.empty() && !port_.hooks.control) {
#ifdef HY41_GPU_PLUGINS
            DeviceScope device(team.device(0));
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
                if (int rc = native::run_session(int(args.size()), argv.data(), port_))
                    throw std::runtime_error("Hy4.1 native session exited with status " + std::to_string(rc));
            } catch (...) {
                port_.close(std::current_exception());
                return;
            }
            port_.close();
        });
        try {
            port_.wait_started();
        } catch (...) {
            port_.close();
            worker_.join();
            throw;
        }
    }
    ~Session() override { port_.close(); worker_.join(); }
    bool prefill(const int32_t* ids, std::size_t count) override {
        return port_.submit(ids, count, context_);
    }
    int32_t decode_step(std::vector<int32_t>* accepted) override { return port_.take(accepted); }
    void reset_kv(std::size_t keep) override { port_.reset(keep); }
};
} // namespace
#endif

std::unique_ptr<core::IModelSession> Hy41Adapter::create_session(const core::RuntimeContext& ctx) {
    return create_session(ctx, {});
}

std::unique_ptr<core::IModelSession> Hy41Adapter::create_session(const core::RuntimeContext& ctx,
                                                               std::string_view kv_type) {
    if (!ctx.config || !fs::is_regular_file(ctx.config->model_path))
        throw std::invalid_argument("Hy4.1 requires a readable model file");
#ifdef HY41_NATIVE_SESSION
    std::optional<native::KvFormat> kv;
    if (!kv_type.empty()) kv = native::parse_kv_type(kv_type, "Hy41Adapter::create_session");
    return std::make_unique<Session>(ctx, *ctx.config, kv);
#else
    (void) kv_type;
    throw std::runtime_error("Hy4.1 requires the native CUDA direct engine");
#endif
}
} // namespace tundra::adapters

TUNDRA_REGISTER_ADAPTER(hy41, tundra::adapters::Hy41Adapter)
TUNDRA_ADAPTER_ANCHOR(hy41)
