// SPDX-License-Identifier: MIT
#pragma once
#include "glimmer_adapter.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>
#ifdef SM_GN_PLUGINS
#include "shuntmod/plugins/hook_chain.hpp"
#endif
#ifdef SM_GN_GPU_PLUGINS
#include "shuntmod/gpu_plugins/control_bank_gpu.hpp"
#include <map>
#endif

namespace shuntmod::adapters::detail {

AdapterPlan make_plan(const core::RuntimeContext&, core::ModelCapabilities);

#ifdef SM_GN_GPU_PLUGINS
class DeviceGuard {
    int previous_;
public:
    explicit DeviceGuard(int id) {
        if (cudaGetDevice(&previous_) != cudaSuccess || cudaSetDevice(id) != cudaSuccess)
            throw std::runtime_error("cannot select CUDA device");
    }
    ~DeviceGuard() { cudaSetDevice(previous_); }
};
#endif

inline bool hooked_draft(const core::RuntimeContext& ctx, core::SpecDecKind kind) {
#ifdef SM_GN_PLUGINS
    if (kind != core::SpecDecKind::Off && ctx.hooks && ctx.hooks->has_drafter()) {
        const auto traits = ctx.hooks->drafter()->traits();
        if (int(traits.kind) != int(kind) || traits.needs_target_hidden ||
            traits.max_nodes < 1 || traits.max_depth < 1)
            throw std::invalid_argument("incompatible external drafter");
        return true;
    }
#else
    if (ctx.hooks) throw std::invalid_argument("build with shuntmod_plugins");
#endif
    return false;
}

// A supplied chain owns its loaded modules. Otherwise use the GPU bank on
// each device. Native single-file projections remain available in slim builds.
class Residual {
    plugins::HookChain* chain_;
    int width_;
#ifdef SM_GN_GPU_PLUGINS
    std::map<int,std::unique_ptr<gpu_plugins::ControlBankGPU>> banks_;
#endif
public:
    Residual(plugins::HookChain* chain, [[maybe_unused]] const core::ExecutionConfig& c,
             [[maybe_unused]] int layers, int width)
        : chain_(chain), width_(width) {
#ifdef SM_GN_PLUGINS
        if (chain_ && chain_->has_control_vector()) return;
#else
        if (chain_) throw std::invalid_argument("build with shuntmod_plugins");
#endif
        chain_ = nullptr;
#ifdef SM_GN_GPU_PLUGINS
        if (c.control_vectors.empty() || (width == 3072 && c.control_vectors.size() == 1 &&
            !c.control_vectors.front().path.ends_with(".gguf"))) return;
        plugins::ControlBank host(layers, width);
        for (const auto& v : c.control_vectors) {
            plugins::ModuleManifest m;
            const auto status = plugins::inspect_gguf_file(v.path, m);
            if (!status) throw std::invalid_argument(status.message);
            // The official Glimmer file predates the mode tag. Respect
            // explicit additive vectors, even when they name the same model.
            if (width == 6656 && m.architecture == "controlvector" &&
                m.cvec_model_hint == "muse-glimmer" && !m.find("shuntmod.cvec.mode")) {
                if (c.control_vectors.size() == 1 && v.scale == 1.f &&
                    v.layer_begin <= 1 && (v.layer_end == -1 || v.layer_end == layers - 1))
                    return; // native project_row, including its fused normalization
                m.cvec_mode = "ablate";
            }
            plugins::ControlVector cv;
            std::string error;
            if (!plugins::load_control_vector(v.path, m, cv, &error) ||
                !host.add(std::move(cv), v.scale, v.layer_begin, v.layer_end, &error))
                throw std::invalid_argument(error);
        }
        for (int id : c.device_ids) {
            DeviceGuard guard(id);
            banks_[id] = std::make_unique<gpu_plugins::ControlBankGPU>(host);
        }
#endif
    }
    bool active() const {
#ifdef SM_GN_GPU_PLUGINS
        if (!banks_.empty()) return true;
#endif
        return chain_ != nullptr;
    }
    bool apply(int layer, void* hidden, int rows, void* stream) {
#ifdef SM_GN_PLUGINS
        if (chain_ && chain_->steers_layer(layer)) {
            chain_->layer_residual(layer, hidden, rows, width_,
                width_ == 3072 ? plugins::kHiddenF32 : plugins::kHiddenBF16, stream);
            return true;
        }
#endif
#ifdef SM_GN_GPU_PLUGINS
        if (!banks_.empty()) {
            int id;
            if (cudaGetDevice(&id) != cudaSuccess) throw std::runtime_error("lost control bank device");
            const auto& bank = *banks_.at(id);
            if (!bank.covers(layer)) return false;
            using T = gpu_plugins::HiddenType;
            if (bank.apply(layer, hidden, width_ == 3072 ? T::FP32 : T::BF16,
                           rows, width_, static_cast<cudaStream_t>(stream)) != cudaSuccess)
                throw std::runtime_error("control bank launch failed");
            return true;
        }
#endif
        return false;
    }
};

// A native round commits the entire accepted span. Scalar callers must drain
// that span before another graph launch. History tracks delivered IDs only.
class Session : public core::IModelSession {
    int vocab_, capacity_;
    std::vector<int32_t> history_, pending_;
    std::size_t cursor_ = 0;
    bool ready_ = false;
#ifdef SM_GN_PLUGINS
    plugins::HookChain* hooks_ = nullptr;
    plugins::ISpecDrafterPlugin* drafter_ = nullptr;
    int depth_ = 0;

    // An external tree must never advance native state through a rejected
    // branch. Walk its matching path using target-only steps. The built-in
    // DFlash and MTP graphs do their own parallel verification instead.
    bool verify(std::vector<int32_t>& ids) {
        auto traits = drafter_->traits();
        plugins::DraftNode nodes[16];
        int32_t accepted[16];
        plugins::DraftTree tree{nodes, std::min(16, traits.max_nodes)};
        plugins::DraftRequest request;
        request.history = history_.data();
        request.history_len = history_.size();
        request.max_nodes = tree.capacity;
        request.max_depth = std::min(depth_, traits.max_depth);
        const int count = drafter_->propose_tree(request, &tree);
        if (count < 0 || count != tree.count || tree.nodes != nodes || tree.capacity != request.max_nodes ||
            !plugins::validate_draft_tree(tree, vocab_)) throw std::runtime_error("invalid draft tree");
        int parent = -1, matches = 0;
        std::vector<int32_t> target;
        while (round(target)) {
            if (target.size() != 1) throw std::runtime_error("expected a target-only step");
            ids.push_back(target.front());
            int next = -1;
            if (matches < request.max_depth)
                for (int j = parent+1; j < count; ++j)
                    if (nodes[j].parent == parent && nodes[j].token == ids.back()) { next = j; break; }
            if (next < 0) break;
            accepted[matches++] = parent = next;
        }
        if (ids.empty()) return false;
        drafter_->commit_accepted(tree, accepted, std::min(matches,int(ids.size())-1), ids.back());
        return true;
    }
#endif
protected:
    Session(int vocab, int capacity) : vocab_(vocab), capacity_(capacity) {}
    virtual int start(const std::vector<int32_t>&) = 0;
    virtual bool round(std::vector<int32_t>&) = 0;
    virtual void clear() = 0;
    bool bind(const core::RuntimeContext& ctx, const core::ExecutionConfig& c) {
        const bool external = hooked_draft(ctx, c.specdec_kind);
#ifdef SM_GN_PLUGINS
        hooks_ = ctx.hooks;
        drafter_ = external ? hooks_->drafter() : nullptr;
        depth_ = c.specdec_max_draft ? c.specdec_max_draft : 15;
#endif
        return external;
    }

public:
    bool prefill(const int32_t* ids, std::size_t n) final {
        if (!ids || !n || history_.size() >= std::size_t(capacity_) || n > capacity_ - history_.size() ||
            std::any_of(ids, ids+n, [this](int v){ return v < 0 || v >= vocab_; })) return false;
        ready_ = false;
        const auto previous = history_.size();
        history_.insert(history_.end(), ids, ids+n);
        try {
            const int first = start(history_);
            if (first < 0) {
                history_.resize(previous);
                return false;
            }
            pending_.assign(1, first);
        } catch (...) {
            history_.resize(previous);
            throw;
        }
        cursor_ = 0;
        ready_ = true;
        return ready_;
    }

    int32_t decode_step(std::vector<int32_t>* accepted = nullptr) final {
        if (accepted) accepted->clear();
        if (!ready_) return -1;
        if (cursor_ == pending_.size()) {
            pending_.clear();
            cursor_ = 0;
            ready_ = false;
#ifdef SM_GN_PLUGINS
            if (drafter_) {
                if (!verify(pending_)) return -1;
            } else
#endif
            if (!round(pending_) || pending_.empty()) return -1;
            ready_ = true;
        }
        const int id = pending_[cursor_];
        const auto end = accepted ? pending_.size() : cursor_+1;
        if (accepted) accepted->assign(pending_.begin()+cursor_, pending_.end());
        history_.insert(history_.end(), pending_.begin()+cursor_, pending_.begin()+end);
        cursor_ = end;
        return id;
    }

    void reset_kv(std::size_t keep = 0) final {
        if (keep > history_.size()) throw std::out_of_range("prefix longer than delivered sequence");
        ready_ = false;
        history_.resize(keep);
        pending_.clear();
        cursor_ = 0;
#ifdef SM_GN_PLUGINS
        if (hooks_) {
            if (drafter_) drafter_->on_reset(keep);
            if (hooks_->predictor()) hooks_->predictor()->on_reset(keep);
            for (int i=0; i<hooks_->control_vector_count(); ++i) hooks_->control_vector(i)->on_reset(keep);
        }
#endif
        // Recurrent GDP and wrapped KV rings cannot be rewound by resetting
        // a counter. Restore a matching checkpoint or replay on next prefill.
        if (!keep) clear();
    }
};
} // namespace shuntmod::adapters::detail
