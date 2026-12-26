// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Alexey Fateev (alesha-pro)
#pragma once
// HookChain: the one object a model runner calls from its layer loop.
//
// The chain keeps a 32-bit mask with one bit per attached plugin kind. Every
// hot hook is an inline test of that mask followed by a call that only happens
// when a plugin is attached:
//
//     if (hooks && hooks->has_predictor())
//         hooks->layer_lookahead(layer, hidden, tokens, stream);
//
// With no optional module on the command line the mask is 0, each check is one
// well predicted branch, no virtual call is made and nothing is allocated.
// A runner that cannot afford even the null test loads the mask once per step:
//
//     const std::uint32_t mask = HookChain::mask_of(ctx.hooks);
//     ...
//     if (mask & kHookControlVector) ctx.hooks->layer_residual(...);
//
// Threading: attach, detach and clear are cold-path calls made while no
// forward pass runs. Dispatch only reads the chain, so several rank threads
// may dispatch at once; a plugin that is called from more than one thread
// guards its own state.

#include "shuntmod/plugins/plugin_api.hpp"

#include <cstdint>
#include <string>

#define SHUNTMOD_HOOK_UNLIKELY
#ifdef __has_cpp_attribute
#if __has_cpp_attribute(unlikely) >= 201803L
#undef SHUNTMOD_HOOK_UNLIKELY
#define SHUNTMOD_HOOK_UNLIKELY [[unlikely]]
#endif
#endif

namespace shuntmod::plugins {

// Most control vector plugins one chain holds. One ControlBank plugin already
// folds any number of --cvec files; the extra slots are for backends that
// steer different parts of a model with separate plugins.
inline constexpr int kMaxControlVectorPlugins = 4;

class HookChain {
public:
    constexpr HookChain() noexcept = default;
    HookChain(const HookChain&) = delete;
    HookChain& operator=(const HookChain&) = delete;

    // --- Hot-path queries: one load and one test, never a call -------------

    [[nodiscard]] constexpr std::uint32_t active_hooks_mask() const noexcept { return active_hooks_mask_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return active_hooks_mask_ == 0; }
    [[nodiscard]] constexpr bool has(PluginKind kind) const noexcept { return (active_hooks_mask_ & hook_bit(kind)) != 0; }
    [[nodiscard]] constexpr bool has_predictor() const noexcept { return (active_hooks_mask_ & kHookPredictor) != 0; }
    [[nodiscard]] constexpr bool has_control_vector() const noexcept { return (active_hooks_mask_ & kHookControlVector) != 0; }
    [[nodiscard]] constexpr bool has_drafter() const noexcept { return (active_hooks_mask_ & kHookSpecDrafter) != 0; }
    [[nodiscard]] constexpr bool has_router() const noexcept { return (active_hooks_mask_ & kHookRouter) != 0; }
    [[nodiscard]] constexpr bool has_looped_adapter() const noexcept { return (active_hooks_mask_ & kHookLoopedAdapter) != 0; }

    // The mask of a chain that may be null.
    [[nodiscard]] static constexpr std::uint32_t mask_of(const HookChain* chain) noexcept {
        return chain != nullptr ? chain->active_hooks_mask_ : 0u;
    }

    // Per-layer refinements for runners that want to skip the call as well.
    [[nodiscard]] constexpr bool predictor_wants(int layer_idx) const noexcept { return predictor_layers_.test(layer_idx); }
    [[nodiscard]] constexpr bool steers_layer(int layer_idx) const noexcept { return control_layers_.test(layer_idx); }
    [[nodiscard]] constexpr bool routes_layer(int layer_idx) const noexcept { return router_layers_.test(layer_idx); }

    // --- Hot-path dispatch --------------------------------------------------

    // Expert lookahead for one layer. Returned ids were already forwarded to
    // the prefetch sink when one is set.
    ExpertPrediction layer_lookahead(int layer_idx, const void* hidden_device_ptr, int num_tokens,
                                     void* cuda_stream) {
        if ((active_hooks_mask_ & kHookPredictor) != 0) SHUNTMOD_HOOK_UNLIKELY {
            return dispatch_lookahead(layer_idx, hidden_device_ptr, num_tokens, cuda_stream);
        }
        return ExpertPrediction{};
    }

    // Residual steering of one layer by every attached control vector plugin,
    // in attach order.
    void layer_residual(int layer_idx, void* hidden_device_ptr, int num_tokens, int hidden_dim, int dtype,
                        void* cuda_stream) {
        if ((active_hooks_mask_ & kHookControlVector) != 0) SHUNTMOD_HOOK_UNLIKELY {
            dispatch_residual(layer_idx, hidden_device_ptr, num_tokens, hidden_dim, dtype, cuda_stream);
        }
    }

    // Router override of one MoE layer.
    RouterAction router_scores(const RouterRequest& request, const RouterSelection& selection) {
        if ((active_hooks_mask_ & kHookRouter) != 0) SHUNTMOD_HOOK_UNLIKELY {
            return dispatch_router(request, selection);
        }
        return RouterAction::Unchanged;
    }

    // The loop of one forward pass. Without a looped adapter this is the stock
    // single pass.
    [[nodiscard]] LoopPlan plan_loop(int requested_passes) const noexcept {
        if ((active_hooks_mask_ & kHookLoopedAdapter) != 0) SHUNTMOD_HOOK_UNLIKELY {
            return looped_->plan_loop(requested_passes);
        }
        return LoopPlan{};
    }

    // The looped adapter's residual step for one visit of one block.
    void block_residual(const LoopStep& step) {
        if ((active_hooks_mask_ & kHookLoopedAdapter) != 0) SHUNTMOD_HOOK_UNLIKELY {
            looped_->on_block_residual(step);
        }
    }

    // --- Attached plugins ---------------------------------------------------

    [[nodiscard]] IExpertPredictorPlugin* predictor() const noexcept { return predictor_; }
    [[nodiscard]] ISpecDrafterPlugin* drafter() const noexcept { return drafter_; }
    [[nodiscard]] IRouterPlugin* router() const noexcept { return router_; }
    [[nodiscard]] ILoopedAdapterPlugin* looped_adapter() const noexcept { return looped_; }
    [[nodiscard]] int control_vector_count() const noexcept { return static_cast<int>(control_count_); }
    [[nodiscard]] IControlVectorPlugin* control_vector(int index) const noexcept {
        return index >= 0 && index < static_cast<int>(control_count_) ? control_[index] : nullptr;
    }

    // --- Cold path ----------------------------------------------------------

    // Attach a plugin the caller keeps alive. One predictor, drafter, router
    // and looped adapter; up to kMaxControlVectorPlugins control plugins.
    // False (with a reason) for null, a second plugin of a single-slot kind or
    // a full control slot table. The chain is unchanged on failure.
    bool attach(IPlugin* plugin, std::string* error = nullptr);
    // False when the plugin was not attached.
    bool detach(IPlugin* plugin) noexcept;
    void clear() noexcept;

    // Where predicted expert ids are sent. Also handed to the predictor so it
    // can submit on its own. May be set before or after the predictor.
    void set_prefetch_sink(IExpertPrefetchSink* sink) noexcept;
    [[nodiscard]] IExpertPrefetchSink* prefetch_sink() const noexcept { return sink_; }

    // Read the layer sets of the attached plugins again, after a plugin
    // changed what it steers (for example ControlBank::set_scale to zero).
    void refresh_layers() noexcept;

private:
    ExpertPrediction dispatch_lookahead(int layer_idx, const void* hidden_device_ptr, int num_tokens,
                                        void* cuda_stream);
    void dispatch_residual(int layer_idx, void* hidden_device_ptr, int num_tokens, int hidden_dim, int dtype,
                           void* cuda_stream);
    RouterAction dispatch_router(const RouterRequest& request, const RouterSelection& selection);

    std::uint32_t active_hooks_mask_ = 0;
    std::uint32_t control_count_ = 0;
    IExpertPredictorPlugin* predictor_ = nullptr;
    ISpecDrafterPlugin* drafter_ = nullptr;
    IRouterPlugin* router_ = nullptr;
    ILoopedAdapterPlugin* looped_ = nullptr;
    IExpertPrefetchSink* sink_ = nullptr;
    IControlVectorPlugin* control_[kMaxControlVectorPlugins] = {};
    LayerSet predictor_layers_{};
    LayerSet control_layers_{};  // union over the control plugins
    LayerSet router_layers_{};
    LayerSet control_each_[kMaxControlVectorPlugins] = {};
};

}  // namespace shuntmod::plugins
