// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Alexey Fateev (alesha-pro)
//
// HookChain: attachment bookkeeping and the out-of-line halves of the hot
// hooks. The inline halves in hook_chain.hpp only test the mask; code here
// runs when a plugin of that kind is attached.

#include "shuntmod/plugins/hook_chain.hpp"

namespace shuntmod::plugins {

namespace {

bool reject(std::string* error, const char* reason) {
    if (error != nullptr) *error = reason;
    return false;
}

}  // namespace

bool HookChain::attach(IPlugin* plugin, std::string* error) {
    if (plugin == nullptr) return reject(error, "cannot attach a null plugin");

    switch (plugin->kind()) {
        case PluginKind::ExpertPredictor: {
            auto* predictor = dynamic_cast<IExpertPredictorPlugin*>(plugin);
            if (predictor == nullptr) return reject(error, "the plugin does not implement IExpertPredictorPlugin");
            if (predictor_ != nullptr) return reject(error, "an expert predictor is already attached");
            predictor_ = predictor;
            predictor_layers_ = predictor->trigger_layers();
            predictor->set_prefetch_sink(sink_);
            active_hooks_mask_ |= kHookPredictor;
            return true;
        }
        case PluginKind::ControlVector: {
            auto* control = dynamic_cast<IControlVectorPlugin*>(plugin);
            if (control == nullptr) return reject(error, "the plugin does not implement IControlVectorPlugin");
            for (std::uint32_t i = 0; i < control_count_; ++i)
                if (control_[i] == control) return reject(error, "this control vector plugin is already attached");
            if (control_count_ == static_cast<std::uint32_t>(kMaxControlVectorPlugins))
                return reject(error, "too many control vector plugins; fold the vectors into one ControlBank");
            control_[control_count_] = control;
            control_each_[control_count_] = control->layers();
            control_layers_.merge(control_each_[control_count_]);
            ++control_count_;
            active_hooks_mask_ |= kHookControlVector;
            return true;
        }
        case PluginKind::SpecDrafter: {
            auto* drafter = dynamic_cast<ISpecDrafterPlugin*>(plugin);
            if (drafter == nullptr) return reject(error, "the plugin does not implement ISpecDrafterPlugin");
            if (drafter_ != nullptr) return reject(error, "a speculative drafter is already attached");
            drafter_ = drafter;
            active_hooks_mask_ |= kHookSpecDrafter;
            return true;
        }
        case PluginKind::Router: {
            auto* router = dynamic_cast<IRouterPlugin*>(plugin);
            if (router == nullptr) return reject(error, "the plugin does not implement IRouterPlugin");
            if (router_ != nullptr) return reject(error, "a router plugin is already attached");
            router_ = router;
            router_layers_ = router->layers();
            active_hooks_mask_ |= kHookRouter;
            return true;
        }
        case PluginKind::LoopedAdapter: {
            auto* looped = dynamic_cast<ILoopedAdapterPlugin*>(plugin);
            if (looped == nullptr) return reject(error, "the plugin does not implement ILoopedAdapterPlugin");
            if (looped_ != nullptr) return reject(error, "a looped adapter is already attached");
            looped_ = looped;
            active_hooks_mask_ |= kHookLoopedAdapter;
            return true;
        }
    }
    return reject(error, "the plugin reports an unknown kind");
}

bool HookChain::detach(IPlugin* plugin) noexcept {
    if (plugin == nullptr) return false;

    if (plugin == predictor_) {
        predictor_->set_prefetch_sink(nullptr);
        predictor_ = nullptr;
        predictor_layers_ = LayerSet{};
        active_hooks_mask_ &= ~kHookPredictor;
        return true;
    }
    if (plugin == drafter_) {
        drafter_ = nullptr;
        active_hooks_mask_ &= ~kHookSpecDrafter;
        return true;
    }
    if (plugin == router_) {
        router_ = nullptr;
        router_layers_ = LayerSet{};
        active_hooks_mask_ &= ~kHookRouter;
        return true;
    }
    if (plugin == looped_) {
        looped_ = nullptr;
        active_hooks_mask_ &= ~kHookLoopedAdapter;
        return true;
    }
    for (std::uint32_t i = 0; i < control_count_; ++i) {
        if (control_[i] != plugin) continue;
        // Keep attach order for the plugins that stay.
        for (std::uint32_t j = i + 1; j < control_count_; ++j) {
            control_[j - 1] = control_[j];
            control_each_[j - 1] = control_each_[j];
        }
        --control_count_;
        control_[control_count_] = nullptr;
        control_each_[control_count_] = LayerSet{};
        control_layers_ = LayerSet{};
        for (std::uint32_t j = 0; j < control_count_; ++j) control_layers_.merge(control_each_[j]);
        if (control_count_ == 0) active_hooks_mask_ &= ~kHookControlVector;
        return true;
    }
    return false;
}

void HookChain::clear() noexcept {
    if (predictor_ != nullptr) predictor_->set_prefetch_sink(nullptr);
    active_hooks_mask_ = 0;
    control_count_ = 0;
    predictor_ = nullptr;
    drafter_ = nullptr;
    router_ = nullptr;
    looped_ = nullptr;
    predictor_layers_ = LayerSet{};
    control_layers_ = LayerSet{};
    router_layers_ = LayerSet{};
    for (int i = 0; i < kMaxControlVectorPlugins; ++i) {
        control_[i] = nullptr;
        control_each_[i] = LayerSet{};
    }
}

void HookChain::set_prefetch_sink(IExpertPrefetchSink* sink) noexcept {
    sink_ = sink;
    if (predictor_ != nullptr) predictor_->set_prefetch_sink(sink);
}

void HookChain::refresh_layers() noexcept {
    predictor_layers_ = predictor_ != nullptr ? predictor_->trigger_layers() : LayerSet{};
    router_layers_ = router_ != nullptr ? router_->layers() : LayerSet{};
    control_layers_ = LayerSet{};
    for (std::uint32_t i = 0; i < control_count_; ++i) {
        control_each_[i] = control_[i]->layers();
        control_layers_.merge(control_each_[i]);
    }
}

ExpertPrediction HookChain::dispatch_lookahead(int layer_idx, const void* hidden_device_ptr, int num_tokens,
                                               void* cuda_stream) {
    if (!predictor_layers_.test(layer_idx)) return ExpertPrediction{};
    ExpertPrediction prediction = predictor_->on_layer_lookahead(layer_idx, hidden_device_ptr, num_tokens, cuda_stream);
    if (prediction.count > 0 && prediction.expert_ids != nullptr && !prediction.prefetch_submitted &&
        sink_ != nullptr) {
        sink_->request_prefetch(prediction.target_layer, prediction.expert_ids, prediction.count);
        prediction.prefetch_submitted = true;
    }
    return prediction;
}

void HookChain::dispatch_residual(int layer_idx, void* hidden_device_ptr, int num_tokens, int hidden_dim,
                                  int dtype, void* cuda_stream) {
    if (!control_layers_.test(layer_idx)) return;
    for (std::uint32_t i = 0; i < control_count_; ++i) {
        if (control_each_[i].test(layer_idx))
            control_[i]->on_layer_residual(layer_idx, hidden_device_ptr, num_tokens, hidden_dim, dtype, cuda_stream);
    }
}

RouterAction HookChain::dispatch_router(const RouterRequest& request, const RouterSelection& selection) {
    if (!router_layers_.test(request.layer_idx)) return RouterAction::Unchanged;
    const RouterAction action = router_->on_router_scores(request, selection);
    // A selection needs somewhere to be written. Without both outputs the
    // engine still has to pick the experts itself.
    if (action == RouterAction::Selected &&
        (selection.expert_ids_device_ptr == nullptr || selection.weights_device_ptr == nullptr))
        return RouterAction::Biased;
    return action;
}

}  // namespace shuntmod::plugins
