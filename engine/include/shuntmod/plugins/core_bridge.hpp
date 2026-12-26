// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Alexey Fateev (alesha-pro)
#pragma once
// Bridge from shuntmod::core::ExecutionConfig (the parsed command line) to the
// plugin host's ModuleRequests. Header only, so shuntmod_plugins itself builds
// without the core headers; include this where both are available.

#include "shuntmod/core/execution_config.hpp"
#include "shuntmod/plugins/plugin_api.hpp"

#include <utility>

namespace shuntmod::plugins {

static_assert(static_cast<int>(DrafterKind::DFlash2) == static_cast<int>(core::SpecDecKind::DFlash2) &&
              static_cast<int>(DrafterKind::DFly) == static_cast<int>(core::SpecDecKind::DFly) &&
              static_cast<int>(DrafterKind::DSpark) == static_cast<int>(core::SpecDecKind::DSpark) &&
              static_cast<int>(DrafterKind::MTP) == static_cast<int>(core::SpecDecKind::MTP),
              "DrafterKind and core::SpecDecKind share their numbering");

// The drafter a session runs: --specdec off gives None, auto gives the
// model's native drafter (None when the model has none), anything else is
// taken as asked.
[[nodiscard]] constexpr DrafterKind resolve_drafter(core::SpecDecKind requested,
                                                    core::SpecDecKind native) noexcept {
    const core::SpecDecKind chosen = requested == core::SpecDecKind::Auto ? native : requested;
    switch (chosen) {
        case core::SpecDecKind::DFlash2: return DrafterKind::DFlash2;
        case core::SpecDecKind::DFly: return DrafterKind::DFly;
        case core::SpecDecKind::DSpark: return DrafterKind::DSpark;
        case core::SpecDecKind::MTP: return DrafterKind::MTP;
        case core::SpecDecKind::Auto:
        case core::SpecDecKind::Off: break;
    }
    return DrafterKind::None;
}

// Everything the plugin host needs from an execution config. `native_specdec`
// is ModelCapabilities::native_specdec of the adapter that runs the model.
[[nodiscard]] inline ModuleRequests requests_from(const core::ExecutionConfig& config,
                                                  core::SpecDecKind native_specdec) {
    ModuleRequests requests;
    requests.expert_predictor_path = config.expert_predictor_path;
    requests.control_vectors.reserve(config.control_vectors.size());
    for (const core::ControlVecSpec& spec : config.control_vectors) {
        ControlVectorRequest request;
        request.path = spec.path;
        request.scale = spec.scale;
        request.layer_begin = spec.layer_begin;
        request.layer_end = spec.layer_end;
        requests.control_vectors.push_back(std::move(request));
    }
    requests.drafter = resolve_drafter(config.specdec_kind, native_specdec);
    requests.drafter_path = config.drafter_path;
    requests.router_plugin_spec = config.router_plugin_spec;
    requests.looped_adapter_path = config.looped_adapter_path;
    return requests;
}

}  // namespace shuntmod::plugins
