// What a session runs with, given what the user asked for and what the model can do.
// The rule: Vision, Prompt Cache, Tools and Thinking are on for every model that
// declares support, until the user switches one off (--no-vision and friends).
#pragma once
#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "shuntmod/core/execution_config.hpp"

namespace shuntmod::core {

// The model families of the modular engine, as ModelCapabilities::family_id names them.
inline constexpr std::array<std::string_view, 6> kFamilyIds{"hy41", "qwen4", "glimmer", "nano", "inkling", "dsv41"};

bool is_known_family(std::string_view family_id) noexcept;

struct EnabledCapabilities {
    bool vision = false;
    bool prompt_cache = false;
    bool tools = false;
    bool thinking = false;
};

// A capability is on when the user left it on and the model supports it.
constexpr EnabledCapabilities enabled_capabilities(const CapabilityDefaults& wanted,
                                                   const ModelCapabilities& model) noexcept {
    return {wanted.vision && model.supports_vision, wanted.prompt_cache && model.supports_prompt_cache,
            wanted.tools && model.supports_tools, wanted.thinking && model.supports_thinking};
}

// The parallel mode two degrees imply: tp when only --tp is above 1, ep when only
// --ep is, hybrid when both are, one GPU when neither is.
constexpr ParallelMode derive_parallel_mode(int tp_degree, int ep_degree) noexcept {
    if (tp_degree > 1 && ep_degree > 1) return ParallelMode::Hybrid;
    if (tp_degree > 1) return ParallelMode::TP;
    if (ep_degree > 1) return ParallelMode::EP;
    return ParallelMode::Single;
}

// --specdec auto means the model's own drafter, or none when it has none.
constexpr SpecDecKind resolve_specdec(SpecDecKind wanted, const ModelCapabilities& model) noexcept {
    return wanted == SpecDecKind::Auto ? model.native_specdec : wanted;
}

// The companion picture-reader files beside a model, best first. `model_path` is the
// model file or its folder. The folder and its `vision` subfolder are searched for
// mmproj*.gguf, then *mmproj*.gguf, *vision*.gguf and *vision*.strata; names sort
// without case inside each group. The model file itself is never a candidate.
std::vector<std::string> vision_companion_candidates(std::string_view model_path);

// The best candidate, or an empty string when the folder has none.
std::string discover_vision_companion(std::string_view model_path);

// What this model cannot run of a config that is valid on its own: a parallel mode
// it lacks, expert options on a model without experts. Empty when all is well.
std::vector<std::string> capability_errors(const ExecutionConfig& config, const ModelCapabilities& model);

} // namespace shuntmod::core
