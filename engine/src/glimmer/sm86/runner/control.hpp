#pragma once
#include "tundra/core/additive_cvec.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace glimmer {
struct Control {
    std::vector<float> directions;
    int first = 1, last = 51;
    float scale = 1.0f;

    // Strictly-additive control vector (`general.architecture == "tundra.controlvector.add"`).
    bool additive = false;
    bool scale_explicit = false;
    float target_scale = tundra::core::kDefaultAdditiveCvecScale;
    float baked_scale = 1.0f;
    float active_alpha = 0.0f;
    int t_start = tundra::core::kDefaultAdditiveCvecStart;
    int t_ramp = 0;
    tundra::core::CvecGateMode gate = tundra::core::CvecGateMode::Think;
    int deadline = tundra::core::kDefaultAdditiveCvecDeadline;
    uint64_t layer_mask = 0;
    uint64_t digest = 0;
    tundra::core::AdditiveCvecData additive_data;

    void load(const std::string& path, const std::string& strength, const std::string& range);
    void load(const std::string& path,
              const std::string& strength, bool scale_explicit,
              const std::string& range, bool range_explicit,
              const std::string& start_str, bool start_explicit,
              const std::string& gate_str,
              const std::string& deadline_str, bool deadline_explicit,
              bool gate_explicit = false);
};
}
