// Disk sessions must bind the loaded adapter, even for equal pass counts.
// See alesha-pro/Strata 058e4cad9. Use the current engine's file and switch lists.
#pragma once
#include "strata/core/conversation_file.hpp"
#include "strata/kernels/loop_adapter.hpp"

namespace ampere::looped {
inline void inputs(std::vector<strata::core::SessionModelFile>& files,
                   const strata::kernels::LoopAdapter& adapter) {
    if (!adapter.loaded()) return;
    const auto& path = adapter.ckpt_path;
    files.push_back({"loop_adapter", path});
    const auto dot = path.rfind(".safetensors");
    if (dot != std::string::npos && dot + 12 == path.size())
        files.push_back({"loop_adapter config", path.substr(0, dot) + ".json", true});
}

inline void settings(strata::core::SessionConfig& config, const strata::kernels::LoopAdapter& adapter,
                     const std::string& coda) {
    if (!adapter.loaded()) return;
    const auto key = strata::kernels::loop_cache_key_for(true, adapter.num_passes, adapter.cd_omega,
        adapter.cd_thinking, adapter.think_start_id, adapter.think_end_id,
        unsigned(adapter.s_hat_rms) | (unsigned(adapter.delta_rms) << 1));
    config.switches.emplace_back("loop_key_lo", static_cast<uint32_t>(key));
    config.switches.emplace_back("loop_key_hi", key >> 32);
    if (adapter.dual_coda) config.switches.emplace_back("loop_coda_" + coda, 1);
}
}
