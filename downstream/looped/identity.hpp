// Disk sessions must bind the loaded adapter, even for equal pass counts.
// See alesha-pro/Strata 058e4cad9. Use the current engine's file and switch lists.
#pragma once
#include "strata/core/conversation_file.hpp"
#include "strata/kernels/loop_adapter.hpp"

namespace ampere::looped {
// The native store is process-wide. A modular checkpoint is staged just for
// upload, so cache keys must name the immutable GGUF, not its transient copy.
struct CheckpointOrigin {
    const strata::kernels::LoopAdapter* adapter = nullptr;
    std::string path;
};
inline CheckpointOrigin origin;

inline void inputs(strata::core::SessionInputs& in, const strata::kernels::LoopAdapter& adapter) {
    if (adapter.loaded()) in.loop_adapter = origin.adapter == &adapter ? origin.path : adapter.ckpt_path;
}

inline void settings(strata::core::SessionConfig& config, const strata::kernels::LoopAdapter& adapter,
                     const std::string& coda) {
    if (!adapter.loaded()) return;
    config.loop_passes = adapter.num_passes;
    config.loop_cd_omega = adapter.cd_omega;
    const auto key = strata::kernels::loop_cache_key_for(true, adapter.num_passes, adapter.cd_omega,
        adapter.cd_thinking, adapter.think_start_id, adapter.think_end_id,
        unsigned(adapter.s_hat_rms) | (unsigned(adapter.delta_rms) << 1));
    config.switches.emplace_back("loop_key_lo", static_cast<uint32_t>(key));
    config.switches.emplace_back("loop_key_hi", key >> 32);
    if (adapter.dual_coda) config.switches.emplace_back("loop_coda_" + coda, 1);
}
}
