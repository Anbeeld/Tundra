// include/strata/kernels/cpu/native_asym.hpp - asymmetric gate/up native expert metadata and CPU dispatch.
//
// Stored as a sidecar beside ExpertLayout (expert_layout.cpp) so symmetric layers keep their exact
// NativeFmt / ExpertLayout representation and CUDA fast paths with zero overhead.
#pragma once

#include "strata/kernels/cpu/native_expert.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels::cpu {

/// Per-layer asymmetric gate/up metadata, indexed by ExpertLayout layer index (NativeFmt::layer).
struct NativeAsymFmt {
    int up_type = 0;         ///< GGUF quant type id of up projection (== f.gu_type when symmetric)
    int up_act = 0;          ///< activation quant type id required by up_type
    size_t up_row = 0;       ///< bytes per up row (n_embd values)
    bool asym = false;       ///< true iff up_type != f.gu_type
};

/// Build NativeFmt + NativeAsymFmt for an arbitrary (gate_type, up_type, d_type) triple.
/// When gate_type == up_type, fills NativeFmt identically to native_fmt(...) and marks out_asym.asym = false.
bool native_fmt_asym(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff,
                     NativeFmt& out_fmt, NativeAsymFmt& out_asym, std::string& err);

/// Global per-layer asymmetric table populated by expert_layout_load() in expert_layout.cpp.
bool expert_layout_has_asym() noexcept;
const std::vector<NativeAsymFmt>& expert_layout_asym() noexcept;
const NativeAsymFmt* expert_layer_asym(int layer) noexcept;
bool expert_layer_is_asym(int layer) noexcept;

/// Effective up-projection type, row stride, and activation type for a NativeFmt.
/// Falls back to f.gu_type / f.gu_row / f.gu_act for symmetric or standalone NativeFmt instances.
int native_up_type(const NativeFmt& f) noexcept;
size_t native_up_row(const NativeFmt& f) noexcept;
int native_up_act(const NativeFmt& f) noexcept;

/// Internal setter called by expert_layout_load().
void expert_layout_set_asym(std::vector<NativeAsymFmt> asym) noexcept;

/// Quantize float x[n] into `act_type` (same representation as native_quant_act).
bool native_quant_act_type(int act_type, const float* x, int n, void* dst) noexcept;

/// Byte size of one quantized activation vector of length `n` for `act_type`.
size_t native_act_bytes_for(int act_type, int n) noexcept;

/// Direct CPU asymmetric gate/up + SwiGLU row compute:
///   gate rows at blob + 0 (f.gu_type, f.gu_row), up rows at blob + f.up_off (af.up_type, af.up_row).
/// If `up_act` is nullptr and `af.up_act == f.gu_act`, reuses `gate_act` with zero extra work;
/// if `af.up_act != f.gu_act`, converts `gate_act` into `af.up_act` on stack/scratch automatically.
void native_gu_rows_asym(const NativeFmt& f, const NativeAsymFmt& af, const uint8_t* blob,
                         const void* const* gate_act, const void* const* up_act, int nt,
                         float* const* ff, int r0, int r1, bool invariant = false);

}  // namespace strata::kernels::cpu
