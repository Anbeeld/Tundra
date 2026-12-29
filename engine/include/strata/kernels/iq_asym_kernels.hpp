// include/strata/kernels/iq_asym_kernels.hpp - GPU grouped expert and FP16 dequant kernels
// for asymmetric MoE layers where ffn_gate_exps and ffn_up_exps use different GGUF quant formats.
//
// Kept in a separate header + CUDA translation unit so symmetric layers (gate_type == up_type)
// keep their untouched fast path in iq_kernels.cu with zero register/spill/code-size impact.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct NativeAsymLayout {
    int gate_type = 0;
    int up_type = 0;
    int d_type = 0;
    int64_t n_embd = 0;
    int64_t n_ff = 0;
    size_t gate_row = 0;
    size_t up_row = 0;
    size_t d_row = 0;
    size_t up_off = 0;
    size_t down_off = 0;
    size_t bytes = 0;
    int had_block = 0;
    const float* d_signs = nullptr;
};

#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
inline bool native_expert_asym_supported(int, int, int, int64_t, int64_t) noexcept { return false; }
inline NativeAsymLayout native_expert_asym_layout(int, int, int, int64_t, int64_t) noexcept { return {}; }
inline void native_expert_grouped_asym(const NativeAsymLayout&, const unsigned long long*, const int32_t*,
                                       const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t,
                                       const void*, void*, float*, void*, int64_t = 0) {}
inline void iq_dequant_gu_f16_asym(int, int, const void*, const void*, int64_t, int64_t, uint16_t*, void*) {}
#else
/// True iff the asymmetric GPU kernels support (gate_type, up_type, d_type) at (n_embd, n_ff).
bool native_expert_asym_supported(int gate_type, int up_type, int d_type,
                                  int64_t n_embd, int64_t n_ff) noexcept;

/// Compute the packed blob layout [gate | up | down] for an asymmetric (or symmetric) expert.
NativeAsymLayout native_expert_asym_layout(int gate_type, int up_type, int d_type,
                                           int64_t n_embd, int64_t n_ff) noexcept;

/// Grouped MoE expert execution on GPU for asymmetric gate_type != up_type layers.
/// Signature and scratch capacity match native_expert_grouped exactly.
void native_expert_grouped_asym(const NativeAsymLayout& L,
                                const unsigned long long* grp_ptr, const int32_t* grp_start,
                                const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                const void* x_q8_1, void* scratch, float* out,
                                void* stream, int64_t grid_groups = 0);

/// Row-interleaved FP16 dequantization matching iq_dequant_gu_f16 output layout:
///   row 2*r = gate[r] (gate_type), row 2*r + 1 = up[r] (up_type), for r = 0 .. n_ff - 1.
void iq_dequant_gu_f16_asym(int gate_type, int up_type, const void* gate, const void* up,
                            int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream);
#endif

}  // namespace strata::kernels
