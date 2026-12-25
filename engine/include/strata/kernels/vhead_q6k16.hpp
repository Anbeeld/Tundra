// include/strata/kernels/vhead_q6k16.hpp - the verify head's Q6_K matvec for 9..16 columns in one pass (dec2).
//
// The one-pass kernel follows native_mmvq_il's four partial sums and warp reduction.
// The parity test compares each output to a group of at most eight columns.
// The verifier selects it only when STRATA_HEAD_IL16=1 and the bitplane path declined.
#pragma once

#include <cstddef>

namespace strata::kernels {

/// Build and device eligibility shared by the router and head. Each has a separate opt-in.
bool vhead_q6k16_supported();
/// Bytes of the 16-column interleaved activation copy for n_in inputs.
std::size_t vhead_q6k16_il_bytes(int n_in);
/// y[c * n_out + r] = row r of the Q6_K matrix `w` (n_out x n_in) dot column c of the q8_1 activations `x_q8_1`
/// (ncols contiguous columns of n_in / 32 blocks), c < ncols, 9 <= ncols <= 16; `x_il` is vhead_q6k16_il_bytes of
/// scratch.  Returns false (nothing launched) where it does not apply.
bool vhead_q6k16(const void* w, const void* x_q8_1, void* x_il, float* y, int n_in, int n_out, int ncols, void* stream);

}  // namespace strata::kernels
