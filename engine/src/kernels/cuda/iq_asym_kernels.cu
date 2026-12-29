// src/kernels/cuda/iq_asym_kernels.cu - GPU grouped MoE and FP16 dequant kernels for asymmetric
// MoE layers where ffn_gate_exps and ffn_up_exps use distinct GGUF quantization formats.
//
// Isolated in its own CUDA translation unit so symmetric layers (gate_type == up_type) remain
// on the untouched iq_kernels.cu fast path with zero register or spill impact.

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include "strata/kernels/iq_asym_kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/quant/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

inline bool asym_type_ok(int t, int64_t K) noexcept {
    if (K <= 0) return false;
    switch (t) {
    case 2:  // Q4_0
    case 3:  // Q4_1
    case 6:  // Q5_0
    case 7:  // Q5_1
    case 8:  // Q8_0
    case 20: // IQ4_NL
        return (K % 32) == 0;
    case 42: // Q2_0
        return (K % 64) == 0;
    case 10: // Q2_K
    case 11: // Q3_K
    case 12: // Q4_K
    case 13: // Q5_K
    case 14: // Q6_K
    case 16: // IQ2_XXS
    case 17: // IQ2_XS
    case 18: // IQ3_XXS
    case 19: // IQ1_S
    case 21: // IQ3_S
    case 22: // IQ2_S
    case 23: // IQ4_XS
    case 29: // IQ1_M
        return (K % 256) == 0;
    default:
        return false;
    }
}

__device__ __forceinline__ uint16_t ld_u16_u(const uint8_t* p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

__device__ __forceinline__ uint32_t ld_u32_u(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

__device__ __forceinline__ float ld_f16_u(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16_u(p)));
}

__device__ __forceinline__ void k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Decode 8 consecutive elements starting at (k0 + lane * 8) within row `row`.
// Caller guarantees (k0 + lane * 8) < K and (k0 % 256 == 0).
template<int T>
__device__ __forceinline__ void asym_decode8(const uint8_t* row, int k0, int lane, float (&w)[8]) {
    const int ib32 = lane >> 2;  // 0..7 within the 256-value chunk
    const int l = lane & 3;      // 0..3 (which 8-value slice within the 32-value group)

    if constexpr (T == 19) {  // IQ1_S: 50 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 50u;
        const float d = ld_f16_u(blk);
        const uint8_t* qs = blk + 2;
        const uint16_t qhv = ld_u16_u(blk + 34 + ib32 * 2);
        const float dl = d * (float) (2 * ((qhv >> 12) & 7) + 1);
        const float delta = (qhv & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
        const uint32_t idx = (uint32_t) qs[ib32 * 4 + l] | (((uint32_t) (qhv >> (3 * l)) & 7u) << 8);
        const uint32_t g = iq1s_grid_gpu[idx];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = dl * ((float) ((g >> (8 * j)) & 0x0fu) + delta);
            w[j + 4] = dl * ((float) ((g >> (8 * j + 4)) & 0x0fu) + delta);
        }
    } else if constexpr (T == 29) {  // IQ1_M: 56 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 56u;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        const uint8_t* sc = blk + 48;
        const uint16_t s0 = ld_u16_u(sc + 0);
        const uint16_t s1 = ld_u16_u(sc + 2);
        const uint16_t s2 = ld_u16_u(sc + 4);
        const uint16_t s3 = ld_u16_u(sc + 6);
        const uint16_t d_bits = (uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00f0u) |
                                            ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u));
        const float d = __half2float(__ushort_as_half(d_bits));
        const uint16_t sc_cur = ld_u16_u(sc + (ib32 >> 1) * 2);
        const int shift_sc = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
        const float dl = d * (float) (2 * ((sc_cur >> shift_sc) & 7) + 1);
        const uint8_t qhb = qh[ib32 * 2 + (l >> 1)];
        const uint32_t idx = (uint32_t) qs[ib32 * 4 + l] |
                             (((uint32_t) qhb << ((l & 1) ? 4 : 8)) & 0x700u);
        const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
        const uint32_t g = iq1s_grid_gpu[idx];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = dl * ((float) ((g >> (8 * j)) & 0x0fu) + delta);
            w[j + 4] = dl * ((float) ((g >> (8 * j + 4)) & 0x0fu) + delta);
        }
    } else if constexpr (T == 16) {  // IQ2_XXS: 66 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 66u;
        const float d = ld_f16_u(blk);
        const uint8_t* qs = blk + 2 + ib32 * 8;
        const uint32_t aux0 = ld_u32_u(qs);
        const uint32_t aux1 = ld_u32_u(qs + 4);
        const float db = d * (0.5f + (float) (aux1 >> 28)) * 0.25f;
        const uint32_t idx = (aux0 >> (8 * l)) & 0xffu;
        const uint8_t sg = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
        const uint64_t g = iq2xxs_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = db * (float) ((g >> (8 * j)) & 0xffu);
            w[j] = (sg & (1u << j)) ? -v : v;
        }
    } else if constexpr (T == 17) {  // IQ2_XS: 74 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 74u;
        const float d = ld_f16_u(blk);
        const uint8_t scb = blk[66 + ib32];
        const float db = d * (0.5f + (float) ((l >= 2) ? (scb >> 4) : (scb & 0x0fu))) * 0.25f;
        const uint16_t qsv = ld_u16_u(blk + 2 + (ib32 * 4 + l) * 2);
        const uint8_t sg = ksigns_iq2xs[qsv >> 9];
        const uint64_t g = iq2xs_grid[qsv & 511u];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = db * (float) ((g >> (8 * j)) & 0xffu);
            w[j] = (sg & (1u << j)) ? -v : v;
        }
    } else if constexpr (T == 22) {  // IQ2_S: 82 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 82u;
        const float d = ld_f16_u(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t qhb = blk[66 + ib32];
        const uint8_t scb = blk[74 + ib32];
        const float db = d * (0.5f + (float) ((l >= 2) ? (scb >> 4) : (scb & 0x0fu))) * 0.25f;
        const uint32_t idx = (uint32_t) qs[ib32 * 4 + l] | (((uint32_t) qhb << (8 - 2 * l)) & 0x300u);
        const uint8_t sg = qs[32 + ib32 * 4 + l];
        const uint64_t g = iq2s_grid[idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = db * (float) ((g >> (8 * j)) & 0xffu);
            w[j] = (sg & (1u << j)) ? -v : v;
        }
    } else if constexpr (T == 18) {  // IQ3_XXS: 98 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 98u;
        const float d = ld_f16_u(blk);
        const uint8_t* qs = blk + 2;
        const uint32_t aux32 = ld_u32_u(qs + 64 + ib32 * 4);
        const float db = d * (0.5f + (float) (aux32 >> 28)) * 0.5f;
        const uint8_t sg = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
        const uint32_t g1 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
        const uint32_t g2 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v1 = db * (float) ((g1 >> (8 * j)) & 0xffu);
            const float v2 = db * (float) ((g2 >> (8 * j)) & 0xffu);
            w[j]     = (sg & (1u << j)) ? -v1 : v1;
            w[j + 4] = (sg & (1u << (j + 4))) ? -v2 : v2;
        }
    } else if constexpr (T == 21) {  // IQ3_S: 110 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 110u;
        const float d = ld_f16_u(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t qhb = blk[66 + ib32];
        const uint8_t sg = blk[74 + ib32 * 4 + l];
        const uint8_t scb = blk[106 + (ib32 >> 1)];
        const float db = d * (float) (1 + 2 * ((ib32 & 1) ? (scb >> 4) : (scb & 0x0fu)));
        const uint32_t i1 = (uint32_t) qs[ib32 * 8 + 2 * l + 0] | (((uint32_t) qhb << (8 - 2 * l)) & 256u);
        const uint32_t i2 = (uint32_t) qs[ib32 * 8 + 2 * l + 1] | (((uint32_t) qhb << (7 - 2 * l)) & 256u);
        const uint32_t g1 = iq3s_grid[i1];
        const uint32_t g2 = iq3s_grid[i2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v1 = db * (float) ((g1 >> (8 * j)) & 0xffu);
            const float v2 = db * (float) ((g2 >> (8 * j)) & 0xffu);
            w[j]     = (sg & (1u << j)) ? -v1 : v1;
            w[j + 4] = (sg & (1u << (j + 4))) ? -v2 : v2;
        }
    } else if constexpr (T == 23) {  // IQ4_XS: 136 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 136u;
        const float d = ld_f16_u(blk);
        const uint16_t sh = ld_u16_u(blk + 2);
        const uint8_t* sl = blk + 4;
        const int ls = ((sl[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0f) | (((sh >> (2 * ib32)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = blk + 8 + ib32 * 16 + (l & 1) * 8;
        const int hi = (l >= 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t q = hi ? (qs[j] >> 4) : (qs[j] & 0x0fu);
            w[j] = dl * (float) kvalues_iq4nl[q];
        }
    } else if constexpr (T == 20) {  // IQ4_NL: 18 B / 32 vals
        const uint8_t* blk = row + (size_t) ((k0 >> 5) + ib32) * 18u;
        const float d = ld_f16_u(blk);
        const uint8_t* qs = blk + 2 + (l & 1) * 8;
        const int hi = (l >= 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t q = hi ? (qs[j] >> 4) : (qs[j] & 0x0fu);
            w[j] = d * (float) kvalues_iq4nl[q];
        }
    } else if constexpr (T == 10) {  // Q2_K: 84 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 84u;
        const uint8_t* scales = blk;
        const uint8_t* qs = blk + 16;
        const float d = ld_f16_u(blk + 80);
        const float dmin = ld_f16_u(blk + 82);
        const int half_idx = ib32 >> 2;          // 0 or 1 (128-val half)
        const int j_grp = ib32 & 3;              // 0..3 (shift = 2 * j_grp)
        const int is = half_idx * 8 + j_grp * 2 + (l >= 2 ? 1 : 0);
        const uint8_t sc = scales[is];
        const float dl = d * (float) (sc & 0x0fu);
        const float ml = dmin * (float) (sc >> 4);
        const int qoff = half_idx * 32 + (l >= 2 ? 16 : 0) + (l & 1) * 8;
        const int shift = j_grp * 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = (qs[qoff + j] >> shift) & 3;
            w[j] = dl * (float) q - ml;
        }
    } else if constexpr (T == 11) {  // Q3_K: 110 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 110u;
        const uint8_t* hmask = blk;
        const uint8_t* qs = blk + 32;
        const uint8_t* sc_raw = blk + 96;
        const float d_all = ld_f16_u(blk + 108);
        const int half_idx = ib32 >> 2;
        const int j_grp = ib32 & 3;
        const int is = half_idx * 8 + j_grp * 2 + (l >= 2 ? 1 : 0);
        // Decode 6-bit scale `is` from 12-byte packed scales
        const uint8_t lo4 = (is < 8) ? (sc_raw[is] & 0x0fu) : (sc_raw[is - 8] >> 4);
        const uint8_t hi2 = (sc_raw[8 + (is & 3)] >> (2 * (is >> 2))) & 3u;
        const int sc_val = (int) (lo4 | (hi2 << 4)) - 32;
        const float dl = d_all * (float) sc_val;
        const int qoff = half_idx * 32 + (l >= 2 ? 16 : 0) + (l & 1) * 8;
        const int hoff = (l >= 2 ? 16 : 0) + (l & 1) * 8;
        const int shift = j_grp * 2;
        const uint8_t hm_bit = (uint8_t) (1u << (half_idx * 4 + j_grp));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q2 = (qs[qoff + j] >> shift) & 3;
            const int q3 = q2 - ((hmask[hoff + j] & hm_bit) ? 0 : 4);
            w[j] = dl * (float) q3;
        }
    } else if constexpr (T == 12) {  // Q4_K: 144 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 144u;
        const float d = ld_f16_u(blk);
        const float dmin = ld_f16_u(blk + 2);
        uint8_t sc, mn;
        k4_scale_min(ib32, blk + 4, sc, mn);
        const float dl = d * (float) sc;
        const float ml = dmin * (float) mn;
        const uint8_t* qs = blk + 16 + (ib32 >> 1) * 32 + l * 8;
        const int hi = (ib32 & 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = hi ? (qs[j] >> 4) : (qs[j] & 0x0fu);
            w[j] = dl * (float) q - ml;
        }
    } else if constexpr (T == 13) {  // Q5_K: 176 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 176u;
        const float d = ld_f16_u(blk);
        const float dmin = ld_f16_u(blk + 2);
        uint8_t sc, mn;
        k4_scale_min(ib32, blk + 4, sc, mn);
        const float dl = d * (float) sc;
        const float ml = dmin * (float) mn;
        const uint8_t* qh = blk + 16 + l * 8;
        const uint8_t* qs = blk + 48 + (ib32 >> 1) * 32 + l * 8;
        const int hi = (ib32 & 1);
        const uint8_t ubit = (uint8_t) (1u << ib32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q4 = hi ? (qs[j] >> 4) : (qs[j] & 0x0fu);
            const int q5 = q4 + ((qh[j] & ubit) ? 16 : 0);
            w[j] = dl * (float) q5 - ml;
        }
    } else if constexpr (T == 14) {  // Q6_K: 210 B / 256 vals
        const uint8_t* blk = row + (size_t) (k0 >> 8) * 210u;
        const int half_idx = ib32 >> 2;
        const int q32 = ib32 & 3;
        const uint8_t* ql = blk + half_idx * 64 + ((q32 & 1) ? 32 : 0) + l * 8;
        const uint8_t* qh = blk + 128 + half_idx * 32 + l * 8;
        const int8_t* sc = (const int8_t*) (blk + 192 + half_idx * 8);
        const float d = ld_f16_u(blk + 208);
        const int is = (l >= 2) ? 1 : 0;
        const float dl = d * (float) sc[is + q32 * 2];
        const int hi_nib = (q32 >= 2);
        const int hshift = q32 * 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int lo4 = hi_nib ? (ql[j] >> 4) : (ql[j] & 0x0fu);
            const int hi2 = (qh[j] >> hshift) & 3;
            w[j] = dl * (float) ((lo4 | (hi2 << 4)) - 32);
        }
    } else if constexpr (T == 2) {  // Q4_0: 18 B / 32 vals
        const uint8_t* blk = row + (size_t) ((k0 >> 5) + ib32) * 18u;
        const float d = ld_f16_u(blk);
        const uint8_t* qs = blk + 2 + (l & 1) * 8;
        const int hi = (l >= 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = hi ? (qs[j] >> 4) : (qs[j] & 0x0fu);
            w[j] = (float) (q - 8) * d;
        }
    } else if constexpr (T == 3) {  // Q4_1: 20 B / 32 vals
        const uint8_t* blk = row + (size_t) ((k0 >> 5) + ib32) * 20u;
        const float d = ld_f16_u(blk);
        const float m = ld_f16_u(blk + 2);
        const uint8_t* qs = blk + 4 + (l & 1) * 8;
        const int hi = (l >= 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = hi ? (qs[j] >> 4) : (qs[j] & 0x0fu);
            w[j] = (float) q * d + m;
        }
    } else if constexpr (T == 6) {  // Q5_0: 22 B / 32 vals
        const uint8_t* blk = row + (size_t) ((k0 >> 5) + ib32) * 22u;
        const float d = ld_f16_u(blk);
        const uint32_t qh = ld_u32_u(blk + 2);
        const uint8_t* qs = blk + 6 + (l & 1) * 8;
        const int hi = (l >= 2);
        const int hbase = (l & 1) * 8 + (hi ? 16 : 0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q4 = hi ? (qs[j] >> 4) : (qs[j] & 0x0fu);
            const int q5 = q4 | (((int) (qh >> (hbase + j)) & 1) << 4);
            w[j] = (float) (q5 - 16) * d;
        }
    } else if constexpr (T == 7) {  // Q5_1: 24 B / 32 vals
        const uint8_t* blk = row + (size_t) ((k0 >> 5) + ib32) * 24u;
        const float d = ld_f16_u(blk);
        const float m = ld_f16_u(blk + 2);
        const uint32_t qh = ld_u32_u(blk + 4);
        const uint8_t* qs = blk + 8 + (l & 1) * 8;
        const int hi = (l >= 2);
        const int hbase = (l & 1) * 8 + (hi ? 16 : 0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q4 = hi ? (qs[j] >> 4) : (qs[j] & 0x0fu);
            const int q5 = q4 | (((int) (qh >> (hbase + j)) & 1) << 4);
            w[j] = (float) q5 * d + m;
        }
    } else if constexpr (T == 8) {  // Q8_0: 34 B / 32 vals
        const uint8_t* blk = row + (size_t) ((k0 >> 5) + ib32) * 34u;
        const float d = ld_f16_u(blk);
        const int8_t* qs = (const int8_t*) (blk + 2 + l * 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w[j] = (float) qs[j] * d;
        }
    } else if constexpr (T == 42) {  // Q2_0: 18 B / 64 vals
        const int b64 = (k0 >> 6) + (ib32 >> 1);
        const int off64 = (ib32 & 1) * 32 + l * 8;
        const uint8_t* blk = row + (size_t) b64 * 18u;
        const float d = ld_f16_u(blk);
        const uint8_t* qs = blk + 2 + (off64 >> 2);
        const uint8_t b0 = qs[0], b1 = qs[1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j]     = (float) ((int) ((b0 >> (2 * j)) & 3) - 1) * d;
            w[j + 4] = (float) ((int) ((b1 >> (2 * j)) & 3) - 1) * d;
        }
    }
}

__device__ __forceinline__ float dot8_q8_1(const float (&w)[8], const block_q8_1* xrow, int k0, int lane) {
    const block_q8_1& xb = xrow[(k0 >> 5) + (lane >> 2)];
    const float xd = __half2float(__low2half(xb.ds));
    const int8_t* qp = xb.qs + (lane & 3) * 8;
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = fmaf(w[j], (float) qp[j], s);
    return s * xd;
}

__device__ __forceinline__ float shfl_xor32(float v, int o) {
#if defined(__HIPCC__)
    return __shfl_xor(v, o, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, o);
#endif
}

__device__ __forceinline__ int shfl_xor32_i(int v, int o) {
#if defined(__HIPCC__)
    return __shfl_xor(v, o, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, o);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += shfl_xor32(v, o);
    return v;
}

// Grouped matvec kernel for one weight matrix inside an expert blob:
// - USE_ENT_TOK=true:  x_row = ent_tok[e], y_row = e        (gate or up projection)
// - USE_ENT_TOK=false: x_row = e,          y_row = ent_dst[e] (down projection)
template<int T, bool USE_ENT_TOK>
__global__ void __launch_bounds__(256, 2) asym_gemv_grp_kernel(
        const unsigned long long* __restrict__ grp_ptr,
        const int32_t* __restrict__ grp_start,
        const int32_t* __restrict__ n_groups,
        const int32_t* __restrict__ idx_map,
        const block_q8_1* __restrict__ X,
        size_t mat_off, size_t row_bytes, int64_t N, int64_t K,
        float* __restrict__ Y) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= N) return;
    const int ng = *n_groups;
    const int kb = (int) (K >> 5);
    const size_t roff = mat_off + (size_t) r * row_bytes;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + roff;

        for (int e = e0; e < e1; e += 4) {
            const int m = (e1 - e < 4) ? (e1 - e) : 4;
            int xid0 = 0, xid1 = 0, xid2 = 0, xid3 = 0;
            if constexpr (USE_ENT_TOK) {
                xid0 = idx_map[e];
                if (m > 1) xid1 = idx_map[e + 1];
                if (m > 2) xid2 = idx_map[e + 2];
                if (m > 3) xid3 = idx_map[e + 3];
            } else {
                xid0 = e;
                xid1 = e + 1;
                xid2 = e + 2;
                xid3 = e + 3;
            }
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int k0 = 0; k0 < (int) K; k0 += 256) {
                if (k0 + lane * 8 < (int) K) {
                    float w[8];
                    asym_decode8<T>(wr, k0, lane, w);
                    a0 += dot8_q8_1(w, X + (size_t) xid0 * kb, k0, lane);
                    if (m > 1) a1 += dot8_q8_1(w, X + (size_t) xid1 * kb, k0, lane);
                    if (m > 2) a2 += dot8_q8_1(w, X + (size_t) xid2 * kb, k0, lane);
                    if (m > 3) a3 += dot8_q8_1(w, X + (size_t) xid3 * kb, k0, lane);
                }
            }
            a0 = warp_sum(a0);
            if (m > 1) a1 = warp_sum(a1);
            if (m > 2) a2 = warp_sum(a2);
            if (m > 3) a3 = warp_sum(a3);
            if (lane == 0) {
                if constexpr (USE_ENT_TOK) {
                    Y[(size_t) (e + 0) * N + r] = a0;
                    if (m > 1) Y[(size_t) (e + 1) * N + r] = a1;
                    if (m > 2) Y[(size_t) (e + 2) * N + r] = a2;
                    if (m > 3) Y[(size_t) (e + 3) * N + r] = a3;
                } else {
                    Y[(size_t) idx_map[e + 0] * N + r] = a0;
                    if (m > 1) Y[(size_t) idx_map[e + 1] * N + r] = a1;
                    if (m > 2) Y[(size_t) idx_map[e + 2] * N + r] = a2;
                    if (m > 3) Y[(size_t) idx_map[e + 3] * N + r] = a3;
                }
            }
        }
    }
}

template<bool USE_ENT_TOK>
void dispatch_asym_gemv(int T, dim3 grid, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* idx_map,
                        const block_q8_1* X, size_t mat_off, size_t row_bytes,
                        int64_t N, int64_t K, float* Y) {
#define ASYM_CASE(TY) \
    case TY: \
        asym_gemv_grp_kernel<TY, USE_ENT_TOK><<<grid, 256, 0, s>>>( \
            grp_ptr, grp_start, n_groups, idx_map, X, mat_off, row_bytes, N, K, Y); \
        return;
    switch (T) {
    ASYM_CASE(2)
    ASYM_CASE(3)
    ASYM_CASE(6)
    ASYM_CASE(7)
    ASYM_CASE(8)
    ASYM_CASE(10)
    ASYM_CASE(11)
    ASYM_CASE(12)
    ASYM_CASE(13)
    ASYM_CASE(14)
    ASYM_CASE(16)
    ASYM_CASE(17)
    ASYM_CASE(18)
    ASYM_CASE(19)
    ASYM_CASE(20)
    ASYM_CASE(21)
    ASYM_CASE(22)
    ASYM_CASE(23)
    ASYM_CASE(29)
    ASYM_CASE(42)
    default:
        std::fprintf(stderr, "native_expert_grouped_asym: unsupported GGUF type %d\n", T);
        std::exit(1);
    }
#undef ASYM_CASE
}

__global__ void __launch_bounds__(256) asym_swiglu_only_kernel(
        const float* __restrict__ gate, const float* __restrict__ up,
        float* __restrict__ h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    h[i] = (g / (1.0f + __expf(-g))) * up[i];
}

// Fused SwiGLU + block_q8_1 quantization: 1 warp per 32-element block.
__global__ void __launch_bounds__(256) asym_swiglu_q8_1_kernel(
        const float* __restrict__ gate, const float* __restrict__ up,
        block_q8_1* __restrict__ hq, int64_t n_blocks) {
    const int64_t blk = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const int64_t idx = blk * 32 + lane;
    const float g = gate[idx];
    const float vr = (g / (1.0f + __expf(-g))) * up[idx];
    const float v = isfinite(vr) ? vr : 0.0f;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, shfl_xor32(amax, o));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    hq[blk].qs[lane] = (int8_t) q;
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += shfl_xor32_i(sum, o);
    if (lane == 0) hq[blk].ds = __halves2half2(__float2half(d), __float2half(d * (float) sum));
}

__global__ void __launch_bounds__(256) asym_quant_q8_1_kernel(
        const float* __restrict__ h, block_q8_1* __restrict__ hq, int64_t n_blocks) {
    const int64_t blk = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float vr = h[blk * 32 + lane];
    const float v = isfinite(vr) ? vr : 0.0f;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, shfl_xor32(amax, o));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    hq[blk].qs[lane] = (int8_t) q;
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += shfl_xor32_i(sum, o);
    if (lane == 0) hq[blk].ds = __halves2half2(__float2half(d), __float2half(d * (float) sum));
}

// Row-interleaved FP16 dequantization for one half (EVEN_ROW: dst row 2*r = gate; !EVEN_ROW: dst row 2*r+1 = up).
template<int T, int ROW_PARITY>
__global__ void __launch_bounds__(256) asym_dequant_half_kernel(
        const uint8_t* __restrict__ src, size_t row_bytes, int64_t n_ff, int64_t n_embd,
        uint16_t* __restrict__ dst) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + warp;
    if (r >= n_ff) return;
    const uint8_t* row = src + (size_t) r * row_bytes;
    uint16_t* out = dst + (size_t) (2 * r + ROW_PARITY) * (size_t) n_embd;
    for (int k0 = 0; k0 < (int) n_embd; k0 += 256) {
        if (k0 + lane * 8 < (int) n_embd) {
            float w[8];
            asym_decode8<T>(row, k0, lane, w);
            uint16_t* o = out + k0 + lane * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = __half_as_ushort(__float2half(w[j]));
        }
    }
}

template<int ROW_PARITY>
void dispatch_asym_dequant_half(int T, dim3 grid, cudaStream_t s,
                                const uint8_t* src, size_t row_bytes,
                                int64_t n_ff, int64_t n_embd, uint16_t* dst) {
#define ASYM_DQ_CASE(TY) \
    case TY: \
        asym_dequant_half_kernel<TY, ROW_PARITY><<<grid, 256, 0, s>>>( \
            src, row_bytes, n_ff, n_embd, dst); \
        return;
    switch (T) {
    ASYM_DQ_CASE(2)
    ASYM_DQ_CASE(3)
    ASYM_DQ_CASE(6)
    ASYM_DQ_CASE(7)
    ASYM_DQ_CASE(8)
    ASYM_DQ_CASE(10)
    ASYM_DQ_CASE(11)
    ASYM_DQ_CASE(12)
    ASYM_DQ_CASE(13)
    ASYM_DQ_CASE(14)
    ASYM_DQ_CASE(16)
    ASYM_DQ_CASE(17)
    ASYM_DQ_CASE(18)
    ASYM_DQ_CASE(19)
    ASYM_DQ_CASE(20)
    ASYM_DQ_CASE(21)
    ASYM_DQ_CASE(22)
    ASYM_DQ_CASE(23)
    ASYM_DQ_CASE(29)
    ASYM_DQ_CASE(42)
    default:
        std::fprintf(stderr, "iq_dequant_gu_f16_asym: unsupported GGUF type %d\n", T);
        std::exit(1);
    }
#undef ASYM_DQ_CASE
}

inline void check_cuda(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: CUDA error: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool native_expert_asym_supported(int gate_type, int up_type, int d_type,
                                  int64_t n_embd, int64_t n_ff) noexcept {
    if (n_embd <= 0 || n_ff <= 0 || (n_ff % 32) != 0 || (n_embd % 32) != 0) return false;
    return asym_type_ok(gate_type, n_embd) &&
           asym_type_ok(up_type, n_embd) &&
           asym_type_ok(d_type, n_ff);
}

NativeAsymLayout native_expert_asym_layout(int gate_type, int up_type, int d_type,
                                           int64_t n_embd, int64_t n_ff) noexcept {
    NativeAsymLayout L;
    L.gate_type = gate_type;
    L.up_type = up_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gate_row = strata::quant::row_bytes(gate_type, n_embd);
    L.up_row = strata::quant::row_bytes(up_type, n_embd);
    L.d_row = strata::quant::row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gate_row;
    L.down_off = L.up_off + (size_t) n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    return L;
}

void native_expert_grouped_asym(const NativeAsymLayout& L,
                                const unsigned long long* grp_ptr, const int32_t* grp_start,
                                const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                                const void* x_q8_1, void* scratch, float* out,
                                void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    const int64_t gy = (grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;

    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255u) & ~(size_t) 255u;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;

    const dim3 g_gu((unsigned) ((L.n_ff + 7) / 8), (unsigned) gy);
    dispatch_asym_gemv<true>(L.gate_type, g_gu, s, grp_ptr, grp_start, n_groups, ent_tok,
                             X, 0, L.gate_row, L.n_ff, L.n_embd, gate);
    dispatch_asym_gemv<true>(L.up_type, g_gu, s, grp_ptr, grp_start, n_groups, ent_tok,
                             X, L.up_off, L.up_row, L.n_ff, L.n_embd, up);

    const int64_t n_elems = cap_entries * L.n_ff;
    const int64_t n_blocks = n_elems / 32;
    if (L.had_block > 0) {
        asym_swiglu_only_kernel<<<(unsigned) ((n_elems + 255) / 256), 256, 0, s>>>(gate, up, h, n_elems);
        strata::kernels::hadamard_rows(h, h, (int) cap_entries, (int) L.n_ff, L.had_block, L.d_signs, stream);
        asym_quant_q8_1_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, s>>>(h, hq, n_blocks);
    } else {
        asym_swiglu_q8_1_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, s>>>(gate, up, hq, n_blocks);
    }

    const dim3 g_dn((unsigned) ((L.n_embd + 7) / 8), (unsigned) gy);
    dispatch_asym_gemv<false>(L.d_type, g_dn, s, grp_ptr, grp_start, n_groups, ent_dst,
                              hq, L.down_off, L.d_row, L.n_embd, L.n_ff, out);
    check_cuda("native_expert_grouped_asym");
}

void iq_dequant_gu_f16_asym(int gate_type, int up_type, const void* gate, const void* up,
                            int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream) {
    if (n_ff <= 0 || n_embd <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    const size_t gate_row = strata::quant::row_bytes(gate_type, n_embd);
    const size_t up_row = strata::quant::row_bytes(up_type, n_embd);
    const dim3 g((unsigned) ((n_ff + 7) / 8));
    dispatch_asym_dequant_half<0>(gate_type, g, s, (const uint8_t*) gate, gate_row, n_ff, n_embd, dst);
    dispatch_asym_dequant_half<1>(up_type, g, s, (const uint8_t*) up, up_row, n_ff, n_embd, dst);
    check_cuda("iq_dequant_gu_f16_asym");
}

}  // namespace strata::kernels
