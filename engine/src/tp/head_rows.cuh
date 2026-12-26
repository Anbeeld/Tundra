// SPDX-License-Identifier: MIT
// Shared Rule E matrix rows. Keep the lane assignment and FMA order identical
// for a complete matrix and a vocabulary slice.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef DEC_ABLATE
#define DEC_ABLATE 0
#endif

namespace strata::tp::rows {
constexpr int kTypeQ8_0 = 8, kTypeQ4_K = 12, kTypeQ6_K = 14;
__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int r = c;
    r += ((a << 24) >> 24) * ((b << 24) >> 24);
    r += ((a << 16) >> 24) * ((b << 16) >> 24);
    r += ((a << 8) >> 24) * ((b << 8) >> 24);
    r += (a >> 24) * (b >> 24);
    return r;
#endif
}

__device__ __forceinline__ unsigned ld_u16(const char* p) { return __ldg(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ unsigned ld_u32(const char* p) { return __ldg(reinterpret_cast<const unsigned*>(p)); }
/// A 4-byte value at a 2-byte aligned address.
__device__ __forceinline__ unsigned ld_u32_h(const char* p) { return ld_u16(p) | (ld_u16(p + 2) << 16); }
__device__ __forceinline__ float ld_f32(const char* p) { return __ldg(reinterpret_cast<const float*>(p)); }
__device__ __forceinline__ int ld_i32(const char* p) { return __ldg(reinterpret_cast<const int*>(p)); }
__device__ __forceinline__ float2 ld_f32x2(const char* p) { return __ldg(reinterpret_cast<const float2*>(p)); }
__device__ __forceinline__ int4 ld_i32x4(const char* p) { return __ldg(reinterpret_cast<const int4*>(p)); }
__device__ __forceinline__ float4 ld_f32x4(const char* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float h2f(unsigned bits) { return __half2float(__ushort_as_half(static_cast<unsigned short>(bits))); }


template <int T>
struct WType;
template <>
struct WType<kTypeQ8_0> {
    static constexpr int kBlockElems = 32, kBlockBytes = 34;
};
template <>
struct WType<kTypeQ4_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 144;
};
template <>
struct WType<kTypeQ6_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 210;
};

// ---------------------------------------------------------------------------------------------------------------
// Row functions: add the lane's share of S weight rows' products into acc[s][j] for each of the nc active columns.
// wr[s]: row s; xb: first column's image, cs: byte distance between columns.
// ---------------------------------------------------------------------------------------------------------------

// Activation image accessors (Rule E): column base xc (16-byte aligned), K values, dsz bytes between d and s.
//   q of block b: xc + 32 b;  d of block b: float at xc + K + 4 b;  s of block b: float at xc + K + dsz + 4 b.

template <int NC, int S>
struct Q8Tile {   // one warp iteration's loads of one lane: S weight streams and NC activation columns
    float dw[S];
    unsigned v[S][4];
    float da[NC];
    int4 a[NC];
};

template <int NC, int S>
__device__ __forceinline__ void q8_load(Q8Tile<NC, S>& t, const char* const (&wr)[S], const char* xb, size_t cs, int K, int nc,
                                        int b, int part) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const char* wp = wr[s] + 34 * b;
        t.dw[s] = (DEC_ABLATE == 2) ? 0.5f : h2f(ld_u16(wp));
        // the 16 quants start at wp + 2 + 16 part, 2-byte aligned: four aligned words from the word below, the tail as a
        // 16-bit load (never a byte past the block), and a funnel shift when the start is odd-halfword
        const char* a = wp + 2 + 16 * part;
        const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
        const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
        const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
        const unsigned w0 = (DEC_ABLATE == 2) ? (unsigned) b : ld_u32(base), w1 = (DEC_ABLATE == 2) ? (unsigned) (b * 3) : ld_u32(base + 4),
                       w2 = (DEC_ABLATE == 2) ? (unsigned) (b + s) : ld_u32(base + 8), w3 = (DEC_ABLATE == 2) ? (unsigned) (b ^ s) : ld_u32(base + 12);
        const unsigned tl = (DEC_ABLATE == 2) ? 7u : ld_u16(a + 14);
        t.v[s][0] = __funnelshift_r(w0, w1, sh);
        t.v[s][1] = __funnelshift_r(w1, w2, sh);
        t.v[s][2] = __funnelshift_r(w2, w3, sh);
        t.v[s][3] = __funnelshift_r(w3, tl, sh);
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (j < nc) {
            const char* xc = xb + j * cs;
            t.da[j] = (DEC_ABLATE == 1) ? 1.0f + 0.01f * (float) (b + j) : ld_f32(xc + K + 4 * b);
            t.a[j] = (DEC_ABLATE == 1) ? make_int4(b + j, b * j, b ^ j, b - j) : ld_i32x4(xc + 32 * (size_t) b + 16 * part);
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q8_0(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int K, int nc,
                                         int lane, float (&acc)[S][NC]) {
    // lane = 2 * (block % 16) + part: 16 of the 32 quants of one block. The loads of the next warp iteration are issued
    // before the current one is computed (the DRAM latency, not the arithmetic, is what the loop must hide).
    const int part = lane & 1;
    const int bl = lane >> 1;
    Q8Tile<NC, S> cur, nxt;
    if (bl < nb) q8_load<NC, S>(cur, wr, xb, cs, K, nc, bl, part);
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b0 + 16 + bl < nb) q8_load<NC, S>(nxt, wr, xb, cs, K, nc, b0 + 16 + bl, part);
        if (b < nb) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int sum = dp4a_s8(static_cast<int>(cur.v[s][0]), cur.a[j].x, 0);
                        sum = dp4a_s8(static_cast<int>(cur.v[s][1]), cur.a[j].y, sum);
                        sum = dp4a_s8(static_cast<int>(cur.v[s][2]), cur.a[j].z, sum);
                        sum = dp4a_s8(static_cast<int>(cur.v[s][3]), cur.a[j].w, sum);
                        acc[s][j] = __fmaf_rn(static_cast<float>(sum), __fmul_rn(cur.dw[s], cur.da[j]), acc[s][j]);
                    }
                }
            }
        }
        cur = nxt;
    }
}

// Q4_K.  A warp iteration covers four superblocks; lane = 8 * sbl + 4 * hf + g: superblock sbl of the iteration, g the
// 64-element group (sub-blocks 2g and 2g+1), hf which 16-byte half of the group's 32-byte quant slice.  A lane owns 16
// elements of each of the two sub-blocks (four dp4a each), so the activation comes in two 16-byte loads a column and the
// scale arithmetic is done once for 32 elements.  The minimum terms of a sub-block are applied by its hf == 0 lane.
template <int NC, int S>
__device__ __forceinline__ void row_q4_k(const char* const (&wr)[S], int nsb, const char* xb, size_t cs, int K, size_t dsz,
                                         int nc, int lane, float (&acc)[S][NC]) {
    const int sbl = lane >> 3;
    const int hf = (lane >> 2) & 1;
    const int g = lane & 3;
    const unsigned sh = (g & 1) * 16;
    const bool hi = g >= 2;
#pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            unsigned dd[S], w0[S], w1[S], w2[S], qs[S][4];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* p = wr[s] + 144 * sb;
                dd[s] = ld_u32(p);
                w0[s] = ld_u32(p + 4);
                w1[s] = ld_u32(p + 8);
                w2[s] = ld_u32(p + 12);
                const char* q = p + 16 + 32 * g + 16 * hf;
#pragma unroll
                for (int i = 0; i < 4; ++i) qs[s][i] = ld_u32(q + 4 * i);
            }
            float dsc0[S], dsc1[S], mm0[S], mm1[S];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const unsigned a0 = w0[s] >> sh, a1 = w1[s] >> sh, a2 = w2[s] >> sh;
                const float d = h2f(dd[s] & 0xffffu), dmin = h2f(dd[s] >> 16);
                // the two 6-bit scales and minimums of sub-blocks 2g, 2g+1, one per byte (FORMAT-SPEC section 3)
                const unsigned scp = hi ? ((a2 & 0x0f0fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3f3fu);
                const unsigned mnp = hi ? (((a2 >> 4) & 0x0f0fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3f3fu);
                dsc0[s] = __fmul_rn(d, static_cast<float>(scp & 0xffu));
                dsc1[s] = __fmul_rn(d, static_cast<float>((scp >> 8) & 0xffu));
                mm0[s] = hf == 0 ? __fmul_rn(dmin, static_cast<float>(mnp & 0xffu)) : 0.0f;
                mm1[s] = hf == 0 ? __fmul_rn(dmin, static_cast<float>((mnp >> 8) & 0xffu)) : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + j * cs;
                    const size_t blk = 8 * (size_t) sb + 2 * g;   // the lane's two sub-blocks are blocks blk, blk + 1
                    const float2 ds = ld_f32x2(xc + K + 4 * blk);
                    const float2 ss = ld_f32x2(xc + K + dsz + 4 * blk);
                    const int4 qa = ld_i32x4(xc + 32 * blk + 16 * hf);
                    const int4 qb = ld_i32x4(xc + 32 * blk + 32 + 16 * hf);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int i0 = dp4a_s8(static_cast<int>(qs[s][0] & 0x0f0f0f0fu), qa.x, 0);
                        i0 = dp4a_s8(static_cast<int>(qs[s][1] & 0x0f0f0f0fu), qa.y, i0);
                        i0 = dp4a_s8(static_cast<int>(qs[s][2] & 0x0f0f0f0fu), qa.z, i0);
                        i0 = dp4a_s8(static_cast<int>(qs[s][3] & 0x0f0f0f0fu), qa.w, i0);
                        int i1 = dp4a_s8(static_cast<int>((qs[s][0] >> 4) & 0x0f0f0f0fu), qb.x, 0);
                        i1 = dp4a_s8(static_cast<int>((qs[s][1] >> 4) & 0x0f0f0f0fu), qb.y, i1);
                        i1 = dp4a_s8(static_cast<int>((qs[s][2] >> 4) & 0x0f0f0f0fu), qb.z, i1);
                        i1 = dp4a_s8(static_cast<int>((qs[s][3] >> 4) & 0x0f0f0f0fu), qb.w, i1);
                        float a = acc[s][j];
                        a = __fmaf_rn(static_cast<float>(i0), __fmul_rn(dsc0[s], ds.x), a);
                        a = __fmaf_rn(-mm0[s], ss.x, a);
                        a = __fmaf_rn(static_cast<float>(i1), __fmul_rn(dsc1[s], ds.y), a);
                        a = __fmaf_rn(-mm1[s], ss.y, a);
                        acc[s][j] = a;
                    }
                }
            }
        }
    }
}

/// (x - 32) in every byte of x, x bytes in 0..63.
__device__ __forceinline__ int bias32_bytes(unsigned x) {
    const unsigned mk = (~x) & 0x20202020u;
    return static_cast<int>((x & 0x1f1f1f1fu) | (mk * 7u));
}

template <int NC, int S>
__device__ __forceinline__ void row_q6_k(const char* const (&wr)[S], int nsb, const char* xb, size_t cs, int K, int nc,
                                         int lane, float (&acc)[S][NC]) {
    const int h = lane >> 4;
    const int u = lane & 15;
    const int n = u >> 3;
    const int up = u & 7;
    const int sub = up >> 2;  // which 16-run of the 32 this lane's four quants lie in
#pragma unroll 2
    for (int it = 0; 2 * it < nsb; ++it) {
        const int sb = 2 * it + h;
        if (sb < nsb) {
            int qv[S][4], sc[S][4];
            float d[S];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* p = wr[s] + 210 * sb;
                const unsigned qla = ld_u32_h(p + 64 * n + 4 * up);
                const unsigned qlb = ld_u32_h(p + 64 * n + 32 + 4 * up);
                const unsigned qh = ld_u32_h(p + 128 + 32 * n + 4 * up);
                d[s] = h2f(ld_u16(p + 208));
                qv[s][0] = bias32_bytes((qla & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4));
                qv[s][1] = bias32_bytes((qlb & 0x0f0f0f0fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[s][2] = bias32_bytes(((qla >> 4) & 0x0f0f0f0fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[s][3] = bias32_bytes(((qlb >> 4) & 0x0f0f0f0fu) | (((qh >> 6) & 0x03030303u) << 4));
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    sc[s][r] = static_cast<int>(static_cast<signed char>(__ldg(reinterpret_cast<const unsigned char*>(p + 192 + 8 * n + 2 * r + sub))));
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + j * cs;
                    const size_t blk = 8 * (size_t) sb + 4 * n;   // the lane's four runs are blocks blk .. blk + 3
                    const float4 da = ld_f32x4(xc + K + 4 * blk);
                    int aq[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) aq[r] = ld_i32(xc + 32 * (blk + r) + 4 * up);
                    const float dav[4] = {da.x, da.y, da.z, da.w};
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        float a = acc[s][j];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int isum = dp4a_s8(qv[s][r], aq[r], 0);
                            a = __fmaf_rn(static_cast<float>(sc[s][r] * isum), __fmul_rn(d[s], dav[r]), a);
                        }
                        acc[s][j] = a;
                    }
                }
            }
        }
    }
}

template <int T, int NC, int S>
__device__ __forceinline__ void row_dot(const char* const (&wr)[S], int n_in, size_t dsz, const char* xb, size_t cs, int nc,
                                        int lane, float (&acc)[S][NC]) {
    if constexpr (T == kTypeQ8_0) row_q8_0<NC, S>(wr, n_in / 32, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeQ4_K) row_q4_k<NC, S>(wr, n_in / 256, xb, cs, n_in, dsz, nc, lane, acc);
    else row_q6_k<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
}

__device__ __forceinline__ float butterfly1(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

}  // namespace strata::tp::rows
