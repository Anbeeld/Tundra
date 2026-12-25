#pragma once
#include "nc_q8_smallk_sm86.cuh"

namespace strata::nemochonk::sm86 {
namespace dense {
// Offset-binary codes in independently vectorizable planes. A word holds
// four byte lanes. Each nibble pair corresponds to offsets k and k+4.
template <int Bits> struct Packed {
    static_assert(Bits == 6);
    uint4 *lo; // N*K/32
    uint2 *hi; // N*K/32 in Q6 only
    __half *d; // N*K/32
    static constexpr size_t bytes(size_t n) { return n / 32 * (4 * Bits + 2); }
    static Packed from(void *payload, __half *scales, size_t n) {
        auto q = static_cast<uint4 *>(payload);
        return {q, Bits == 6 ? reinterpret_cast<uint2 *>(q + n / 32) : nullptr, scales};
    }
    template <bool CS> __device__ __forceinline__ Block get(int i) const {
        uint4 a = load<CS>(lo + i);
        uint2 h{};
        if constexpr (Bits == 6) h = hi[i];
        Block out;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned x = (reinterpret_cast<unsigned *>(&a)[j / 2] >> (4 * (j % 2))) & 0x0f0f0f0f;
            if constexpr (Bits == 6) {
                unsigned z = (j < 4 ? h.x : h.y) >> (2 * (j % 4));
                x |= (z & 0x03030303u) << 4;
            }
            // Add a byte-wise bias with no carries, then flip the sign bit.
            reinterpret_cast<unsigned *>(&out)[j] = (x + (Bits == 6 ? 0x60606060u : 0x78787878u)) ^ 0x80808080u;
        }
        return out;
    }
};
__device__ __forceinline__ float amax(float v) {
    float f = fabsf(v);
#pragma unroll
    for (int r = 16; r; r /= 2)
        f = fmaxf(f, __shfl_xor_sync(~0u, f, r));
    return f;
}
template <int Bits> __device__ __forceinline__ void encode(float v, Packed<Bits> w, int g, int l) {
    constexpr int lim = (1 << (Bits - 1)) - 1;
    float d = __fdiv_rn(amax(v), float(lim));
    if (!l) w.d[g] = __float2half_rn(d);
    unsigned t = (d > 0 ? max(-lim, min(lim, __float2int_rn(__fdiv_rn(v, d)))) : 0) + lim + 1;
    unsigned t4 = __shfl_xor_sync(~0u, t, 4);
    if (!(l & 4)) reinterpret_cast<uint8_t *>(w.lo + g)[(l >> 3) * 4 + (l & 3)] = (t & 15u) | (t4 << 4);
    if constexpr (Bits == 6) {
        unsigned u = (t >> 4) | ((t4 >> 4) << 2);
        unsigned v8 = __shfl_xor_sync(~0u, u, 8);
        if (!(l & 12)) reinterpret_cast<uint8_t *>(w.hi + g)[(l >> 4) * 4 + (l & 3)] = u | (v8 << 4);
    }
}
template <int Bits> static __global__ void encode_weights(const B *src, Packed<Bits> w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, l = i % 32, g = i / 32;
    if constexpr (Bits == 6) {
        if (i < n) encode<6>(float(src[i]), w, g, l);
    }
}
template <int Bits> static __global__ void expand_piece(Packed<Bits> w, uint4 *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 8) return;
    unsigned p = reinterpret_cast<const unsigned *>(w.lo)[i];
    unsigned a = p & 0x0f0f0f0f, b = (p >> 4) & 0x0f0f0f0f;
    if constexpr (Bits == 6) {
        unsigned h = reinterpret_cast<const unsigned *>(w.hi)[i / 2] >> (4 * (i % 2));
        a |= (h << 4) & 0x30303030u;
        b |= (h << 2) & 0x30303030u;
    }
    constexpr unsigned add = Bits == 6 ? 0x60606060u : 0x78787878u;
    uint2 codes = make_uint2((a + add) ^ 0x80808080u, (b + add) ^ 0x80808080u);
    out[i] = expand_pair(codes, __half2float(w.d[i / 4]));
}
} // namespace dense

using Q6_B32 = dense::Packed<6>;
template <int Bits>
inline void nc_dense_pack_sm86(const __nv_bfloat16 *bf, dense::Packed<Bits> w, int count, cudaStream_t stream) {
    constexpr int unit = 256;
    dense::encode_weights<Bits><<<(count + unit - 1) / unit, 256, 0, stream>>>(bf, w, count);
}
template <int Bits>
inline void nc_dense_expand_sm86(dense::Packed<Bits> w, __nv_bfloat16 *out, int count, cudaStream_t stream) {
    dense::expand_piece<Bits>
        <<<(count + 2047) / 2048, 256, 0, stream>>>(w, reinterpret_cast<uint4 *>(out), count);
}
template <int Bits>
inline void nc_dense_act_sm86(const __nv_bfloat16 *x, int8_t *act, int T, int K, cudaStream_t s) {
    if constexpr (Bits == 6)
        nc_q8_1_pack_sm86(x, act, T, K, s);
}
namespace dense {
template <int T, int Bits, class O>
inline void select_low(const B *x, int8_t *act, Packed<Bits> w, O *out, int N, int K, float relu, cudaStream_t s,
                       bool ready) {
    if (!ready && K == 384 && N == 3072) {
        using P = Pack4;
        shortk<T, 4, true, true, P><<<96, 128, 0, s>>>(x, {}, w, out, relu);
        return;
    }
    if (!ready) nc_dense_act_sm86<Bits>(x, act, T, K, s);
    auto a = view(act, T * K);
    if (K == 384) return run<T, 4, 12, false>(a, w, out, N, K, relu, s);
    if (K == 4096) return run<T, 32, 128, true>(a, w, out, N, K, relu, s);
    if (K == 3072 && (N == 3072 || T >= 3)) return run<T, 32, 96, true>(a, w, out, N, K, relu, s);
    if (K == 3072) return run<T, 32, 0, true, 64>(a, w, out, N, K, relu, s);
    run<T, 32, 0, true>(a, w, out, N, K, relu, s);
}
} // namespace dense

// For Q6_B32 the Wave 2 activation bytes are directly reusable.
template <int Bits, class O>
inline bool nc_dense_lowbit_sm86(const __nv_bfloat16 *x, dense::Packed<Bits> w, int8_t *act, O *out, int N, int K,
                                 int T, cudaStream_t s, float relu = 0, bool ready = false) {
    static_assert(std::is_same_v<O, float> || std::is_same_v<O, __nv_bfloat16>);
    if (!dense::supported(N, K, T) || !act || !out || (!ready && !x) || !w.lo || !w.d ||
        (Bits == 6 && !w.hi))
        return false;

#define NC_LOW_CALL(M)                                                                                           \
    case M:                                                                                                      \
        dense::select_low<M>(x, act, w, out, N, K, relu, s, ready);                                              \
        break
    switch (T) {
        NC_LOW_CALL(1);
        NC_LOW_CALL(2);
        NC_LOW_CALL(3);
        NC_LOW_CALL(4);
    }
#undef NC_LOW_CALL
    return true;
}
} // namespace strata::nemochonk::sm86
