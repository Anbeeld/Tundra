// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::hy41_flash::kv_codec {

// The same operations can run in the host tests without a CUDA device.
// Quantize against the scale as stored, not its unrounded FP32 value.
template<int Bits>
__host__ __device__ inline __half scale(float amax) {
    static_assert(Bits == 4 || Bits == 8);
    // Largest half <= 65504/qmax. Rounding the bound to nearest instead
    // would allow a finite input at FP16_MAX to unpack as infinity.
    constexpr float limit = Bits == 4 ? 9352.f : 515.5f;
    const float d = amax / float((1 << (Bits - 1)) - 1);
    return __float2half_rn(fminf(limit, fmaxf(0.f, d)));
}

template<int Bits>
__host__ __device__ inline unsigned code(float value, float inverse) {
    static_assert(Bits == 4 || Bits == 8);
    constexpr int bias = 1 << (Bits - 1);
    constexpr float limit = float(bias - 1);
    // There is no integer NaN. Encode it as zero, saturate infinities
    // and clamp before conversion (out-of-range float -> int is UB on host).
    const float x = value * inverse;
    const float y = x == x ? fminf(limit, fmaxf(-limit, x)) : 0.f;
#ifdef __CUDA_ARCH__
    const int q = __float2int_rn(y);
#else
    const int q = int(std::nearbyint(y));
#endif
    return unsigned(q + bias);
}

// Adjacent low-to-high offset-binary codes. Inject into the mantissa at
// exponent 10, where every integer byte is exactly representable in FP16.
template<int Bits>
__host__ __device__ inline __half2 unpack(unsigned packed, __half d) {
    constexpr unsigned mask = (1u << Bits) - 1;
    const auto x = __ushort_as_half(static_cast<unsigned short>(0x6400u | (packed & mask)));
    const auto y = __ushort_as_half(static_cast<unsigned short>(0x6400u | ((packed >> Bits) & mask)));
    const auto offset = __float2half2_rn(float(1024 + (1 << (Bits - 1))));
    return __hmul2(__hsub2(__halves2half2(x, y), offset), __half2half2(d));
}

// E4M3 with finite saturation and round-to-nearest-even. CUDA's software
// float constructor widens to double on Ampere. Round directly from the
// 23-bit float fraction instead, including ties at exponent boundaries.
__host__ __device__ inline uint8_t pack_fp8(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __nv_fp8_e4m3(x).__x;
#else
#ifdef __CUDA_ARCH__
    const unsigned raw = __float_as_uint(x);
#else
    uint32_t raw;
    std::memcpy(&raw, &x, sizeof(raw));
#endif
    const unsigned sign = (raw >> 24) & 0x80u;
    const unsigned mag = raw & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0x7f; // canonical NaN
    unsigned code;
    if (mag < (121u << 23)) { // below 2^-6: subnormal spacing is 2^-9
#ifdef __CUDA_ARCH__
        code = __float2uint_rn(fabsf(x) * 512.f);
#else
        code = unsigned(std::nearbyint(std::fabs(x) * 512.f));
#endif
    } else {
        const unsigned rounded = mag + 0x7ffffu + ((mag >> 20) & 1u);
        code = (rounded >> 20) - ((127u - 7u) << 3);
        if (code > 0x7eu) code = 0x7eu;
    }
    return static_cast<uint8_t>(sign | code);
#endif
}

struct E4M3 {
    uint8_t bits;
    __host__ __device__ explicit E4M3(float x) : bits(pack_fp8(x)) {}
};
static_assert(sizeof(E4M3) == 1);

__host__ __device__ inline __half2 unpack_fp8(unsigned packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // Ampere lacks native E4M3 converts. Align exponent/mantissa to half
    // and correct the bias by 2^8, including subnormals and signed zero.
    const unsigned wide = __byte_perm(packed, 0, 0x1404);
    const unsigned mag = (wide >> 1) & 0x3f803f80u;
    // The byte sign bit after adding one marks exactly +/-0x7f (NaN).
    unsigned nan;
    asm("prmt.b32 %0, %1, 0, 0x9988;" : "=r"(nan) : "r"((packed & 0x7f7fu) + 0x0101u));
    const unsigned bits = (wide & 0x80008000u) | mag | nan;
    const auto x = __ushort_as_half(static_cast<unsigned short>(bits));
    const auto y = __ushort_as_half(static_cast<unsigned short>(bits >> 16));
    return __hmul2(__halves2half2(x, y), __float2half2_rn(256.f));
#else
    return __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<unsigned short>(packed), __NV_E4M3));
#endif
}
} // namespace strata::hy41_flash::kv_codec
