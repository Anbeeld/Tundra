#pragma once
// Standalone OCP FP8 E4M3FN conversion helpers for SM86/SM80/SM89+ CUDA kernels and host tests.
// Kept free of heavy STL/runner headers to preserve strict kernel-layer boundaries.

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#include <cuda_fp8.h>
#endif
#define GLIMMER_KV_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_KV_HD inline
#endif

namespace glimmer {

inline constexpr float kFp8E4M3Max = 448.0f;

// Decode OCP FP8 E4M3FN byte to FP32. Reserved NaN encodings 0x7F/0xFF map consistently to 0.0f
// across host, Ampere software, and Ada/Hopper hardware paths.
GLIMMER_KV_HD float fp8_e4m3_to_f32(unsigned char c) {
    const unsigned mag = static_cast<unsigned>(c & 0x7fu);
    if (mag == 0x7fu) return 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return __half2float(static_cast<__half>(
        __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(c), __NV_E4M3)));
#else
    float f;
    if (mag < 8u) {
        f = static_cast<float>(mag) * (1.0f / 512.0f);
    } else {
        const unsigned bits = (mag << 20) + 0x3c000000u;
#if defined(__CUDA_ARCH__)
        f = __uint_as_float(bits);
#else
        std::memcpy(&f, &bits, sizeof(f));
#endif
    }
    return (c & 0x80u) ? -f : f;
#endif
}

// Encode FP32 to OCP FP8 E4M3FN (round-to-nearest-even, saturate finite/Inf to +/-448, NaN -> +0, -0 -> +0).
GLIMMER_KV_HD unsigned char fp8_e4m3_from_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (!(x == x) || x == 0.0f) return 0u;
    const unsigned char code = static_cast<unsigned char>(
        __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
    return (code == 0x80u) ? 0u : code;
#else
    const float a_raw = x < 0.0f ? -x : x;
    if (!(a_raw == a_raw)) return 0u;
    const float a = a_raw > kFp8E4M3Max ? kFp8E4M3Max : a_raw;
    unsigned code;
    if (a < 0.015625f) {
        const float t = a * 512.0f;
        unsigned r = static_cast<unsigned>(t);
        const float rem = t - static_cast<float>(r);
        if (rem > 0.5f || (rem == 0.5f && (r & 1u))) ++r;
        code = r;
    } else {
        unsigned bits;
#if defined(__CUDA_ARCH__)
        bits = __float_as_uint(a);
#else
        std::memcpy(&bits, &a, sizeof(bits));
#endif
        const unsigned r = bits + 0x7ffffu + ((bits >> 20) & 1u);
        code = (r >> 20) - (120u << 3);
        if (code > 0x7eu) code = 0x7eu;
    }
    if (code == 0u) return 0u;
    return static_cast<unsigned char>(code | (x < 0.0f ? 0x80u : 0u));
#endif
}

} // namespace glimmer
