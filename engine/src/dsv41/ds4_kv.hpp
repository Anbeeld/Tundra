// SPDX-License-Identifier: MIT
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#ifdef STRATA_BRAND_PREFIX
#include "../../include/strata/platform/brand_env.hpp"
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DS4_KV_HD __host__ __device__
#else
#define DS4_KV_HD
#endif

namespace strata::ds4::cache {
// Values 0..3 retain the original Finish::quant ABI and disk layouts.
constexpr int kKvBf16 = 0, kKvFp8 = 1, kKvFp4 = 2, kKvFp4p = 3,
              kKvQ8 = 4, kKvQ4 = 5, kKvF16 = 6;

// Rows consist of codes followed by scales. P2P copies use 16-byte units.
// Native FP8: UE8M0/32. Compressed FP4: E4M3/16. Index FP4: UE8M0/32.
// INT8 / INT4 use one BF16 scale per group of 32.
DS4_KV_HD constexpr size_t kv_payload_bytes(int fmt, int d) {
    if (d <= 0 || d % 32 != 0) return 0;
    const size_t n = size_t(d);
    size_t bytes = 0;
    switch (fmt) {
        case kKvBf16: case kKvF16: bytes = n * 2; break;
        case kKvFp8:  bytes = n + n / 32; break;
        case kKvFp4:  bytes = n / 2 + n / 16; break;
        case kKvFp4p: bytes = n / 2 + n / 32; break;
        case kKvQ8:   bytes = n + n / 16; break;
        case kKvQ4:   bytes = n / 2 + n / 16; break;
        default: return 0;
    }
    return bytes;
}
DS4_KV_HD constexpr size_t kv_row_bytes(int fmt, int d) {
    return (kv_payload_bytes(fmt, d) + 15) & ~size_t(15);
}

struct KvLayout {
    int window = kKvFp8, compressed = kKvFp4, index = kKvFp4p;
    constexpr bool native() const {
        return window == kKvFp8 && compressed == kKvFp4 && index == kKvFp4p;
    }
    constexpr bool valid() const {
        return native() || (window == compressed && window == index &&
            (window == kKvBf16 || window == kKvF16 || window == kKvFp8 || window == kKvQ8 || window == kKvQ4));
    }
};

inline const char* kv_name(int fmt) {
    switch (fmt) {
        case kKvBf16: return "bf16";
        case kKvF16: return "fp16";
        case kKvFp8: return "fp8_e4m3";
        case kKvFp4: return "fp4_e2m1";
        case kKvFp4p: return "fp4_e2m1_p2";
        case kKvQ8: return "q8";
        case kKvQ4: return "q4";
        default: return "invalid";
    }
}
// Preserve the native monitor token, but never report explicit Q4 as FP4.
inline const char* info_name(const KvLayout& layout) {
    return layout.native() ? "fp4" : kv_name(layout.compressed);
}
static inline std::string kv_env(const std::optional<std::string>& cli = {}, bool info = false) {
    if (cli) return *cli;
    if (info) return "auto";
#ifdef STRATA_BRAND_PREFIX
    const char* v = strata::platform::brand_getenv("KV_TYPE", "KV_TYPE");
#else
    const char* v = std::getenv("TUNDRA_KV_TYPE");
    if (!v) v = std::getenv("STRATA_KV_TYPE");
#endif
    return v && *v ? v : "auto";
}
inline bool parse_kv(std::string v, KvLayout& layout) {
    for (char& c : v) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    if (v == "auto") { layout = {}; return true; }
    int f;
    if (v == "bf16") f = kKvBf16;
    else if (v == "fp16" || v == "f16") f = kKvF16;
    else if (v == "fp8" || v == "fp8_e4m3" || v == "e4m3") f = kKvFp8;
    else if (v == "q8" || v == "q8_0" || v == "i8" || v == "int8") f = kKvQ8;
    else if (v == "q4" || v == "q4_0" || v == "q4_1" || v == "i4" || v == "int4") f = kKvQ4;
    else {
        std::fprintf(stderr, "Unknown --kv-type/--kv '%s': expected auto, bf16, fp16/f16, "
                     "fp8/fp8_e4m3/e4m3, q8/q8_0/int8/i8 or q4/q4_0/q4_1/int4/i4\n", v.c_str());
        return false;
    }
    layout = {f, f, f};
    return true;
}

DS4_KV_HD inline float kv_finite(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return (__float_as_uint(x) & 0x7fffffffu) < 0x7f800000u ? x : 0.f;
#else
    return std::isfinite(x) ? x : 0.f;
#endif
}

// Round the scale before encoding. Use the same rounded scale for immediate
// attention, a later read from the ring, and a restored prefix.
DS4_KV_HD inline uint16_t kv_scale_bits(float peak, int fmt) {
    if (!(kv_finite(peak) > 0.f)) return 0;
    const float scale = peak / (fmt == kKvQ8 ? 127.f : 7.f);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u = __float_as_uint(scale);
#else
    uint32_t u;
    std::memcpy(&u, &scale, sizeof(u));
#endif
    const uint16_t bits = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    // Largest BF16 scales for which 127 * scale or 7 * scale still fits BF16.
    const uint16_t cap = fmt == kKvQ8 ? 0x7c00 : 0x7e11;
    return bits < cap ? bits : cap;
}
DS4_KV_HD inline float kv_scale_value(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}
DS4_KV_HD inline int kv_quantize(float x, float scale, int fmt) {
    const float m = fmt == kKvQ8 ? 127.f : 7.f;
    return kv_finite(scale) > 0 ? int(nearbyintf(fminf(m, fmaxf(-m, kv_finite(x) / scale)))) : 0;
}
DS4_KV_HD inline float kv_integer_value(const uint8_t* row, int d, int e, int fmt) {
    const int codes = fmt == kKvQ8 ? d : d / 2;
    const int p = codes + 2 * (e / 32);
    const float scale = kv_scale_value(uint16_t(row[p] | (unsigned(row[p + 1]) << 8)));
    const int q = fmt == kKvQ8 ? int(row[e]) - 128 : int((row[e / 2] >> (4 * (e & 1))) & 15) - 8;
    return q * scale;
}
} // namespace strata::ds4::cache
#undef DS4_KV_HD
