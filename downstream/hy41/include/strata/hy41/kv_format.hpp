// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strata::hy41_flash {

// Keep the three original IDs (including bool -> F32/F16). kKvQ8 is the
// preset's legacy 544+128 layout, used by the fused TP attention packets.
// Explicit integer formats quantize BOTH planes and have distinct IDs.
enum KvFormat : int {
    kKvAuto = -1, kKvF32 = 0, kKvF16 = 1, kKvQ8 = 2,
    kKvBF16 = 4, kKvFP8 = 5, kKvI8 = 6, kKvI4 = 7
};

inline constexpr const char* kv_format_name(int fmt) {
    switch (fmt) {
        case kKvAuto: return "auto";
        case kKvF32: return "fp32";
        case kKvF16: return "fp16";
        case kKvQ8: return "q8_0+fp16-rope";
        case kKvBF16: return "bf16";
        case kKvFP8: return "fp8";
        case kKvI8: return "q8";
        case kKvI4: return "q4";
        default: return "invalid";
    }
}

inline KvFormat parse_kv_type(std::string_view text, const char* source = "--kv-type/--kv") {
    std::string s(text);
    for (char& ch : s) if (ch >= 'A' && ch <= 'Z') ch = char(ch + ('a' - 'A'));
    if (s == "auto") return kKvAuto;
    if (s == "fp16" || s == "f16") return kKvF16;
    if (s == "bf16") return kKvBF16;
    if (s == "fp8" || s == "fp8_e4m3" || s == "e4m3") return kKvFP8;
    if (s == "q8" || s == "int8" || s == "q8_0" || s == "i8") return kKvI8;
    if (s == "q4" || s == "int4" || s == "q4_0" || s == "q4_1" || s == "i4") return kKvI4;
    throw std::invalid_argument(std::string("Hy4.1 ") + source + ": invalid KV format '" + s +
        "'; expected auto, fp16 (f16), bf16, fp8 (fp8_e4m3/e4m3), q8 (int8/q8_0/i8), q4 (int4/q4_0/q4_1/i4)");
}

inline std::optional<KvFormat> kv_type_env() {
    for (const char* key : {"TUNDRA_KV_TYPE", "STRATA_KV_TYPE"})
        if (const char* v = std::getenv(key); v && *v) return parse_kv_type(v, key);
    return std::nullopt;
}

// Keep the original, case-sensitive preset vocabulary separate from the
// public switch. In particular, never reinterpret an old Q8 row as I8.
inline KvFormat kv_storage_default(bool tp, int max_tokens = 0) {
    if (const auto fmt = kv_type_env(); fmt && *fmt != kKvAuto) return *fmt;
    if (const char* v = std::getenv("STRATA_HY4_FLASH_KV")) {
        const std::string_view f(v);
        if (f == "q8_0" || f == "q8" || f == "Q8_0") return kKvQ8;
        if (f == "f16" || f == "fp16" || f == "F16") return kKvF16;
        if (f == "f32" || f == "fp32" || f == "F32") return kKvF32;
        std::fprintf(stderr, "hy4_flash: STRATA_HY4_FLASH_KV=%s is not q8_0, f16 or f32; using f16\n", v);
        return kKvF16;
    }
    const char* debug = std::getenv("STRATA_HY4_FLASH_KV_F32");
    if (debug && std::atoi(debug)) return kKvF32;
    return tp || (!debug && max_tokens > 32768) ? kKvQ8 : kKvF16;
}

inline constexpr bool kv_native_layout(int f) { return f >= kKvBF16 && f <= kKvI4; }

// Four 128-value latent groups and four 16-value rotary groups. Keep all
// eight half scales together after the latent codes: both planes then have
// 16-byte strides for the hot/cold gather, tree moves and prefix snapshots.
inline constexpr std::size_t kv_cache_lat_row_bytes(int width, int fmt) {
    const auto n = std::size_t(width);
    switch (fmt) {
        case kKvF32: return n * 4;
        case kKvF16: case kKvBF16: return n * 2;
        case kKvQ8: return n + n / 32 * 2;
        case kKvFP8: return n;
        case kKvI8: return n + 16;
        case kKvI4: return n / 2 + 16;
        default: return 0;
    }
}
inline constexpr std::size_t kv_cache_pe_row_bytes(int width, int fmt) {
    const auto n = std::size_t(width);
    switch (fmt) {
        case kKvF32: return n * 4;
        case kKvF16: case kKvBF16: case kKvQ8: return n * 2;
        case kKvFP8: case kKvI8: return n;
        case kKvI4: return n / 2;
        default: return 0;
    }
}
} // namespace strata::hy41_flash
