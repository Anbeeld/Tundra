// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string_view>

namespace strata::core::kv_type {

constexpr bool is_option(std::string_view s) noexcept {
    return s == "--kv" || s == "--kv-type";
}

// Preserve the engine's names in INFO, manifests and conversation keys.
// q4_1 is a selector alias, not a second on-disk block layout.
constexpr const char* parse(std::string_view s) noexcept {
    const auto is = [s](std::string_view name) {
        if (s.size() != name.size()) return false;
        for (std::size_t i = 0; i < s.size(); ++i) {
            const char c = s[i];
            if ((c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c) != name[i]) return false;
        }
        return true;
    };
    if (is("auto")) return "auto";
    if (is("fp16") || is("f16")) return "fp16";
    if (is("bf16")) return "bf16";
    if (is("fp8") || is("fp8_e4m3") || is("e4m3")) return "fp8";
    if (is("q8") || is("int8") || is("q8_0") || is("i8")) return "int8";
    if (is("q4") || is("int4") || is("q4_0") || is("q4_1") || is("i4")) return "q4_0";
    if (is("k8v4")) return "k8v4";
    return nullptr;
}

constexpr const char* environment(const char* tundra, const char* strata) noexcept {
    if (tundra && *tundra) return tundra;
    return strata && *strata ? strata : "auto";
}

constexpr const char* automatic(bool serve, std::int64_t context) noexcept {
    return serve && context >= 131072 ? "int8" : "fp16";
}

// Keep the established pooled-index and ring bits. BF16 needs a separate
// bit: adding 64 twice would otherwise describe an FP16 ring.
constexpr int snapshot_flags(bool bf16, bool pooled_f16, bool ring) noexcept {
    return (bf16 ? 256 : 0) | (pooled_f16 ? 64 : 0) | (ring ? 128 : 0);
}

}  // namespace strata::core::kv_type
