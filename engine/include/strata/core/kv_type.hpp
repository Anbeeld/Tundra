// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string_view>

namespace strata::core::kv_type {

constexpr bool is_option(std::string_view s) noexcept {
    return s == "--kv" || s == "--kv-type";
}

inline constexpr const char* kKvarnNames[7][7] = {
    {"kvarn2", "kvarn_k2v3", "kvarn_k2v4", "kvarn_k2v5", "kvarn_k2v6", "kvarn_k2v7", "kvarn_k2v8"},
    {"kvarn_k3v2", "kvarn3", "kvarn_k3v4", "kvarn_k3v5", "kvarn_k3v6", "kvarn_k3v7", "kvarn_k3v8"},
    {"kvarn_k4v2", "kvarn_k4v3", "kvarn4", "kvarn_k4v5", "kvarn_k4v6", "kvarn_k4v7", "kvarn_k4v8"},
    {"kvarn_k5v2", "kvarn_k5v3", "kvarn_k5v4", "kvarn5", "kvarn_k5v6", "kvarn_k5v7", "kvarn_k5v8"},
    {"kvarn_k6v2", "kvarn_k6v3", "kvarn_k6v4", "kvarn_k6v5", "kvarn6", "kvarn_k6v7", "kvarn_k6v8"},
    {"kvarn_k7v2", "kvarn_k7v3", "kvarn_k7v4", "kvarn_k7v5", "kvarn_k7v6", "kvarn7", "kvarn_k7v8"},
    {"kvarn_k8v2", "kvarn_k8v3", "kvarn_k8v4", "kvarn_k8v5", "kvarn_k8v6", "kvarn_k8v7", "kvarn8"},
};

constexpr bool is_width(char c) noexcept { return c >= '2' && c <= '8'; }

constexpr bool parse_kvarn_bits(std::string_view canonical, int& k, int& v) noexcept {
    if (canonical.size() == 6 && canonical.substr(0, 5) == "kvarn" && is_width(canonical[5])) {
        k = v = canonical[5] - '0';
        return true;
    }
    if (canonical.size() != 10 || canonical.substr(0, 7) != "kvarn_k" ||
        !is_width(canonical[7]) || canonical[8] != 'v' || !is_width(canonical[9])) return false;
    k = canonical[7] - '0';
    v = canonical[9] - '0';
    return true;
}

constexpr bool is_kvarn(std::string_view canonical) noexcept {
    int k = 0, v = 0;
    return parse_kvarn_bits(canonical, k, v);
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
    if (s.size() == 4 || s.size() == 6 || s.size() == 10) {
        char lower[10]{};
        for (std::size_t i = 0; i < s.size(); ++i)
            lower[i] = s[i] >= 'A' && s[i] <= 'Z' ? char(s[i] + 'a' - 'A') : s[i];
        int k = 0, v = 0;
        if (s.size() == 4 && lower[0] == 'k' && lower[2] == 'v' &&
            is_width(lower[1]) && is_width(lower[3]))
            return kKvarnNames[lower[1] - '2'][lower[3] - '2'];
        if (parse_kvarn_bits({lower, s.size()}, k, v)) return kKvarnNames[k - 2][v - 2];
    }
    return nullptr;
}

constexpr bool is_tail_option(std::string_view s) noexcept {
    return s == "--kv-tail" || s == "--kv-pt";
}

constexpr bool parse_tail(std::string_view s, std::int64_t& out) noexcept {
    if (s.empty()) return false;
    std::int64_t n = 0;
    for (char c : s) {
        if (c < '0' || c > '9' || n > (INT64_MAX - (c - '0')) / 10) return false;
        n = n * 10 + (c - '0');
    }
    out = n;
    return true;
}

constexpr const char* tail_environment(const char* tundra, const char* strata) noexcept {
    if (tundra && *tundra) return tundra;
    return strata && *strata ? strata : "0";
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
inline constexpr int kSnapshotFlagKvExt = 512;
constexpr int snapshot_flags(bool bf16, bool pooled_f16, bool ring, bool extended = false) noexcept {
    return (bf16 ? 256 : 0) | (pooled_f16 ? 64 : 0) | (ring ? 128 : 0) |
           (extended ? kSnapshotFlagKvExt : 0);
}

}  // namespace strata::core::kv_type
