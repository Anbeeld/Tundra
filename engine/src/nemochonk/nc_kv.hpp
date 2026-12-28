// SPDX-License-Identifier: MIT
// Cache geometry shared by the native and SM86 runners. No CUDA dependency.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#ifdef STRATA_BRAND_PREFIX
#include "../../include/strata/platform/brand_env.hpp"
#endif

namespace strata::nemochonk {

enum class NcKvType : uint8_t { BF16 = 0, Q8_0 = 1, Q4_0 = 2, FP8 = 3 };

// All DSA dimensions are multiples of 32. Each integer group has a half scale.
inline constexpr size_t nc_kv_row_bytes(int dim, NcKvType type) {
    switch (type) {
        case NcKvType::Q8_0: return size_t(dim / 32) * 34;
        case NcKvType::Q4_0: return size_t(dim / 32) * 18;
        case NcKvType::FP8:  return size_t(dim);
        default:             return size_t(dim) * 2;
    }
}

inline constexpr size_t nc_dsa_bytes(size_t tokens, int dim, int idx_dim, NcKvType kv, NcKvType idx) {
    return tokens * (2 * nc_kv_row_bytes(dim, kv) + nc_kv_row_bytes(idx_dim, idx));
}

inline const char* nc_kv_type_name(NcKvType type) {
    switch (type) {
        case NcKvType::Q8_0: return "q8_0";
        case NcKvType::Q4_0: return "q4_0";
        case NcKvType::FP8:  return "fp8_e4m3";
        default:             return "bf16";
    }
}

// The #1176 measurement with MTP is 11.52 GiB before expert slots: about
// 8920 MiB fixed + 2880 MiB BF16 KV. Keep that path's original safety gate.
// For an explicit packed cache, budget the actual rows and the user's reserve.
inline bool nc_sm86_tight_context(size_t free_bytes, NcKvType kv, bool mtp, double reserve_gib) {
    if (kv == NcKvType::BF16) return free_bytes < (14ull << 30);
    const size_t cache = (8 + int(mtp)) * nc_dsa_bytes(262144, 256, 128, kv, kv);
    return double(free_bytes) < double((8920ull << 20) + cache) + reserve_gib * 1073741824.;
}

// Only read the environment for a run without an explicit flag. An empty
// flag is an error. Branded startup discards blank KV variables.
static inline std::string nc_kv_env(const std::optional<std::string>& cli = {}, bool info = false) {
    if (cli) return *cli;
    if (info) return "auto";
#ifdef STRATA_BRAND_PREFIX
    const char* v = strata::platform::brand_getenv("KV_TYPE", "KV_TYPE");
#else
    // Standalone builds do not load BrandShell.cmake.
    const char* v = std::getenv("TUNDRA_KV_TYPE");
    if (!v) v = std::getenv("STRATA_KV_TYPE");
#endif
    return v && *v ? v : "auto";
}

// Resolve auto after --ctx. Portable only quantizes K/V, never its BF16
// tensor-core index. SM86 uses the selected format for all three arrays.
inline bool nc_parse_kv(std::string v, NcKvType& kv, bool portable_long = false) {
    for (char& c : v) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    if (v == "auto") {
        kv = portable_long ? NcKvType::Q8_0 : NcKvType::BF16;
        return true;
    }
    if (v == "bf16" || v == "fp16" || v == "f16") kv = NcKvType::BF16;
    else if (v == "fp8" || v == "fp8_e4m3" || v == "e4m3") kv = NcKvType::FP8;
    else if (v == "q8" || v == "q8_0" || v == "int8" || v == "i8") kv = NcKvType::Q8_0;
    else if (v == "q4" || v == "q4_0" || v == "q4_1" || v == "int4" || v == "i4") kv = NcKvType::Q4_0;
    else {
        std::fprintf(stderr, "Unknown --kv-type/--kv '%s': expected auto, bf16/fp16/f16, "
                     "fp8/fp8_e4m3/e4m3, q8/q8_0/int8/i8 or q4/q4_0/q4_1/int4/i4\n", v.c_str());
        return false;
    }
    return true;
}
} // namespace strata::nemochonk
