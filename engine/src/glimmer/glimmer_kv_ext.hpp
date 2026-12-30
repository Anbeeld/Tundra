// SPDX-License-Identifier: MIT
#pragma once
#include "strata/core/kv_type.hpp"
#include "strata/core/kv_kvarn_pairs.hpp"
#include <algorithm>
#include <climits>

namespace strata::glimmer {
struct GlimmerKvExtConfig {
    int k = 0, v = 0, tail = 0;
    enum Format { None, Q4, Q8, Fp8 } standard = None;
    bool is_kvarn_codec() const { return k != 0; }
    bool has_precision_tail() const { return tail > 0; }
    bool active() const { return is_kvarn_codec() || has_precision_tail(); }
    bool supported(int slots, int devices) const {
        return slots >= 1 && slots <= 64 && devices >= 1 && devices <= 2 &&
            (slots == 1 || devices == 1) && tail >= 0 &&
            (is_kvarn_codec() ? standard == None && core::kv_ext_kvarn_pair_compiled(k,v)
                              : has_precision_tail() && (standard == Q4 || standard == Q8 || standard == Fp8));
    }
    bool set_tail(std::string_view value) {
        int64_t n;
        if (!core::kv_type::parse_tail(value,n) || n > INT_MAX) return false;
        tail = int(n);
        return true;
    }
    bool set_pair(std::string_view value) {
        k = v = 0;
        const auto name = core::kv_type::parse(value);
        int w = 0;
        if (!name || !core::kv_type::parse_kvarn_width(name, w)) return false;
        k = v = w;
        return true;
    }
    bool set_sides(int kb, int vb) {
        if (kb < 2 || kb > 8 || vb < 2 || vb > 8) return false;
        k = kb;
        v = vb;
        return true;
    }
};

struct GlimmerLayerKvExt {
    GlimmerKvExtConfig cfg;
    bool local = false, native_exact = false;
    int high_water = 0, standard_cap = 0, ring = 0, groups = 0, committed_tokens = 0, committed_groups = 0;
    void *exact[2]{};
    uint8_t *tiles[2]{}, *preview[2]{};
    float* partial = nullptr;
    const int* accepted = nullptr;
    const int* error = nullptr;

    void init(GlimmerKvExtConfig config, bool swa, int context, int chunk) {
        cfg = config;
        local = swa;
        native_exact = local && cfg.tail >= 2048;
        const int keep = native_exact ? 2048 : std::min(context,cfg.tail);
        ring = int(std::min<int64_t>(context, int64_t(keep) + 128 + chunk * 2LL));
        standard_cap = local ? std::min(context,2048+2*chunk) : context;
        groups = !native_exact && cfg.k ? (local ? std::min(context/128,18) : context/128) : 0;
    }
    int boundary(int end) const {
        return native_exact || !cfg.k ? 0 : std::max(0,end-cfg.tail)/128;
    }
    bool can_resume(int end) const {
        if (!end) return true;
        const int start = native_exact ? 2048 : cfg.tail;
        const int first = cfg.k && !native_exact ? boundary(end)*128 : std::max(0,end-start);
        if (end > committed_tokens || first < high_water-ring) return false;
        if (!local || native_exact) return true;
        const int oldest = std::max(0,end-2047);
        return cfg.k ? oldest/128 >= boundary(high_water)-groups
                     : oldest >= high_water-standard_cap;
    }
    void record_commit(int end) {
        high_water = std::max(high_water,end);
        committed_tokens = end;
        committed_groups = boundary(end);
    }
    void rollback(int end) {
        if (!end) high_water = 0;
        record_commit(end);
    }
};
} // namespace strata::glimmer

#ifdef __CUDACC__
#include <cuda_runtime.h>
namespace strata::glimmer {
cudaError_t init_ext_encoder();
// With a device position, prepare transient groups for later queries in the block.
// With a host end, seal only groups covered by the logical commit.
cudaError_t encode_ext(GlimmerLayerKvExt layer, const int* pos, int rows, cudaStream_t stream);
}
#endif
