#pragma once
#include "strata/kernels/fused_gr.hpp"
#include <cstdint>
#include <cstring>

namespace strata::kernels::bigblk {

// Reserve the new read for complete AoS windows. The original dispatcher
// retains its own argument errors, wider windows, scheduling and fallbacks.
inline bool accepts(const FusedGrArgs* a, int n, const float* scratch) {
    auto aligned = [](const void* p, uintptr_t mask) {
        return p && (reinterpret_cast<uintptr_t>(p) & mask) == 0;
    };
    if (!a || n < 1 || n > kFusedGrMaxT || !aligned(scratch, 15) ||
        !aligned(a->q8_down, 1) || !aligned(a->q8_up, 15) || !aligned(a->w_norm, 15) ||
        !a->q8_cnt || (a->q8_inject && !aligned(a->q8_inject, 1)) ||
        (!a->q8_inject && a->w_inject && !aligned(a->w_inject, 7))) return false;
    for (int i = 0; i < n; ++i) {
        const auto& x = a[i];
        if (x.q8_down != a->q8_down || x.q8_up != a->q8_up || x.w_norm != a->w_norm ||
            x.q8_inject != a->q8_inject || x.w_inject != a->w_inject ||
            x.w_down != a->w_down || x.w_up != a->w_up || x.s_down || x.s_up ||
            x.apply != a->apply || x.eps != a->eps || !aligned(x.R, 15) || !x.rs || !x.lo ||
            !x.mixed || !aligned(x.q8_mixed, 3) || ((x.q8_inject || x.w_inject) && !x.inject_out) ||
            (x.apply && (!aligned(x.bo_prev, 15) || !x.R_out || !x.inj_prev || x.inj_prev == x.inject_out)))
            return false;
    }
    return true;
}

inline bool switches(const char* enable, const char* tc, const char* fast, const char* up, const char* soa) {
    auto zero = [](const char* v) { return !v || !*v || std::strcmp(v, "0") == 0; };
    return enable && std::strcmp(enable, "1") == 0 && (!tc || !*tc || std::strcmp(tc, "1") == 0) &&
           zero(fast) && zero(up) && zero(soa);
}

#ifdef STRATA_BUILD_HC_BIGBLK
bool try_read(const FusedGrArgs*, int, float*, void*, unsigned long long* = nullptr, int = 0);
void note_repack();
long long reads();
#else
static inline bool try_read(const FusedGrArgs*, int, float*, void*, unsigned long long* = nullptr, int = 0) {
    return false;
}
static inline void note_repack() {}
#endif

static inline bool read(const FusedGrArgs* a, int n, float* scratch, void* stream) {
    return try_read(a, n, scratch, stream) || fused_gr_read_multi(a, n, scratch, stream);
}
}  // namespace strata::kernels::bigblk
