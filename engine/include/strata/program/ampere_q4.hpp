#pragma once
#include "strata/program/runtime_config.hpp"
#include "strata/program/batch_window_planner.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::program {
// Only homogeneous one-device profiles. A user-provided upstream setting always wins.
inline void ampere_q4_profile(int devices, int major, int minor, int sms) {
    if (devices != 1 || major != 8 || minor != 6 || sms < 68) return;
    auto set = [](const char* key, const char* v) {
        if (RuntimeConfig::value(key)) return;
#ifdef _WIN32
        _putenv_s(key, v);
#else
        setenv(key, v, 0);
#endif
        RuntimeConfig::set_default(key, v);
    };
    // Mask 20 selects gr_down_q8_q4_kernel + gr_mid_q8_tc_q4_kernel + gr_up_q8_tc_q4_8_kernel.
    // Upstream already has this sequence. Keep other masks inactive and opt in only on 82 SM.
    const char* mask = RuntimeConfig::value("STRATA_W2_3090");
    if (sms == 82 && mask && !std::strcmp(mask, "20")) {
        set("STRATA_HC_Q8_Q4", "1");
        std::fprintf(stderr, "strata: W2 mask 20 requested, effective STRATA_HC_Q8_Q4=%s\n",
                     RuntimeConfig::value("STRATA_HC_Q8_Q4"));
    }
    const char* cap = RuntimeConfig::value("STRATA_BATCH_WIN_MAX");
    if (batch_window_planner::parse_window_cap(cap, 64)) {
        set("STRATA_BATCH_WINDOW_CAP", cap);
        // RuntimeConfig::resolve accepts only the strict (0 ULP) planner mode.
        set("STRATA_BATCH_WINDOW_PLANNER", "1");
        set("STRATA_BATCH_WIDE_DF2", "1");
        set("STRATA_DF2_BATCH_AUTO", "1");
    }
}
}
