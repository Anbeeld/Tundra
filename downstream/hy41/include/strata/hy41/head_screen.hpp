// SPDX-License-Identifier: MIT
#pragma once
#include "strata/tp/head_cert.hpp"
#include <cstdlib>

namespace strata::hy41_flash::own {
using tp::HeadScreenIndex;
using tp::HeadScreenMode;
using tp::HeadScreenStats;
using tp::head_screen_read_stats;
using tp::head_screen_run;
inline int parse_env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return def;
    return static_cast<int>(parsed);
}

inline HeadScreenMode head_screen_env_mode() {
    const int v = parse_env_int("STRATA_HY4_FLASH_HEAD_SCREEN", 0);
    if (v == 1) return HeadScreenMode::Q8Row;
    if (v == 2) return HeadScreenMode::Q6Blk;
    if (v == 4) return HeadScreenMode::Q4Blk;
    return HeadScreenMode::Off;
}

inline int head_screen_env_topk() {
    const int k = parse_env_int("STRATA_HY4_FLASH_HEAD_SCREEN_TOPK", 1);
    return k < 1 ? 1 : k;
}

inline int head_screen_env_cap() {
    const int c = parse_env_int("STRATA_HY4_FLASH_HEAD_SCREEN_CAP", 2048);
    return c < 64 ? 64 : c;
}

inline bool head_screen_env_stats() {
    return parse_env_int("STRATA_HY4_FLASH_HEAD_SCREEN_STATS", 0) != 0;
}

inline void configure_screen(HeadScreenIndex& index) {
    index.paired = parse_env_int("STRATA_HY41_PAIRED_SCREEN", 0) != 0;
    index.stats = head_screen_env_stats();
}

inline bool head_screen_build(HeadScreenIndex& idx, HeadScreenMode mode, int type, const void* w,
                              int input, int vocab, int rows, int cap, bool hist, void* stream, std::string& error) {
    configure_screen(idx);
    return tp::head_screen_build(idx, mode, type, w, input, vocab, rows, cap, hist, stream, error);
}
}  // namespace strata::hy41_flash::own
