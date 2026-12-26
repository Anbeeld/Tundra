// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <vector>

namespace strata::ink::lookup {
template<class Spec, class Options>
inline bool configure(Spec& spec, const Options& opts, bool fast) {
    if (fast) {
        if (opts.spec_beam <= 0 && !std::getenv("STRATA_INK_SPEC_BEAM")) spec.beam = 1;
        if (opts.spec_cost <= 0 && !std::getenv("STRATA_INK_SPEC_COST")) spec.cost = 18.f;
        if (opts.spec_plain < 0 && !std::getenv("STRATA_INK_SPEC_PLAIN")) spec.plain = 1.f;
    }
    const char* env = std::getenv("SHUNTMOD_INK_LOOKUP");
    return env ? env[0] == '1' && !env[1] : fast;
}

// Copy only from the committed prefix. The bounded reverse scan gives
// ties to the most recent match and needs no separate index to roll back.
// Proposal length is limited by the eight rows of the ordinary tree.
template<class Tree>
bool propose(std::vector<int32_t>& history, int pos, int32_t token,
             int room, Tree& tree, bool log) {
    if (pos < 0) return false;
    history.resize(size_t(pos) + 1, -1);
    history[pos] = token;
    if (room < 1 || pos < 3 || token < 0) return false;
    const int stop = std::max(2, pos - 8192);
    int end = -1, best = 2;
    for (int p = pos - 1; p >= stop; --p) {
        if (history[p] != token || history[p-1] != history[pos-1] ||
            history[p-2] != history[pos-2]) continue;
        int n = 1;
        while (n <= p && n < 32 && history[p-n] >= 0 &&
               history[p-n] == history[pos-n]) ++n;
        if (n > best) {
            end = p; best = n;
            if (n == 32) break;
        }
    }
    if (end < 0) return false;
    const int k = std::min({room, pos-end, best == 3 ? 3 : 7});
    for (int j=1; j<=k; ++j) if (history[end+j] < 0) return false;
    tree.M = k + 1;
    for (int j=0; j<=k; ++j) {
        tree.tok[j] = j ? history[end+j] : token;
        tree.parent[j] = static_cast<int8_t>(j-1);
        tree.depth[j] = static_cast<uint8_t>(j);
    }
    tree.build();
    if (log) std::fprintf(stderr, "[INK-LOOKUP] pos=%d match=%d offered=%d\n", pos, best, k);
    return true;
}
} // namespace strata::ink::lookup
