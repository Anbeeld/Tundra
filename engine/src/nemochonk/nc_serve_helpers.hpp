#pragma once
#include "strata/core/serve_stop_bound.hpp"
#include <algorithm>
#include <cstdint>
#include <string>

namespace strata::nemochonk {
// Parse `--serve` GEN `hold=N:ID` (N > 0, ID >= 0). Invalid values leave outputs untouched and return false.
inline bool nc_parse_serve_hold(const std::string& v, int& hold_n, int& hold_id) {
    const size_t colon = v.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= v.size()) return false;
    auto parse_nonneg = [](const std::string& s, int& out) -> bool {
        if (s.empty()) return false;
        long long val = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            val = val * 10 + (c - '0');
            if (val > 2147483647LL) return false;
        }
        out = (int)val;
        return true;
    };
    int hn = -1, hid = -1;
    if (!parse_nonneg(v.substr(0, colon), hn) || !parse_nonneg(v.substr(colon + 1), hid)) return false;
    if (hn <= 0 || hid < 0) return false;
    hold_n = hn;
    hold_id = hid;
    return true;
}

// Maximum speculative drafts (for both MTP and suffix lookup) one verify step may propose without overshooting `cap`
// (`slot_cap(max_new, hold)`). `gen_cnt` tokens have already been emitted, with the last one not yet forwarded; if `k`
// drafts are accepted, the step commits `1 + k` tokens and emits `k` drafts plus 1 bonus token (`gen_cnt + k + 1` total).
// Bounding `k <= cap - gen_cnt - 1` guarantees the engine stops at `gen_cnt == cap` with `cur_pos == prompt + cap - 1`.
inline int nc_serve_max_drafts(int gen_cnt, int64_t cap, int max_drafts_cap = 5) {
    const int64_t rem = cap - (int64_t)gen_cnt;
    if (rem <= 1) return 0;
    return (int)std::min<int64_t>((int64_t)std::max(0, max_drafts_cap), rem - 1);
}

// Decode a `--serve` `image=` path value (`%20` -> space, `%25` -> `%`, single-pass inverse of encode_path).
inline std::string nc_decode_serve_path(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            if (in[i + 1] == '2' && in[i + 2] == '0') {
                out.push_back(' ');
                i += 2;
                continue;
            }
            if (in[i + 1] == '2' && in[i + 2] == '5') {
                out.push_back('%');
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

}  // namespace strata::nemochonk
