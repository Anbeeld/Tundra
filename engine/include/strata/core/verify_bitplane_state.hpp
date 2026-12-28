// Per-graph bit-plane LM-head tracking for Verifier.
//
// When STRATA_VHEAD_BITPLANE=1 is active, a captured CUDA/HIP graph may run
// vhead_bitplane_argmax into m_out_ and skip writing head_logits_.  Whether
// head_logits_ must be materialized on demand by ensure_head_logits() is a
// property of the SPECIFIC captured graph that was just launched — not just
// the window size T.  Solo graphs are keyed by (is_tree, ar_off, sel_long, T),
// batch graphs by bkey(), and single-slot batch graphs by SingleSlotGraphEntry.
// Sharing a single head_bitplane_used_[T] array lets one variant (for example,
// a doorbell graph captured during a sampled request while experts are shrunk)
// clear the flag for another variant (a pre-captured zero-doorbell bit-plane
// graph), leaving head_logits_ stale after restoring full residency (#10774).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <vector>

namespace strata::core {

inline constexpr size_t kDefaultFullSoloGraphs = 8;
inline constexpr size_t kMaxFullSoloGraphs = 64;

inline size_t parse_full_solo_graph_limit(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return kDefaultFullSoloGraphs;
    char* end = nullptr;
    const long long n = std::strtoll(raw, &end, 10);
    if (end == raw) return kDefaultFullSoloGraphs;
    if (n <= 0) return 0;
    const size_t u = static_cast<size_t>(n);
    return u > kMaxFullSoloGraphs ? kMaxFullSoloGraphs : u;
}

inline bool sampler_needs_full_logits(bool greedy, float temperature,
                                      int penalty_last_n, float penalty_repeat,
                                      float penalty_freq, float penalty_present,
                                      bool has_logit_bias) noexcept {
    const bool sampled = !greedy && temperature > 0.0f;
    const bool pen = penalty_last_n > 0 &&
                     (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    return sampled || pen || has_logit_bias;
}

inline bool solo_demand_full_logits(bool head_sampling, bool greedy, float temperature,
                                    bool has_history, bool has_logit_bias,
                                    bool head_logits_required, bool has_token_mask) noexcept {
    const bool sampled = !greedy && temperature > 0.0f;
    return head_logits_required || has_token_mask ||
           (head_sampling && (sampled || has_history || has_logit_bias));
}

struct FullSoloGraphKey {
    int visit = 0;
    int bypass = 0;
    int ar_off = 0;
    int sel_long = 0;
    int T = 0;

    bool operator==(const FullSoloGraphKey& o) const noexcept {
        return visit == o.visit && bypass == o.bypass && ar_off == o.ar_off &&
               sel_long == o.sel_long && T == o.T;
    }
    bool operator!=(const FullSoloGraphKey& o) const noexcept { return !(*this == o); }
    bool operator<(const FullSoloGraphKey& o) const noexcept {
        if (visit != o.visit) return visit < o.visit;
        if (bypass != o.bypass) return bypass < o.bypass;
        if (ar_off != o.ar_off) return ar_off < o.ar_off;
        if (sel_long != o.sel_long) return sel_long < o.sel_long;
        return T < o.T;
    }
};

template <typename ExecHandle>
struct FullSoloGraphEntry {
    ExecHandle exec{};
    bool launched = false;
    uint64_t used = 0;
};

template <typename ExecHandle>
struct FullSoloGraphCache {
    static constexpr size_t kDefaultLimit = kDefaultFullSoloGraphs;
    size_t limit = kDefaultLimit;
    bool oom_latched = false;
    uint64_t tick = 0;
    std::map<FullSoloGraphKey, FullSoloGraphEntry<ExecHandle>> entries;

    bool enabled() const noexcept { return limit > 0 && !oom_latched; }
    bool empty() const noexcept { return entries.empty(); }
    size_t size() const noexcept { return entries.size(); }
    void latch_oom() noexcept { oom_latched = true; }
    void clear_oom() noexcept { oom_latched = false; }

    bool contains(const FullSoloGraphKey& key) const {
        const auto it = entries.find(key);
        return it != entries.end() && it->second.exec != ExecHandle{};
    }

    FullSoloGraphEntry<ExecHandle>* find_and_touch(const FullSoloGraphKey& key) {
        const auto it = entries.find(key);
        if (it == entries.end() || it->second.exec == ExecHandle{}) return nullptr;
        it->second.used = ++tick;
        return &it->second;
    }

    bool pick_lru_victim(const FullSoloGraphKey* keep, const FullSoloGraphKey* keep2,
                         FullSoloGraphKey& victim) const {
        bool found = false;
        uint64_t oldest = (std::numeric_limits<uint64_t>::max)();
        for (const auto& kv : entries) {
            if (kv.second.exec == ExecHandle{}) continue;
            if (keep != nullptr && kv.first == *keep) continue;
            if (keep2 != nullptr && kv.first == *keep2) continue;
            if (!found || kv.second.used < oldest) {
                oldest = kv.second.used;
                victim = kv.first;
                found = true;
            }
        }
        return found;
    }

    bool erase_entry(const FullSoloGraphKey& key, ExecHandle& out_exec) {
        out_exec = ExecHandle{};
        const auto it = entries.find(key);
        if (it == entries.end()) return false;
        out_exec = it->second.exec;
        entries.erase(it);
        return true;
    }

    FullSoloGraphEntry<ExecHandle>* insert_and_touch(const FullSoloGraphKey& key, ExecHandle exec) {
        FullSoloGraphEntry<ExecHandle>& e = entries[key];
        e.exec = exec;
        e.launched = false;
        e.used = ++tick;
        return &e;
    }

    std::vector<ExecHandle> take_sel(int sel_long) {
        std::vector<ExecHandle> out;
        for (auto it = entries.begin(); it != entries.end();) {
            if (it->first.sel_long == sel_long) {
                if (it->second.exec != ExecHandle{}) out.push_back(it->second.exec);
                it = entries.erase(it);
            } else {
                ++it;
            }
        }
        return out;
    }

    std::vector<ExecHandle> take_all() {
        std::vector<ExecHandle> out;
        out.reserve(entries.size());
        for (auto& kv : entries) {
            if (kv.second.exec != ExecHandle{}) out.push_back(kv.second.exec);
        }
        entries.clear();
        oom_latched = false;
        return out;
    }
};

// Mandatory-commit-before-optional-full ordering for Verifier::run() and overlap next_.
// Ensures cold OOM during commit instantiation (which may evict optional full_solo_cache_
// entries first) can never destroy an already-selected full-logits entry or leave next_
// without a prepared window graph before prelaunch().
template <typename ExecHandle, typename CaptureCommitFn, typename EnsureSoloFn>
inline bool prepare_solo_run_graphs(bool prelaunched,
                                    CaptureCommitFn&& capture_commit_fn,
                                    EnsureSoloFn&& ensure_solo_fn,
                                    FullSoloGraphEntry<ExecHandle>*& out_full) {
    out_full = nullptr;
    if (!capture_commit_fn()) return false;
    if (!prelaunched && !ensure_solo_fn(out_full)) return false;
    return true;
}

template <int MaxT>
struct SoloBitplaneBank {
    bool normal[2][MaxT + 1] = {};
    bool nr[2][MaxT + 1] = {};

    static bool in_range(int sel_long, int T) {
        return (sel_long == 0 || sel_long == 1) && T >= 1 && T <= MaxT;
    }

    void set(bool ar_off, int sel_long, int T, bool used) {
        if (!in_range(sel_long, T)) return;
        (ar_off ? nr : normal)[sel_long][T] = used;
    }

    bool get(bool ar_off, int sel_long, int T) const {
        if (!in_range(sel_long, T)) return false;
        return (ar_off ? nr : normal)[sel_long][T];
    }

    void clear_entry(bool ar_off, int sel_long, int T) {
        set(ar_off, sel_long, T, false);
    }

    void clear_sel(int sel_long) {
        if (sel_long != 0 && sel_long != 1) return;
        std::memset(normal[sel_long], 0, sizeof normal[sel_long]);
        std::memset(nr[sel_long], 0, sizeof nr[sel_long]);
    }

    void clear_all() {
        std::memset(normal, 0, sizeof normal);
        std::memset(nr, 0, sizeof nr);
    }
};

template <int LongT, int TreeCap>
struct VerifyBitplaneState {
    SoloBitplaneBank<LongT> solo;
    SoloBitplaneBank<TreeCap> tree;
    std::map<std::vector<int>, bool> batch;
    bool last_used = false;
    mutable bool materialized = false;

    void record_solo(bool is_tree, bool ar_off, int sel_long, int T, bool used) {
        if (is_tree) tree.set(ar_off, sel_long, T, used);
        else solo.set(ar_off, sel_long, T, used);
    }

    void select_solo(bool is_tree, bool ar_off, int sel_long, int T) {
        last_used = is_tree ? tree.get(ar_off, sel_long, T) : solo.get(ar_off, sel_long, T);
        materialized = false;
    }

    void select_full_solo() {
        last_used = false;
        materialized = false;
    }

    void record_batch(const std::vector<int>& key, bool used) {
        batch[key] = used;
    }

    void select_batch(const std::vector<int>& key) {
        const auto it = batch.find(key);
        last_used = (it != batch.end() && it->second);
        materialized = false;
    }

    void select_single_slot(int8_t bitplane) {
        last_used = (bitplane > 0);
        materialized = false;
    }

    void erase_batch(const std::vector<int>& key) {
        batch.erase(key);
    }

    void clear_solo_all() {
        solo.clear_all();
        tree.clear_all();
        last_used = false;
        materialized = false;
    }

    void clear_solo_linear() {
        solo.clear_all();
        materialized = false;
    }

    void clear_solo_sel(int sel_long) {
        solo.clear_sel(sel_long);
    }

    void clear_solo_entry(bool ar_off, int sel_long, int T) {
        solo.clear_entry(ar_off, sel_long, T);
    }

    void reset_materialized() const {
        materialized = false;
    }

    bool needs_materialize() const {
        return last_used && !materialized;
    }

    void mark_materialized() const {
        materialized = true;
    }
};

}  // namespace strata::core
