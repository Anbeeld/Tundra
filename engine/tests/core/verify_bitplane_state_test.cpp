// tests/core/verify_bitplane_state_test.cpp - CPU unit tests for per-graph
// bit-plane LM-head tracking (issue #10774) and dual-variant full-logits cache (item 1187 v2).
#include "strata/core/verify_bitplane_state.hpp"
#include "strata/program/batch_direct_slot.hpp"

#include <cstdio>
#include <set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

using State = strata::core::VerifyBitplaneState<16, 16>;

void test_elastic_shrink_restore_isolation() {
    State st;
    for (int T = 1; T <= 8; ++T) {
        st.record_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, T, true);
    }
    st.record_solo(/*is_tree=*/false, /*ar_off=*/true, /*sel_long=*/0, 8, false);
    st.select_solo(/*is_tree=*/false, /*ar_off=*/true, /*sel_long=*/0, 8);
    CHECK(!st.needs_materialize());

    st.select_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, 8);
    CHECK(st.needs_materialize());
    st.mark_materialized();
    CHECK(!st.needs_materialize());

    st.select_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, 8);
    CHECK(st.needs_materialize());
}

void test_sel_long_and_tree_isolation() {
    State st;
    st.record_solo(false, false, 0, 4, true);
    st.record_solo(false, false, 1, 4, false);
    st.record_solo(true, false, 0, 4, false);
    st.record_solo(true, true, 0, 4, true);

    st.select_solo(false, false, 0, 4);
    CHECK(st.needs_materialize());
    st.select_solo(false, false, 1, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(true, false, 0, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(true, true, 0, 4);
    CHECK(st.needs_materialize());
}

void test_batch_and_single_slot_isolation() {
    State st;
    st.record_solo(false, false, 4, 4, false);
    st.record_solo(false, false, 0, 4, true);

    const std::vector<int> k_full = {0, 0, 1, 2, 3};
    const std::vector<int> k_bp   = {1, 0, 1, 2, 3};
    st.record_batch(k_full, false);
    st.record_batch(k_bp, true);

    st.select_batch(k_full);
    CHECK(!st.needs_materialize());
    st.select_batch(k_bp);
    CHECK(st.needs_materialize());

    st.select_single_slot(0);
    CHECK(!st.needs_materialize());
    st.select_single_slot(-1);
    CHECK(!st.needs_materialize());
    st.select_single_slot(1);
    CHECK(st.needs_materialize());

    st.select_solo(false, false, 0, 4);
    CHECK(st.needs_materialize());

    st.erase_batch(k_bp);
    st.select_batch(k_bp);
    CHECK(!st.needs_materialize());
}

void test_invalidation_and_eviction() {
    State st;
    st.record_solo(false, false, 0, 4, true);
    st.record_solo(false, false, 1, 4, true);
    st.record_solo(false, true, 0, 4, true);
    st.record_solo(true, false, 0, 4, true);

    st.clear_solo_sel(1);
    st.select_solo(false, false, 1, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(false, false, 0, 4);
    CHECK(st.needs_materialize());
    st.select_solo(true, false, 0, 4);
    CHECK(st.needs_materialize());

    st.clear_solo_entry(false, 0, 4);
    st.select_solo(false, false, 0, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(false, true, 0, 4);
    CHECK(st.needs_materialize());

    st.clear_solo_linear();
    st.select_solo(false, true, 0, 4);
    CHECK(!st.needs_materialize());
    st.select_solo(true, false, 0, 4);
    CHECK(st.needs_materialize());

    st.clear_solo_all();
    st.select_solo(true, false, 0, 4);
    CHECK(!st.needs_materialize());
}

void test_loop_bank_swap() {
    strata::core::SoloBitplaneBank<16> active;
    strata::core::SoloBitplaneBank<16> saved;
    active.set(false, 0, 6, true);
    saved.set(false, 0, 6, false);

    auto tmp = active;
    active = saved;
    saved = tmp;

    CHECK(!active.get(false, 0, 6));
    CHECK(saved.get(false, 0, 6));
}

void test_dual_variant_solo_state_preservation() {
    // Regression check for P1-1: launching a full-logits solo graph must NEVER
    // overwrite the base bit-plane flag, so alternating greedy <-> sampled stays
    // exact with zero recapture.
    State st;
    st.record_solo(/*is_tree=*/false, /*ar_off=*/false, /*sel_long=*/0, 4, true);

    for (int iter = 0; iter < 5; ++iter) {
        st.select_solo(false, false, 0, 4);
        CHECK(st.needs_materialize());

        st.select_full_solo();
        CHECK(!st.needs_materialize());

        st.select_solo(false, false, 0, 4);
        CHECK(st.needs_materialize());
        st.mark_materialized();
        CHECK(!st.needs_materialize());
    }
}

void test_solo_demand_full_logits_matrix() {
    using strata::core::solo_demand_full_logits;
    // Plain greedy decode (including top_k/top_p ignored when greedy=true): stay bit-plane.
    CHECK(!solo_demand_full_logits(true,  true,  0.0f, false, false, false, false));
    CHECK(!solo_demand_full_logits(true,  true,  0.7f, false, false, false, false));
    CHECK(!solo_demand_full_logits(true,  false, 0.0f, false, false, false, false));
    // Sampled / penalty / logit_bias: require full logits in-graph.
    CHECK(solo_demand_full_logits(true,  false, 0.7f, false, false, false, false));
    CHECK(solo_demand_full_logits(true,  true,  0.0f, true,  false, false, false));
    CHECK(solo_demand_full_logits(true,  true,  0.0f, false, true,  false, false));
    // P1-2: greedy with logprobs (`logits_required`) or native MK-mask (`tmask_on`).
    CHECK(solo_demand_full_logits(true,  true,  0.0f, false, false, true,  false));
    CHECK(solo_demand_full_logits(true,  true,  0.0f, false, false, false, true));
    // Prompt read (`head_sampling=false`): stay bit-plane unless logprobs or mask explicitly required.
    CHECK(!solo_demand_full_logits(false, false, 0.7f, true,  true,  false, false));
    CHECK(solo_demand_full_logits(false, true,  0.0f, false, false, true,  false));
    CHECK(solo_demand_full_logits(false, true,  0.0f, false, false, false, true));
}

void test_bgen_sampler_demand_and_keys() {
    using strata::core::sampler_needs_full_logits;
    namespace bds = strata::program::batch_direct_slot;

    // Plain greedy BGEN slot stays bit-plane (zero greedy BGEN regression).
    CHECK(!sampler_needs_full_logits(true,  0.0f, 0,  1.0f, 0.0f, 0.0f, false));
    CHECK(!sampler_needs_full_logits(true,  0.8f, 64, 1.0f, 0.0f, 0.0f, false));
    CHECK(!sampler_needs_full_logits(false, 0.0f, 0,  1.2f, 0.5f, 0.5f, false));
    // Sampled, repetition/frequency/presence penalty, or logit_bias triggers full-logits variant.
    CHECK(sampler_needs_full_logits(false, 0.7f, 0,  1.0f, 0.0f, 0.0f, false));
    CHECK(sampler_needs_full_logits(true,  0.0f, 64, 1.1f, 0.0f, 0.0f, false));
    CHECK(sampler_needs_full_logits(true,  0.0f, 64, 1.0f, 0.2f, 0.0f, false));
    CHECK(sampler_needs_full_logits(true,  0.0f, 64, 1.0f, 0.0f, 0.3f, false));
    CHECK(sampler_needs_full_logits(true,  0.0f, 0,  1.0f, 0.0f, 0.0f, true));

    // SingleSlotGraphKey isolates full_logits while sharing commit key (full_logits=false).
    const auto k_bp = bds::make_single_slot_graph_key(4, 0, false, 0, false);
    const auto k_fl = bds::make_single_slot_graph_key(4, 0, false, 0, true);
    CHECK(k_bp != k_fl);
    CHECK(k_bp < k_fl);
    CHECK(!(k_fl < k_bp));
    CHECK(k_bp == bds::make_single_slot_graph_key(4, 0, false));
}

void test_full_solo_graph_cache_lru_and_oom_fallback() {
    using strata::core::FullSoloGraphCache;
    using strata::core::FullSoloGraphKey;
    using strata::core::parse_full_solo_graph_limit;

    // Env parser bounds and defaults.
    CHECK(parse_full_solo_graph_limit(nullptr) == strata::core::kDefaultFullSoloGraphs);
    CHECK(parse_full_solo_graph_limit("") == strata::core::kDefaultFullSoloGraphs);
    CHECK(parse_full_solo_graph_limit("abc") == strata::core::kDefaultFullSoloGraphs);
    CHECK(parse_full_solo_graph_limit("0") == 0u);
    CHECK(parse_full_solo_graph_limit("-5") == 0u);
    CHECK(parse_full_solo_graph_limit("6") == 6u);
    CHECK(parse_full_solo_graph_limit("999") == strata::core::kMaxFullSoloGraphs);

    // limit=0 disables side-cache cleanly (simulates tight-VRAM graceful fallback).
    FullSoloGraphCache<int> disabled;
    disabled.limit = parse_full_solo_graph_limit("0");
    CHECK(!disabled.enabled());
    CHECK(disabled.empty());

    // Bounded LRU eviction with dual protected keys (target + prelaunched) and zero handle leaks.
    FullSoloGraphCache<int> cache;
    cache.limit = 2;
    CHECK(cache.enabled());

    std::set<int> live_handles;
    auto alloc_handle = [&](int id) {
        live_handles.insert(id);
        return id;
    };
    auto free_handle = [&](int id) {
        CHECK(live_handles.erase(id) == 1u);
    };

    const FullSoloGraphKey k1{0, 0, 0, 0, 1};
    const FullSoloGraphKey k4{0, 0, 0, 0, 4};
    const FullSoloGraphKey k8{0, 0, 0, 1, 8};
    const FullSoloGraphKey k2{0, 0, 1, 0, 2};

    cache.insert_and_touch(k1, alloc_handle(101));
    cache.insert_and_touch(k4, alloc_handle(104));
    CHECK(cache.size() == 2u);

    // Touch k1 so k4 becomes LRU.
    auto* e1 = cache.find_and_touch(k1);
    CHECK(e1 != nullptr && e1->exec == 101 && !e1->launched);
    e1->launched = true;

    // Victim must be k4 when keeping k8.
    FullSoloGraphKey victim{};
    CHECK(cache.pick_lru_victim(&k8, nullptr, victim));
    CHECK(victim == k4);

    // When k4 is protected as prelaunched (`keep2`), victim falls back to k1.
    CHECK(cache.pick_lru_victim(&k8, &k4, victim));
    CHECK(victim == k1);

    // When both cached entries are protected, no victim is returned (graceful OOM fallback).
    CHECK(!cache.pick_lru_victim(&k1, &k4, victim));

    // Evict LRU (k4) and insert k8 (sel_long=1).
    int handle = 0;
    CHECK(cache.pick_lru_victim(&k8, nullptr, victim));
    CHECK(victim == k4);
    CHECK(cache.erase_entry(victim, handle));
    free_handle(handle);
    cache.insert_and_touch(k8, alloc_handle(108));
    CHECK(cache.size() == 2u);

    // take_sel(1) removes only sel_long==1 entries (split_topk_at_ fallback).
    const auto dropped_sel1 = cache.take_sel(1);
    CHECK(dropped_sel1.size() == 1u && dropped_sel1[0] == 108);
    for (int h : dropped_sel1) free_handle(h);
    CHECK(cache.size() == 1u);
    CHECK(cache.find_and_touch(k1) != nullptr);
    CHECK(cache.find_and_touch(k8) == nullptr);

    // Insert k2 (ar_off=1), latch OOM circuit-breaker, then take_all() drains and resets OOM latch.
    cache.insert_and_touch(k2, alloc_handle(102));
    CHECK(cache.size() == 2u);
    cache.latch_oom();
    CHECK(!cache.enabled());
    for (int h : cache.take_all()) free_handle(h);
    CHECK(cache.empty());
    CHECK(cache.enabled());
    CHECK(live_handles.empty());
}

void test_cold_commit_oom_lifetime_and_overlap() {
    using strata::core::FullSoloGraphCache;
    using strata::core::FullSoloGraphEntry;
    using strata::core::FullSoloGraphKey;
    using strata::core::VerifyBitplaneState;
    using strata::core::prepare_solo_run_graphs;

    struct FakeVerifier {
        FullSoloGraphCache<int> full_cache;
        VerifyBitplaneState<16, 16> bp;
        std::set<int> live;
        int next_handle = 1;
        int commit_exec = 0;
        int base_exec = 0;
        bool prelaunched_full = false;
        FullSoloGraphKey prelaunched_key{};
        int commit_oom_left = 0;
        int full_oom_left = 0;
        int commit_attempts = 0;
        int full_destroyed = 0;

        int alloc() {
            const int h = next_handle++;
            live.insert(h);
            return h;
        }
        void destroy(int h) {
            if (h == 0) return;
            CHECK(live.erase(h) == 1u);
        }
        bool evict_one_full(const FullSoloGraphKey* keep) {
            const FullSoloGraphKey* keep2 = prelaunched_full ? &prelaunched_key : nullptr;
            FullSoloGraphKey victim{};
            if (!full_cache.pick_lru_victim(keep, keep2, victim)) return false;
            int h = 0;
            CHECK(full_cache.erase_entry(victim, h));
            destroy(h);
            ++full_destroyed;
            return true;
        }
        bool capture_commit(const FullSoloGraphKey* keep_full = nullptr) {
            if (commit_exec != 0) return true;
            ++commit_attempts;
            if (commit_oom_left > 0) {
                --commit_oom_left;
                while (evict_one_full(keep_full)) {
                    ++commit_attempts;
                    if (commit_oom_left == 0) {
                        commit_exec = alloc();
                        return true;
                    }
                    --commit_oom_left;
                }
                return false;
            }
            commit_exec = alloc();
            return true;
        }
        bool ensure_solo(const FullSoloGraphKey& fkey, FullSoloGraphEntry<int>*& out_full) {
            out_full = nullptr;
            if (full_cache.enabled()) {
                out_full = full_cache.find_and_touch(fkey);
                if (out_full != nullptr) return true;
                if (full_oom_left > 0) {
                    --full_oom_left;
                    full_cache.latch_oom();
                } else {
                    out_full = full_cache.insert_and_touch(fkey, alloc());
                    return true;
                }
            }
            if (base_exec == 0) {
                base_exec = alloc();
                bp.record_solo(false, fkey.ar_off != 0, fkey.sel_long, fkey.T, true);
            }
            return true;
        }
        int prelaunch_select(const FullSoloGraphKey& fkey) {
            auto* fe = full_cache.enabled() ? full_cache.find_and_touch(fkey) : nullptr;
            if (fe != nullptr) {
                bp.select_full_solo();
                fe->launched = true;
                prelaunched_full = true;
                prelaunched_key = fkey;
                return fe->exec;
            }
            bp.select_solo(false, fkey.ar_off != 0, fkey.sel_long, fkey.T);
            prelaunched_full = false;
            return base_exec;
        }
        void teardown() {
            for (int h : full_cache.take_all()) destroy(h);
            destroy(commit_exec); commit_exec = 0;
            destroy(base_exec);   base_exec = 0;
            CHECK(live.empty());
        }
    };

    const FullSoloGraphKey k4{0, 0, 0, 0, 4};
    const FullSoloGraphKey k1{0, 0, 0, 0, 1};

    // 1. Cold start without OOM (TUNDRA_WINDOW_WARM=0): commit first, then full entry live.
    {
        FakeVerifier v;
        FullSoloGraphEntry<int>* entry = nullptr;
        const bool ok = prepare_solo_run_graphs<int>(
            false,
            [&]() { return v.capture_commit(); },
            [&](FullSoloGraphEntry<int>*& out) { return v.ensure_solo(k4, out); },
            entry);
        CHECK(ok);
        CHECK(v.commit_attempts == 1);
        CHECK(v.commit_exec != 0 && v.live.count(v.commit_exec) == 1u);
        CHECK(entry != nullptr && v.live.count(entry->exec) == 1u);
        entry->launched = true;
        v.bp.select_full_solo();
        CHECK(!v.bp.needs_materialize());
        v.teardown();
    }

    // 2. Cold OOM on FIRST commit attempt with pre-existing full entry (e.g. from prepare()):
    // commit evicts optional full entry and succeeds on retry; ensure_solo then re-captures live full entry.
    {
        FakeVerifier v;
        v.full_cache.insert_and_touch(k4, v.alloc());
        v.commit_oom_left = 1;
        FullSoloGraphEntry<int>* entry = nullptr;
        const bool ok = prepare_solo_run_graphs<int>(
            false,
            [&]() { return v.capture_commit(); },
            [&](FullSoloGraphEntry<int>*& out) { return v.ensure_solo(k4, out); },
            entry);
        CHECK(ok);
        CHECK(v.commit_attempts == 2);
        CHECK(v.full_destroyed == 1);
        CHECK(v.commit_exec != 0 && v.live.count(v.commit_exec) == 1u);
        CHECK(entry != nullptr && v.full_cache.contains(k4) && v.live.count(entry->exec) == 1u);
        entry->launched = true;
        v.teardown();
    }

    // 3. Cold OOM on FIRST commit attempt + tight VRAM where full re-capture ALSO OOMs:
    // commit succeeds, full latches OOM, and run falls back cleanly to base bit-plane + on-demand logits.
    {
        FakeVerifier v;
        v.full_cache.insert_and_touch(k4, v.alloc());
        v.commit_oom_left = 1;
        v.full_oom_left = 1;
        FullSoloGraphEntry<int>* entry = nullptr;
        const bool ok = prepare_solo_run_graphs<int>(
            false,
            [&]() { return v.capture_commit(); },
            [&](FullSoloGraphEntry<int>*& out) { return v.ensure_solo(k4, out); },
            entry);
        CHECK(ok);
        CHECK(v.commit_attempts == 2);
        CHECK(v.full_destroyed == 1);
        CHECK(v.commit_exec != 0 && v.live.count(v.commit_exec) == 1u);
        CHECK(entry == nullptr);
        CHECK(!v.full_cache.enabled());
        CHECK(v.base_exec != 0 && v.live.count(v.base_exec) == 1u);
        v.bp.select_solo(false, false, 0, 4);
        CHECK(v.bp.needs_materialize());
        v.teardown();
    }

    // 4. 2-GPU overlap next_: cold OOM on FIRST next_->commit attempt never leaves prelaunch() with null exec.
    for (int full_oom : {0, 1}) {
        FakeVerifier next;
        next.full_cache.insert_and_touch(k4, next.alloc());
        next.commit_oom_left = 1;
        next.full_oom_left = full_oom;
        FullSoloGraphEntry<int>* next_entry = nullptr;
        const bool ok = prepare_solo_run_graphs<int>(
            false,
            [&]() { return next.capture_commit(); },
            [&](FullSoloGraphEntry<int>*& out) { return next.ensure_solo(k4, out); },
            next_entry);
        CHECK(ok);
        CHECK(next.commit_attempts == 2);
        CHECK(next.commit_exec != 0 && next.live.count(next.commit_exec) == 1u);
        const int pre_exec = next.prelaunch_select(k4);
        CHECK(pre_exec != 0 && next.live.count(pre_exec) == 1u);
        if (full_oom == 0) {
            CHECK(next_entry != nullptr && pre_exec == next_entry->exec);
            CHECK(!next.bp.needs_materialize());
        } else {
            CHECK(next_entry == nullptr && pre_exec == next.base_exec);
            CHECK(next.bp.needs_materialize());
        }
        next.teardown();
    }

    // 5. Stage-2 prelaunched=true: keep_full protects the in-flight prelaunched full graph during commit OOM.
    {
        FakeVerifier stage2;
        stage2.full_cache.insert_and_touch(k1, stage2.alloc());
        stage2.full_cache.insert_and_touch(k4, stage2.alloc());
        const int pre_exec = stage2.prelaunch_select(k4);
        CHECK(pre_exec != 0 && stage2.prelaunched_full);
        stage2.commit_oom_left = 1;
        FullSoloGraphEntry<int>* entry = nullptr;
        const FullSoloGraphKey* pre_keep = stage2.prelaunched_full ? &stage2.prelaunched_key : nullptr;
        const bool ok = prepare_solo_run_graphs<int>(
            /*prelaunched=*/true,
            [&]() {
                const bool cok = stage2.capture_commit(pre_keep);
                stage2.prelaunched_full = false;
                return cok;
            },
            [&](FullSoloGraphEntry<int>*& out) {
                out = nullptr;
                CHECK(false);  // must not run when prelaunched=true
                return false;
            },
            entry);
        CHECK(ok);
        CHECK(entry == nullptr);
        CHECK(!stage2.prelaunched_full);
        CHECK(stage2.commit_exec != 0);
        CHECK(!stage2.full_cache.contains(k1));
        CHECK(stage2.full_cache.contains(k4) && stage2.live.count(pre_exec) == 1u);
        stage2.teardown();
    }
}

void test_single_slot_transition_destroy_error() {
    namespace bds = strata::program::batch_direct_slot;
    int cached_exec = 77;
    int cached_slot = 0;
    int graph_destroyed = 0;
    int instantiate_calls = 0;
    const auto res = bds::execute_single_slot_graph_transition<int, int>(
        cached_exec, cached_slot, /*want_slot=*/1,
        []() { return true; },
        [](int& g) { g = 55; return true; },
        [&](int g) { CHECK(g == 55); ++graph_destroyed; },
        [](int, int) { return false; },
        [](int exec) -> bool { CHECK(exec == 77); return false; },
        [&](int&, int) { ++instantiate_calls; return true; },
        []() {},
        [](int) {});
    CHECK(!res.ok);
    CHECK(res.destroyed_prior);
    CHECK(!res.instantiated_new);
    CHECK(cached_exec == 0);
    CHECK(cached_slot == -1);
    CHECK(instantiate_calls == 0);
    CHECK(graph_destroyed == 1);
}

}  // namespace

int main() {
    test_elastic_shrink_restore_isolation();
    test_sel_long_and_tree_isolation();
    test_batch_and_single_slot_isolation();
    test_invalidation_and_eviction();
    test_loop_bank_swap();
    test_dual_variant_solo_state_preservation();
    test_solo_demand_full_logits_matrix();
    test_bgen_sampler_demand_and_keys();
    test_full_solo_graph_cache_lru_and_oom_fallback();
    test_cold_commit_oom_lifetime_and_overlap();
    test_single_slot_transition_destroy_error();
    if (g_fail) {
        std::fprintf(stderr, "verify_bitplane_state_test: %d passed, %d FAILED\n", g_pass, g_fail);
        return 1;
    }
    std::fprintf(stderr, "verify_bitplane_state_test: %d passed\n", g_pass);
    return 0;
}
