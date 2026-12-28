// (asserts stay on in a Release build: the test is its own check)
#undef NDEBUG
#include "strata/core/serve_stop_bound.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

int main() {
    int cases = 0;
    // Independent reference: the existing emission loop, including its budget and EOS rules.
    for (int accepted = 1; accepted <= 16; ++accepted)
        for (int remaining = 1; remaining <= 18; ++remaining)
            for (int eos = -1; eos < accepted; ++eos) {
                std::vector<int> outputs(accepted);
                for (int i = 0; i < accepted; ++i) outputs[i] = i == eos ? -1 : 100 + i;
                std::vector<int> reference;
                for (int i = 0; i < accepted && static_cast<int>(reference.size()) < remaining; ++i) {
                    reference.push_back(outputs[i]);
                    if (outputs[i] == -1) break;
                }
                const int kept = strata::core::serve_stop_bound(accepted, remaining, outputs.data(),
                                                               [](int t) { return t == -1; });
                assert(kept > 0 && kept <= accepted && kept <= remaining);
                assert(std::vector<int>(outputs.begin(), outputs.begin() + kept) == reference);
                // Unlike the old full-window commit, no unexposed input suffix enters the cached history.
                assert(kept == static_cast<int>(reference.size()));
                ++cases;
            }
    assert(strata::core::serve_stop_bound(4, 0, static_cast<const int*>(nullptr), [](int) { return false; }) == 0);
    // GEN hold=N:ID: against the emission loop with the hold (stop after N emitted tokens unless ID came first; EOS and
    // max_new as before), for every window shape, start, hold, max_new and place of ID / EOS in the window
    int hold_cases = 0;
    const int ID = 7777;   // a real token id (a negative one means "no hold")
    for (int accepted = 1; accepted <= 8; ++accepted)
        for (int produced = 0; produced <= 6; ++produced)
            for (int hold = 1; hold <= 10; ++hold)
                for (int max_new = produced + 1; max_new <= 12; ++max_new)
                    for (int id_at = -1; id_at < accepted; ++id_at)
                        for (int eos = -1; eos < accepted; ++eos) {
                            if (eos >= 0 && eos == id_at) continue;
                            if (produced >= hold) continue;   // a hold the request already reached has ended it
                            std::vector<int> outputs(accepted);
                            for (int i = 0; i < accepted; ++i) outputs[i] = i == eos ? -1 : i == id_at ? ID : 100 + i;
                            std::vector<int> reference;
                            bool on = true;
                            int64_t done = produced;
                            for (int i = 0; i < accepted; ++i) {
                                const int64_t cap = on ? std::min(max_new, hold) : max_new;
                                if (done >= cap) break;
                                reference.push_back(outputs[i]);
                                ++done;
                                if (outputs[i] == ID) on = false;
                                if (outputs[i] == -1) break;
                            }
                            const int64_t rem = strata::core::serve_hold_remaining(accepted, produced, max_new, hold, ID,
                                                                                   outputs.data());
                            const int kept = strata::core::serve_stop_bound(accepted, rem, outputs.data(),
                                                                           [](int t) { return t == -1; });
                            assert(kept == static_cast<int>(reference.size()));
                            assert(std::vector<int>(outputs.begin(), outputs.begin() + kept) == reference);
                            // no hold: exactly the max_new bound
                            assert(strata::core::serve_hold_remaining(accepted, produced, max_new, -1, ID, outputs.data()) ==
                                   max_new - produced);
                            ++hold_cases;
                        }
    std::cout << "SUMMARY hold cases=" << hold_cases << " passed\n";
    // --batch slots (P2b): the slot's windows (SlotHold helpers) against an independent per-token reference, over a whole reply
    // of several windows of changing width: same tokens, same finish, the commit never past what was emitted, the hold ending at
    // exactly N unless ID came first.  (A window may stop at the hold while ID is still in its rows: the next window goes on.)
    int slot_cases = 0;
    const int widths[4] = {1, 3, 2, 4};
    for (int first = 0; first < 4; ++first)
        for (int hold = 1; hold <= 10; ++hold)
            for (int max_new = 1; max_new <= 12; ++max_new)
                for (int id_at = -1; id_at < 12; ++id_at)
                    for (int eos = -1; eos < 12; ++eos) {
                        if (eos >= 0 && eos == id_at) continue;
                        if (hold > 12) continue;
                        std::vector<int> stream(14);
                        for (int i = 0; i < 14; ++i) stream[i] = i == eos ? -1 : i == id_at ? ID : 100 + i;
                        // reference: one token at a time
                        std::vector<int> ref;
                        std::string ref_fin;
                        {
                            bool on = true;
                            for (int i = 0; i < 14; ++i) {
                                ref.push_back(stream[i]);
                                if (stream[i] == ID) on = false;
                                const int produced = static_cast<int>(ref.size());
                                if (stream[i] == -1) { ref_fin = "stop"; break; }
                                if (produced >= max_new) { ref_fin = "length"; break; }
                                if (on && produced >= hold) { ref_fin = "hold"; break; }
                            }
                        }
                        // the slot: windows of widths[...] rows, the cap per window as generate.cpp has it
                        strata::core::SlotHold h = strata::core::slot_hold_from(hold, ID, true);
                        std::vector<int> got;
                        std::string fin;
                        int64_t produced = 0, committed_rows = 0;
                        for (int w = first; fin.empty() && produced < 14; ++w) {
                            const int nrow = widths[w % 4];
                            int kp = 1;   // the proposals the target picked, in order (here: all of them), and nothing ended
                            while (kp < nrow && produced + kp < 14 && stream[produced + kp - 1] != -1 &&
                                   produced + kp + 1 <= strata::core::slot_cap(max_new, h))
                                ++kp;
                            committed_rows += kp;
                            const int64_t base = produced;   // (the window's rows start here; `produced` counts on while they are emitted)
                            for (int j = 0; j < kp; ++j) {
                                const int y = stream[base + j];
                                got.push_back(y);
                                ++produced;
                                strata::core::slot_hold_emitted(h, y);
                                if (y == -1) fin = "stop";
                                else if (produced >= max_new) fin = "length";
                                else if (strata::core::slot_hold_reached(h, produced, max_new)) fin = "hold";
                                if (!fin.empty()) break;
                            }
                        }
                        if (got != ref || fin != ref_fin) {
                            std::cerr << "MISMATCH first=" << first << " hold=" << hold << " max_new=" << max_new << " id_at=" << id_at << " eos=" << eos
                                      << " got:";
                            for (int y : got) std::cerr << ' ' << y;
                            std::cerr << " (" << fin << ") ref:";
                            for (int y : ref) std::cerr << ' ' << y;
                            std::cerr << " (" << ref_fin << ")\n";
                        }
                        assert(got == ref);
                        assert(fin == ref_fin);
                        assert(committed_rows == static_cast<int64_t>(got.size()));   // not one row committed past what was emitted
                        if (fin == "hold") {
                            assert(static_cast<int>(got.size()) == hold);
                            for (int y : got) assert(y != ID);
                        }
                        // no hold: the hold helpers change nothing
                        assert(strata::core::slot_cap(max_new, strata::core::SlotHold{}) == max_new);
                        ++slot_cases;
                    }
    assert(!strata::core::slot_hold_from(5, -1, true).on && !strata::core::slot_hold_from(0, ID, true).on &&
           !strata::core::slot_hold_from(5, ID, false).on && strata::core::slot_hold_from(5, ID, true).on);
    std::cout << "SUMMARY slot hold cases=" << slot_cases << " passed\n";
    // on unless the variable is exactly "0" (every backend, since the bound left HIP-only)
    assert(strata::core::serve_stop_bound_on(nullptr));
    assert(strata::core::serve_stop_bound_on("1"));
    assert(strata::core::serve_stop_bound_on(""));
    assert(!strata::core::serve_stop_bound_on("0"));
    std::cout << "SUMMARY stop_bound cases=" << cases << " passed\n";

    // ---- STRATA_SERVE_STOP_SKIP: a window that finishes after the server's STOP is dropped whole -----------------------
    // the decision: only when enabled, STOP seen, not merged, not the request's first window, and the commit still undone
    int skip_cases = 0;
    for (int m = 0; m < 32; ++m) {
        const bool enabled = m & 1, stop = m & 2, merged = m & 4, first = m & 8, deferred = m & 16;
        assert(strata::core::serve_skip_stopped_window(enabled, stop, merged, first, deferred) ==
               (enabled && stop && !merged && !first && deferred));
        ++skip_cases;
    }
    assert(strata::core::serve_stop_skip_on(nullptr));
    assert(strata::core::serve_stop_skip_on("1"));
    assert(strata::core::serve_stop_skip_on(""));
    assert(!strata::core::serve_stop_skip_on("0"));
    // A ledger of the serial loop: windows of 1..6 rows; each window commits and prints its rows (bounded by the cap, as above) unless it is dropped;
    // STOP is seen from the end of window `stop_at` on (-1: never) and the loop breaks after the first window that saw it.
    // Properties: (1) no STOP, or the switch off: the ledger is the plain loop's; (2) the switch on and the stopped window eligible (not the
    // first, commit undone): that window adds nothing - committed rows = the rows of the windows before it; (3) not eligible (the first window,
    // or a one-row window the state advanced itself): as without the switch; (4) the cap ends a request before STOP is looked at: same rows.
    int ledger_cases = 0;
    for (int code = 0; code < 6 * 6 * 6 * 6; ++code) {
        int rows[4];
        for (int w = 0; w < 4; ++w) rows[w] = 1 + (code / (w == 0 ? 1 : w == 1 ? 6 : w == 2 ? 36 : 216)) % 6;
        for (int stop_at = -1; stop_at < 4; ++stop_at)
            for (int self_mask = 0; self_mask < 16; ++self_mask)   // window w is a self-committed one-row window (only when rows[w] == 1)
                for (int cap = 1; cap <= 12; cap += 3)
                    for (int on = 0; on < 2; ++on) {
                        auto run = [&](bool enabled, int& committed, int& emitted) {
                            committed = emitted = 0;
                            for (int w = 0; w < 4 && emitted < cap; ++w) {
                                const bool deferred = !(rows[w] == 1 && ((self_mask >> w) & 1));
                                const bool stop_seen = stop_at >= 0 && w >= stop_at;
                                if (strata::core::serve_skip_stopped_window(enabled, stop_seen, false, w == 0, deferred)) break;
                                const int b = std::min(rows[w], cap - emitted);
                                committed += b;
                                emitted += b;
                                if (stop_seen) break;
                            }
                        };
                        int c_on = 0, e_on = 0, c_off = 0, e_off = 0;
                        run(on != 0, c_on, e_on);
                        run(false, c_off, e_off);
                        assert(c_on == e_on && c_off == e_off);   // rows committed = tokens printed in this model: never a row the client was not sent
                        if (!on || stop_at < 0) {
                            assert(c_on == c_off);   // (1)
                        } else {
                            // the rows of the windows before `stop_at`, up to the cap
                            int before = 0;
                            for (int w = 0; w < stop_at && before < cap; ++w) before += std::min(rows[w], cap - before);
                            const bool deferred = !(rows[stop_at] == 1 && ((self_mask >> stop_at) & 1));
                            if (before >= cap) assert(c_on == before && c_off == before);   // (4)
                            else if (stop_at > 0 && deferred) {
                                assert(c_on == before);                                       // (2)
                                assert(c_off == before + std::min(rows[stop_at], cap - before));
                            } else {
                                assert(c_on == c_off);                                        // (3)
                            }
                        }
                        ++ledger_cases;
                    }
    }
    std::cout << "SUMMARY stop_skip decision cases=" << skip_cases << " ledger cases=" << ledger_cases << " passed\n";

    // ---- One-shot owner-bound hold lease & end/reuse decisions (v2) --------------------------------------------------
    {
        assert(strata::core::parse_hold_token(nullptr) == 0);
        assert(strata::core::parse_hold_token("") == 0);
        assert(strata::core::parse_hold_token("0") == 0);
        assert(strata::core::parse_hold_token("-1") == 0);
        assert(strata::core::parse_hold_token("12a") == 0);
        assert(strata::core::parse_hold_token(" 12") == 0);
        assert(strata::core::parse_hold_token("18446744073709551616") == 0);   // uint64 overflow
        assert(strata::core::parse_hold_token("1") == 1);
        assert(strata::core::parse_hold_token("42") == 42);
        assert(strata::core::parse_hold_token("18446744073709551615") == UINT64_MAX);
    }

    {
        // HoldLease TTL: windows + wall-clock expiry, token matching, solo ttl_windows=0.
        strata::core::HoldLease lease;
        assert(!lease.active());
        lease.arm(101, /*now_window=*/10, /*now_ms=*/1000, /*priv=*/true, /*ttl_windows=*/4, /*ttl_ms=*/500);
        assert(lease.active() && lease.private_only);
        assert(!lease.matches(0, 10, 1000));
        assert(!lease.matches(102, 10, 1000));
        assert(lease.matches(101, 10, 1000));
        assert(lease.matches(101, 13, 1499));
        assert(lease.expired(14, 1499));        // window TTL reached (10 + 4)
        assert(!lease.matches(101, 14, 1499));
        assert(lease.expired(10, 1500));        // wall-clock TTL reached (1000 + 500)
        assert(!lease.matches(101, 10, 1500));
        lease.clear();
        assert(!lease.active() && !lease.private_only);

        // Solo main session (ttl_windows == 0): only wall-clock TTL expires it.
        lease.arm(202, /*now_window=*/0, /*now_ms=*/5000, /*priv=*/true, /*ttl_windows=*/0, /*ttl_ms=*/strata::core::kHoldTtlMs);
        assert(!lease.expired(999999, 5000 + strata::core::kHoldTtlMs - 1));
        assert(lease.matches(202, 999999, 5000 + strata::core::kHoldTtlMs - 1));
        assert(lease.expired(0, 5000 + strata::core::kHoldTtlMs));
        assert(!lease.matches(202, 0, 5000 + strata::core::kHoldTtlMs));
    }

    {
        // serve_hold_finished: BGEN max_new=1, hold=1 must end as "length" (false), NOT "hold".
        assert(!strata::core::serve_hold_finished(true, "length", 1, 1, 1));
        assert(strata::core::serve_hold_finished(true, "length", 1, 1, 64));
        assert(strata::core::serve_hold_finished(true, "cancel", 1, 1, 64));
        assert(strata::core::serve_hold_finished(true, "length", 5, 5, 64));
        assert(!strata::core::serve_hold_finished(true, "length", 64, 64, 64));
        assert(!strata::core::serve_hold_finished(true, "stop", 5, 5, 64));
        assert(!strata::core::serve_hold_finished(true, "nonfinite", 5, 5, 64));
        assert(!strata::core::serve_hold_finished(false, "length", 5, 5, 64));
        assert(!strata::core::serve_hold_finished(true, "length", 4, 5, 64));
        assert(!strata::core::serve_hold_finished(true, nullptr, 5, 5, 64));

        // slot_finish_reason: EOS > hold > cancel > length.
        const auto h_on = strata::core::slot_hold_from(5, ID, true, 77);
        const auto h_off = strata::core::SlotHold{};
        assert(std::string(strata::core::slot_finish_reason(true, true, h_on, 5, 64, false)) == "stop");
        assert(std::string(strata::core::slot_finish_reason(true, true, h_off, 5, 64, false)) == "stop");    // EOS > cancel!
        assert(std::string(strata::core::slot_finish_reason(false, true, h_on, 5, 64, false)) == "hold");    // hold > racing BSTOP
        assert(std::string(strata::core::slot_finish_reason(false, true, h_on, 4, 64, false)) == "cancel");  // hold not reached -> cancel
        assert(std::string(strata::core::slot_finish_reason(false, true, h_off, 64, 64, false)) == "cancel"); // cancel > length
        assert(std::string(strata::core::slot_finish_reason(false, false, h_on, 5, 5, false)) == "length");  // max_new reached -> length
        assert(std::string(strata::core::slot_finish_reason(false, false, h_off, 3, 64, true)) == "length"); // context_full -> length
        assert(strata::core::slot_finish_reason(false, false, h_off, 3, 64, false) == nullptr);
    }

    {
        // Exhaustive matrix for serve_live_end_decision & serve_slot_end_decision.
        int dec_cases = 0;
        for (int pc = 0; pc <= 1; ++pc)
            for (int ckpt = 0; ckpt <= 1; ++ckpt)
                for (int hold_end = 0; hold_end <= 1; ++hold_end)
                    for (uint64_t tok : {uint64_t{0}, uint64_t{55}})
                        for (int imgs = 0; imgs <= 1; ++imgs)
                            for (int tainted = 0; tainted <= 1; ++tainted) {
                                const auto sd = strata::core::serve_slot_end_decision(
                                    pc != 0, ckpt != 0, hold_end != 0, tok, imgs != 0, tainted != 0);
                                const bool ok = !imgs && !tainted;
                                const bool want_norm = ok && pc && ckpt;
                                const bool want_lease = ok && hold_end && tok != 0;
                                assert(sd.normal_cache == want_norm);
                                assert(sd.mint_lease == want_lease);
                                assert(sd.private_only == (!want_norm && want_lease));
                                assert(sd.keep_cache == (want_norm || want_lease));
                                if (!imgs) {
                                    const auto ld = strata::core::serve_live_end_decision(
                                        pc != 0, ckpt != 0, hold_end != 0, tok, !tainted);
                                    assert(ld.normal_cache == want_norm);
                                    assert(ld.mint_lease == want_lease);
                                    assert(ld.private_only == (!want_norm && want_lease));
                                    assert(ld.keep_cache == (want_norm || want_lease));
                                }
                                ++dec_cases;
                            }
        std::cout << "SUMMARY hold end decision cases=" << dec_cases << " passed\n";
    }

    {
        // Owner-token reuse isolation (live and slot): foreign request without token -> 0% reuse.
        strata::core::HoldLease lease;
        lease.arm(777, /*now_window=*/100, /*now_ms=*/2000, /*priv=*/true, /*ttl_windows=*/16, /*ttl_ms=*/5000);

        // cache_prompt=0 cannot read ordinary prefixes, even with a matching public lease.
        for (bool priv : {false, true}) {
            auto candidate = lease;
            candidate.private_only = priv;
            for (uint64_t use : {0ULL, 777ULL, 888ULL})
                for (int64_t now : {6999, 7000}) {
                    const auto* match = candidate.matches(use, 100, now) ? &candidate : nullptr;
                    assert(strata::core::serve_can_match_prefix(false, match) == (priv && use == 777 && now < 7000));
                    assert(strata::core::serve_can_match_prefix(true, match));
                }
        }
        assert(!strata::core::serve_can_match_prefix(false));

        // Live session under pc=0 with private hold lease (777): live_ok is false (ldec.normal_cache=false)!
        assert(!strata::core::serve_can_reuse_live(false, false, lease, 0, 100, 2000));      // foreign without token
        assert(!strata::core::serve_can_reuse_live(false, false, lease, 888, 100, 2000));    // wrong owner token
        assert(strata::core::serve_can_reuse_live(false, false, lease, 777, 100, 2000));     // right owner (private hold!)
        assert(!strata::core::serve_can_reuse_live(false, false, strata::core::HoldLease{}, 777, 100, 2000)); // cleared lease
        assert(!strata::core::serve_can_reuse_live(false, false, lease, 777, 116, 2000));    // window TTL expired
        assert(!strata::core::serve_can_reuse_live(false, false, lease, 777, 100, 7000));    // wall-clock TTL expired
        // Live session under pc=1 with ckpt=0 private hold lease (live_ok=false): foreign still blocked, owner hits!
        assert(!strata::core::serve_can_reuse_live(true, false, lease, 0, 100, 2000));
        assert(strata::core::serve_can_reuse_live(true, false, lease, 777, 100, 2000));
        // Live session with ordinary prompt cache enabled (pc=1, live_ok=true, non-private): reusable without token.
        assert(strata::core::serve_can_reuse_live(true, true, strata::core::HoldLease{}, 0, 100, 2000));
        assert(!strata::core::serve_can_reuse_live(true, false, strata::core::HoldLease{}, 0, 100, 2000));

        // Batch slot under pc=0 (normal_cache=false, private hold lease 777):
        assert(!strata::core::serve_can_reuse_slot(false, false, true, false, false, lease, 0, 100, 2000));     // foreign without token
        assert(!strata::core::serve_can_reuse_slot(false, false, true, false, false, lease, 888, 100, 2000));   // wrong owner token
        assert(strata::core::serve_can_reuse_slot(false, false, true, false, false, lease, 777, 100, 2000));    // right owner
        assert(!strata::core::serve_can_reuse_slot(false, true, true, false, false, lease, 777, 100, 2000));    // active slot rejected
        assert(!strata::core::serve_can_reuse_slot(false, false, false, false, false, lease, 777, 100, 2000));  // !cached rejected
        assert(!strata::core::serve_can_reuse_slot(false, false, true, true, false, lease, 777, 100, 2000));    // tainted slot rejected!
        assert(!strata::core::serve_can_reuse_slot(false, false, true, false, false, lease, 777, 116, 2000));   // expired window TTL
        assert(!strata::core::serve_can_reuse_slot(false, false, true, false, false, lease, 777, 100, 7000));   // expired ms TTL
        // Slot under pc=1 with ckpt=0 private hold lease: foreign request still blocked!
        assert(!strata::core::serve_can_reuse_slot(true, false, true, false, false, lease, 0, 100, 2000));
        // Ordinary cached slot (normal_cache=true): reusable without token, still blocked if tainted.
        assert(strata::core::serve_can_reuse_slot(true, false, true, false, true, strata::core::HoldLease{}, 0, 100, 2000));
        assert(!strata::core::serve_can_reuse_slot(true, false, true, true, true, strata::core::HoldLease{}, 0, 100, 2000));
    }

    {
        // non_pmtp_group_needs_compact: protect interior hold_protected slot without stalling active slots.
        bool active[4] = {true, false, false, false};
        bool held[4]   = {false, true, false, false};
        auto is_act = [&](int b) { return active[b]; };
        auto is_hld = [&](int b) { return held[b]; };
        // S = last_active + 1 = 1: held slot 1 is outside [0, 1) -> no compact needed.
        assert(!strata::core::non_pmtp_group_needs_compact(0, 1, is_act, is_hld));
        // Activate slot 2 -> S = 3: held slot 1 is strictly inside [0, 3) -> compact!
        active[2] = true;
        assert(strata::core::non_pmtp_group_needs_compact(0, 3, is_act, is_hld));
        // Once slot 1 hold expires/revokes -> no compact needed.
        held[1] = false;
        assert(!strata::core::non_pmtp_group_needs_compact(0, 3, is_act, is_hld));
    }
    // 6) v3: TTL boundary crossing between private slot selection and KV handoff (slot_read & non-CoW copy_from_slot).
    {
        struct SimSlot {
            bool active = false;
            bool cached = false;
            bool normal_cache = false;
            bool hold_only = false;
            bool tainted = false;
            bool shared_kv_release_pending = false;
            std::vector<int32_t> ids;
            strata::core::HoldLease hold_lease{};
            void clear_cache() { cached = false; normal_cache = false; hold_only = false; hold_lease.clear(); }
        };
        auto run_ttl_handoff_sim = [](bool is_slot_read, bool fail_copy) {
            SimSlot sl;
            sl.ids = {11, 12, 13, 14};
            sl.cached = true;
            sl.normal_cache = false;
            sl.hold_only = true;
            sl.hold_lease.arm(81, /*now_window=*/10, /*now_ms=*/0, /*priv=*/true);

            int release_calls = 0;
            auto drop_private = [&](bool allow_sync) {
                sl.clear_cache();
                sl.ids.clear();
                if (!allow_sync) sl.shared_kv_release_pending = true;
                else ++release_calls;
            };
            auto reap = [&](int64_t now_win, int64_t now_ms, int skip_slot, bool allow_sync) {
                if (skip_slot != 0 && sl.hold_lease.active() && !sl.hold_lease.handoff_pinned &&
                    (sl.active || !sl.cached || sl.tainted || sl.hold_lease.expired(now_win, now_ms))) {
                    if (sl.hold_only) drop_private(allow_sync);
                    else sl.hold_lease.clear();
                }
                if (allow_sync && skip_slot != 0 && !sl.active && !sl.cached &&
                    !sl.hold_lease.handoff_pinned && sl.shared_kv_release_pending) {
                    sl.shared_kv_release_pending = false;
                    ++release_calls;
                }
            };

            // At t = 29,999 ms: tokens 0 and 80 rejected, owner token 81 accepted.
            assert(!strata::core::serve_can_reuse_slot(false, sl.active, sl.cached, sl.tainted, sl.normal_cache, sl.hold_lease, 0, 10, 29999));
            assert(!strata::core::serve_can_reuse_slot(false, sl.active, sl.cached, sl.tainted, sl.normal_cache, sl.hold_lease, 80, 10, 29999));
            assert(strata::core::serve_can_reuse_slot(false, sl.active, sl.cached, sl.tainted, sl.normal_cache, sl.hold_lease, 81, 10, 29999));
            const int64_t selected_len = static_cast<int64_t>(sl.ids.size());
            assert(selected_len == 4);

            // Pin handoff immediately upon selection (before preflight evict / reap).
            sl.hold_lease.pin_handoff();

            // Clock crosses BOTH wall-clock TTL (30,000 ms) and window TTL (266) before preflight eviction runs!
            const int64_t post_ms = 30000;
            const int64_t post_win = 10 + strata::core::kHoldTtlWindows;
            assert(!sl.hold_lease.reapable(post_win, post_ms));
            // Preflight evict passes skip_slot=0 AND pin also protects even if another path calls reap(skip_slot=-1).
            reap(post_win, post_ms, /*skip_slot=*/0, /*allow_sync=*/true);
            reap(post_win, post_ms, /*skip_slot=*/-1, /*allow_sync=*/true);
            assert(release_calls == 0);
            assert(sl.cached);
            assert(sl.ids == std::vector<int32_t>({11, 12, 13, 14}));
            assert(strata::core::serve_slot_handoff_valid(sl.tainted, sl.cached, static_cast<int64_t>(sl.ids.size()), selected_len));

            if (is_slot_read) {
                std::vector<int32_t> held = std::move(sl.ids);
                held.resize(static_cast<size_t>(selected_len));
                assert(held == std::vector<int32_t>({11, 12, 13, 14}));
            } else if (fail_copy) {
                // Failed non-CoW copy_from_slot: unpin, drop private slot cache via fence, fall back to resume=0.
                sl.hold_lease.unpin_handoff();
                if (sl.hold_only) drop_private(/*allow_sync=*/true);
                assert(release_calls == 1);
                assert(!sl.cached && sl.ids.empty() && !sl.hold_lease.active());
            } else {
                // Successful non-CoW copy_from_slot: copy prefix intact, then consume lease and release private slot.
                std::vector<int32_t> copied = sl.ids;
                assert(copied == std::vector<int32_t>({11, 12, 13, 14}));
                sl.hold_lease.unpin_handoff();
                drop_private(/*allow_sync=*/true);
                assert(release_calls == 1);
            }
        };
        run_ttl_handoff_sim(/*is_slot_read=*/true, /*fail_copy=*/false);
        run_ttl_handoff_sim(/*is_slot_read=*/false, /*fail_copy=*/false);
        run_ttl_handoff_sim(/*is_slot_read=*/false, /*fail_copy=*/true);

        // Unpinned expired private lease IS reapable at t = 30,000 ms, and deferred shared_kv_release_pending drains once sync is allowed.
        SimSlot unpinned;
        unpinned.ids = {1, 2, 3};
        unpinned.cached = true;
        unpinned.hold_only = true;
        unpinned.hold_lease.arm(91, 0, 0, true);
        assert(unpinned.hold_lease.reapable(0, 30000));
        assert(!strata::core::serve_slot_handoff_valid(false, false, 0, 4));
        assert(!strata::core::serve_slot_handoff_valid(true, true, 4, 4));
        assert(!strata::core::serve_slot_handoff_valid(false, true, 3, 4));
        assert(strata::core::serve_slot_handoff_valid(false, true, 4, 4));
    }
    // 7) v3: BYIELD and BCO must never publish ckpt=0 (or prompt_cache=0) into normal_cache, nor clobber a held slot.
    {
        // pc=6, req_ckpt=false -> BYIELD refused!
        assert(!strata::core::serve_can_byield(/*pc=*/true, /*req_ckpt=*/false, /*slot_valid=*/true,
                                               /*active=*/false, /*hold_prot=*/false, /*admit_ok=*/true,
                                               /*has_imgs=*/false, /*rem_gt_chunk=*/true));
        // pc=6, req_ckpt=true, target slot has active hold lease -> BYIELD refused!
        assert(!strata::core::serve_can_byield(true, true, true, false, /*hold_prot=*/true, true, false, true));
        // pc=0 -> BYIELD refused!
        assert(!strata::core::serve_can_byield(false, true, true, false, false, true, false, true));
        // invalid slot index -> BYIELD refused!
        assert(!strata::core::serve_can_byield(true, true, false, false, false, true, false, true));
        // pc=6, req_ckpt=true, unheld idle slot -> BYIELD allowed.
        assert(strata::core::serve_can_byield(true, true, true, false, false, true, false, true));

        // BCO publication: allowed ONLY when prompt_cache_on && lead_req_ckpt && follower_req_ckpt.
        for (int pc = 0; pc < 2; ++pc)
            for (int lc = 0; lc < 2; ++lc)
                for (int fc = 0; fc < 2; ++fc)
                    assert(strata::core::serve_can_bco_publish(pc != 0, lc != 0, fc != 0) == (pc && lc && fc));
    }
    // 8) v3: parse_hold_use_in_tail for early BGEN refusal.
    {
        assert(strata::core::parse_hold_use_in_tail(" temperature=0 hold_use=42 1,2,3") == 42ULL);
        assert(strata::core::parse_hold_use_in_tail("ckpt=0 hold_use=18446744073709551615 11,12") == UINT64_MAX);
        assert(strata::core::parse_hold_use_in_tail("temperature=0 1,2,3 hold_use=99") == 0ULL);  // after prompt IDs -> ignored
        assert(strata::core::parse_hold_use_in_tail("hold_use=0 1,2") == 0ULL);
        assert(strata::core::parse_hold_use_in_tail("hold_use=-1 1,2") == 0ULL);
        assert(strata::core::parse_hold_use_in_tail("hold_use=18446744073709551616 1,2") == 0ULL);  // overflow
        assert(strata::core::parse_hold_use_in_tail("hold_use=12abc 1,2") == 0ULL);
        assert(strata::core::parse_hold_use_in_tail(nullptr) == 0ULL);
    }
    std::cout << "SUMMARY v3 hold lease + TTL handoff + BYIELD/BCO + compact checks passed\n";
}
