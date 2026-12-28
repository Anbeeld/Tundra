#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace strata::core {
// A committed input row must correspond to an output the caller can expose.
// The last exposed output remains the next unconsumed token, as in the scalar loop.
template<class Token, class IsEos>
int serve_stop_bound(int accepted, int64_t remaining, const Token* outputs, IsEos is_eos) {
    const int count = static_cast<int>(std::min<int64_t>(accepted, std::max<int64_t>(0, remaining)));
    for (int i = 0; i < count; ++i)
        if (is_eos(outputs[i])) return i + 1;
    return count;
}

// GEN hold=N:ID (the server's thinking budget): the request ends after N emitted tokens unless token ID (</think>) came
// first, and the session keeps exactly what it emitted, so the server's next pass - the same prompt plus those tokens plus
// its wrap-up - continues from the live session instead of a checkpoint before the reasoning.  The rows a window may still
// emit (`remaining` for serve_stop_bound): up to the hold, unless ID is among the outputs before it, else up to max_new.
// hold_n <= 0 or hold_id < 0: no hold.  `produced`: the tokens this request emitted before the window.
template<class Token>
int64_t serve_hold_remaining(int accepted, int64_t produced, int64_t max_new, int64_t hold_n, int64_t hold_id,
                             const Token* outputs) {
    if (hold_n <= 0 || hold_id < 0) return max_new - produced;
    const int64_t cap = std::min(max_new, hold_n) - produced;
    for (int64_t i = 0; i < accepted && i < cap; ++i)
        if (static_cast<int64_t>(outputs[i]) == hold_id) return max_new - produced;
    return cap;
}

// --batch slot (P2b): the same hold for one slot of the batch windows.  A slot emits through windows of its own (one row, or one
// row plus its accepted proposals), so the hold is a per-slot state: on until ID is emitted, n = the emitted tokens (counted from
// the request's start, the admission's first token included) after which the slot ends with finish "hold" and its sessions at exactly
// what it fed (all emitted tokens but the last).  The cap below is conservative for a window that might emit ID: the rows of that window
// stop at the hold, and the next window (hold off) goes on - never more rows than the unconditional cap, never fewer than one.
struct SlotHold {
    bool on = false;
    int64_t n = 0;
    int64_t id = -1;
    uint64_t token = 0;
};
inline SlotHold slot_hold_from(long long hold_n, long long hold_id, bool on, uint64_t token = 0) {
    SlotHold h;
    h.on = on && hold_n > 0 && hold_id >= 0;
    h.n = hold_n;
    h.id = hold_id;
    h.token = h.on ? token : 0;
    return h;
}
// the tokens a slot may emit in all before its next window decides again (max_new, or the hold while it is on)
inline int64_t slot_cap(int64_t max_new, const SlotHold& h) { return h.on ? std::min(max_new, h.n) : max_new; }
// a token y was emitted: the hold is over when it is ID
inline void slot_hold_emitted(SlotHold& h, int64_t y) {
    if (h.on && y == h.id) {
        h.on = false;
        h.token = 0;
    }
}
// the slot reached its hold (ID not emitted, max_new not reached): BDONE says "hold"
inline bool slot_hold_reached(const SlotHold& h, int64_t produced, int64_t max_new) {
    return h.on && produced >= h.n && produced < max_new;
}

// Strict positive unsigned 64-bit decimal parser for hold_id= / hold_use= / UNHOLD tokens.
// Returns 0 on invalid syntax, zero, sign, whitespace, trailing characters, or uint64_t overflow.
inline uint64_t parse_hold_token(const char* s) {
    if (s == nullptr || *s == '\0') return 0;
    uint64_t val = 0;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0;
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > (UINT64_MAX - d) / 10ULL) return 0;
        val = val * 10ULL + d;
    }
    return val;
}

// Scan leading whitespace-separated key=value options (stopping at the first token without '=') for hold_use=<u64>.
// Used on early BGEN refusal so unrecoverable malformed/invalid-max_new commands never leave an unconsumed lease behind.
inline uint64_t parse_hold_use_in_tail(const char* tail) {
    if (tail == nullptr) return 0;
    uint64_t found = 0;
    const char* p = tail;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0') break;
        const char* tok_start = p;
        const char* eq = nullptr;
        while (*p != '\0' && *p != ' ' && *p != '\t') {
            if (*p == '=' && eq == nullptr) eq = p;
            ++p;
        }
        if (eq == nullptr) break;  // prompt token list starts here
        const size_t klen = static_cast<size_t>(eq - tok_start);
        if (klen == 8 && std::memcmp(tok_start, "hold_use", 8) == 0) {
            const char* vs = eq + 1;
            const size_t vlen = static_cast<size_t>(p - vs);
            if (vlen > 0 && vlen <= 20) {
                char buf[24];
                std::memcpy(buf, vs, vlen);
                buf[vlen] = '\0';
                found = parse_hold_token(buf);
            } else {
                found = 0;
            }
        }
    }
    return found;
}

// Bounded TTL for an unredeemed reasoning-budget hold lease (completed batch windows and monotonic wall-clock ms).
inline constexpr int64_t kHoldTtlWindows = 256;
inline constexpr int64_t kHoldTtlMs = 30000;

// Explicit one-shot owner-bound continuation lease minted when a request ends in "hold" with a positive hold_id token.
// Without a matching unexpired hold_use token, private_only state (--prompt-cache 0 or ckpt=0) is never reused.
struct HoldLease {
    uint64_t token = 0;
    int64_t until_window = 0;   // > 0: batch window deadline (0: no window cap)
    int64_t until_ms = 0;       // > 0: monotonic clock deadline in ms (0: no wall-clock cap)
    bool private_only = false;  // true iff state is kept solely for this lease (never normal cache / park / spill / co-read)
    bool handoff_pinned = false; // true while a selected source is mid-handoff (exempt from TTL reap until handoff finishes)

    bool active() const { return token != 0; }
    void clear() { token = 0; until_window = 0; until_ms = 0; private_only = false; handoff_pinned = false; }
    void arm(uint64_t tok, int64_t now_window, int64_t now_ms, bool priv,
             int64_t ttl_windows = kHoldTtlWindows, int64_t ttl_ms = kHoldTtlMs) {
        if (tok == 0) { clear(); return; }
        token = tok;
        until_window = ttl_windows > 0 ? now_window + ttl_windows : 0;
        until_ms = ttl_ms > 0 ? now_ms + ttl_ms : 0;
        private_only = priv;
        handoff_pinned = false;
    }
    void pin_handoff() { if (token != 0) handoff_pinned = true; }
    void unpin_handoff() { handoff_pinned = false; }
    bool expired(int64_t now_window, int64_t now_ms) const {
        if (token == 0) return false;
        if (until_window > 0 && now_window >= until_window) return true;
        if (until_ms > 0 && now_ms >= until_ms) return true;
        return false;
    }
    bool reapable(int64_t now_window, int64_t now_ms) const {
        return active() && !handoff_pinned && expired(now_window, now_ms);
    }
    bool matches(uint64_t use_token, int64_t now_window, int64_t now_ms) const {
        return token != 0 && use_token != 0 && token == use_token && (handoff_pinned || !expired(now_window, now_ms));
    }
};

// Solo GEN / BADM finish upgrade for hold=N:ID.  `total_max_new` is the request's full token budget (`admit_max_new`
// for a BGEN admission whose solo prefill runs with max_new=1, or `max_new` for solo GEN), so BGEN max_new=1 hold=1
// never reports "hold" when nothing remains to generate.  Both "length" and a racing "cancel" at the boundary upgrade
// to "hold"; genuine client cancels immediately send UNHOLD to revoke any minted lease.
inline bool serve_hold_finished(bool hold_on, const char* finish, int64_t produced, int64_t hold_n,
                                int64_t total_max_new) {
    if (!hold_on || finish == nullptr || hold_n <= 0) return false;
    if (std::strcmp(finish, "length") != 0 && std::strcmp(finish, "cancel") != 0) return false;
    return produced >= hold_n && produced < total_max_new;
}

// Batch slot BDONE finish priority: EOS > hold boundary (wins over racing BSTOP) > BSTOP cancel > max_new > context_full.
// When hold is not reached (including all requests without hold=), priority is unchanged from main (EOS > cancel > length).
inline const char* slot_finish_reason(bool eos, bool stop_req, const SlotHold& h, int64_t produced,
                                      int64_t max_new, bool context_full) {
    if (eos) return "stop";
    if (slot_hold_reached(h, produced, max_new)) return "hold";
    if (stop_req) return "cancel";
    if (produced >= max_new) return "length";
    if (context_full) return "length";
    return nullptr;
}

// Unified end-of-pass retention decision separating ordinary cross-request cacheability from a private one-shot hold lease.
// Legacy hold=N:ID without a positive hold_id token (hold_token == 0) never mints a lease under --prompt-cache 0 or ckpt=0.
struct HoldEndDecision {
    bool keep_cache = false;
    bool normal_cache = false;
    bool mint_lease = false;
    bool private_only = false;
};
inline HoldEndDecision serve_live_end_decision(bool prompt_cache_on, bool req_ckpt, bool hold_ended,
                                               uint64_t hold_token, bool live_ready) {
    HoldEndDecision d{};
    if (!live_ready) return d;
    d.normal_cache = prompt_cache_on && req_ckpt;
    d.mint_lease = hold_ended && hold_token != 0;
    d.keep_cache = d.normal_cache || d.mint_lease;
    d.private_only = d.mint_lease && !d.normal_cache;
    return d;
}
inline HoldEndDecision serve_slot_end_decision(bool prompt_cache_on, bool req_ckpt, bool hold_ended,
                                               uint64_t hold_token, bool has_images, bool tainted) {
    HoldEndDecision d{};
    if (tainted || has_images) return d;
    d.normal_cache = prompt_cache_on && req_ckpt;
    d.mint_lease = hold_ended && hold_token != 0;
    d.keep_cache = d.normal_cache || d.mint_lease;
    d.private_only = d.mint_lease && !d.normal_cache;
    return d;
}

// Request opt-out permits only the authenticated continuation of a private hold.
inline bool serve_can_match_prefix(bool cache_prompt, const HoldLease* matched_lease = nullptr) {
    return cache_prompt || (matched_lease != nullptr && matched_lease->active() && matched_lease->private_only);
}

inline bool serve_can_reuse_live(bool prompt_cache_on, bool live_ok, const HoldLease& lease,
                                 uint64_t use_token, int64_t now_window, int64_t now_ms) {
    if (lease.matches(use_token, now_window, now_ms)) return true;
    return prompt_cache_on && live_ok && !lease.private_only;
}
inline bool serve_can_reuse_slot(bool prompt_cache_on, bool active, bool cached, bool tainted,
                                 bool normal_cache, const HoldLease& lease,
                                 uint64_t use_token, int64_t now_window, int64_t now_ms) {
    if (active || !cached || tainted) return false;
    if (lease.matches(use_token, now_window, now_ms)) return true;
    return prompt_cache_on && normal_cache && !lease.private_only;
}

// Re-validation gate before consuming a selected slot source (STRATA_SLOT_READ / copy_from_slot / direct transfer).
// Prevents zero-filled resize or reading from an invalidated/tainted slot.
inline bool serve_slot_handoff_valid(bool tainted, bool cached, int64_t available_len, int64_t want_len) {
    return !tainted && cached && want_len >= 1 && available_len >= want_len;
}

// BYIELD eligibility: never park a ckpt=0 private request into normal_cache, and never overwrite a hold-protected slot.
inline bool serve_can_byield(bool prompt_cache_on, bool req_ckpt, bool slot_valid, bool slot_active,
                             bool slot_hold_protected, bool admit_slot_matches, bool has_imgs,
                             bool remaining_gt_chunk) {
    return prompt_cache_on && req_ckpt && slot_valid && !slot_active && !slot_hold_protected &&
           admit_slot_matches && !has_imgs && remaining_gt_chunk;
}

// BCO follower publication eligibility: never publish a ckpt=0 request or any prompt under --prompt-cache 0 as normal_cache.
inline bool serve_can_bco_publish(bool prompt_cache_on, bool lead_req_ckpt, bool follower_req_ckpt) {
    return prompt_cache_on && lead_req_ckpt && follower_req_ckpt;
}

// Non-PMTP pipeline: true when an interior idle hole in [0, S) holds an active hold lease and must be bypassed via
// compact row selection (batch_launch_selected) rather than padded over or stalling the group.
template<class ActiveFn, class HeldFn>
bool non_pmtp_group_needs_compact(int base, int S, ActiveFn is_active, HeldFn is_held) {
    for (int t = 0; t < S; ++t) {
        const int b = base + t;
        if (!is_active(b) && is_held(b)) return true;
    }
    return false;
}

// #4677: the bound is on by default on every backend; STRATA_SERVE_STOP_BOUND=0 (the variable's value, passed in)
// turns it off.  It only limits which accepted rows enter the cached conversation: the tokens a request emits are the
// same either way.
inline bool serve_stop_bound_on(const char* env_value) {
    return env_value == nullptr || std::strcmp(env_value, "0") != 0;
}

// A window that finishes after the server's STOP has arrived (the client left, a stop string was found, the server ended its
// pass) is dropped whole: no commit, no tokens printed.  The server throws away every token after its STOP (it drains the
// engine to DONE), so nothing a client receives changes; what changes is the state the engine keeps: it ends at the rows
// the client was sent, not a window or two past them, and the next request that continues the conversation resumes from it
// instead of falling back to the newest checkpoint and reading the reply again.  Dropped only when its commit can be left
// undone: not a merged window (its rows are prompt rows), not the request's first window, and not a window whose state the
// one-token path advanced already (Verifier::commit_deferred()).  A request that ends by its cap or EOS
// never reaches this (the stop flag is not set).  STRATA_SERVE_STOP_SKIP=0 turns it off.
inline bool serve_skip_stopped_window(bool enabled, bool stop_seen, bool merged, bool first_window, bool commit_deferred) {
    return enabled && stop_seen && !merged && !first_window && commit_deferred;
}
inline bool serve_stop_skip_on(const char* env_value) {
    return env_value == nullptr || std::strcmp(env_value, "0") != 0;
}
}
