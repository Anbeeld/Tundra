// SPDX-License-Identifier: MIT
#pragma once
#include "strata/core/kv_ext_runtime.hpp"

namespace strata::core {
// Only pending rows can be rejected. Their storage becomes unreachable
// immediately and is overwritten before the next query can name it.
inline bool kv_ext_rollback(QsaExtState& s, int64_t rejected) {
    if (rejected < 0 || rejected > s.end - s.committed_tokens) return false;
    s.end -= rejected;
    s.ring_head = s.end % s.ring_cap;
    return true;
}
template<class Session>
bool kv_ext_accept(Session& session, int64_t start, int proposed, int keep, void* stream, std::string& err) {
    if (!qsa_ext_config.is_extended_kv()) return true;
    for (int j=0;j<session.qsa_alloc;++j) {
        auto* s=session.qsa_states[session.qsa_ord0+j].ext.get();
        if (!s) continue;
        if (s->committed_tokens!=start || start+proposed>s->capacity || keep<0 || keep>proposed) {
            err="extended KV commit outside active window";
            return false;
        }
        s->end=start+proposed;
        if (!kv_ext_rollback(*s,proposed-keep) || !kv_ext_commit(*s,s->end,stream)) {
            err="extended KV commit failed";
            return false;
        }
    }
    return true;
}
inline void kv_ext_reset(QsaExtState& s) {
    s.committed_groups = s.committed_tokens = s.end = s.ring_head = 0;
}
}
