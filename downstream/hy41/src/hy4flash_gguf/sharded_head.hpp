// SPDX-License-Identifier: MIT
#pragma once
#include "strata/hy41/head_screen.hpp"
#include "strata/tp/config.hpp"
#include "strata/tp/sharded_head.hpp"

namespace strata::hy41_flash::own {

class ShardedHead : public tp::ShardedHead {
public:
    static int mode() {
        const char* v = std::getenv("STRATA_HY41_TP_HEAD");
        const int n = v ? std::atoi(v) : int(tp::enabled());
        return n == 1 || n == 2 ? n : 0;
    }
    bool prepare(int ranks, const void* weights, int type, int input, int vocab, void* stream,
                 const void* host_matrix=nullptr) {
        tp::HeadOptions opt;
        opt.host_matrix=host_matrix;
        opt.screen = head_screen_env_mode();
        opt.cap = head_screen_env_cap();
        opt.paired = parse_env_int("STRATA_HY41_PAIRED_SCREEN", 0) != 0;
        opt.stats = head_screen_env_stats();
        return tp::ShardedHead::prepare(ranks, weights, type, input, vocab, stream, opt);
    }
};

}  // namespace strata::hy41_flash::own
