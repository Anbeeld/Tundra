// SPDX-License-Identifier: MIT
#pragma once
#include "strata/tp/shard_loader.hpp"
#include "strata/tp/superblock_prefill.hpp"

namespace shuntmod::parallel {
using strata::tp::Axis;
using strata::tp::Slice;
using strata::tp::copy_shard;
using strata::tp::row_bytes;
using strata::tp::split;
using strata::tp::weighted_split;
using strata::tp::SuperblockPrefill;

struct ShardPlan {
    Axis axis;
    Slice slice;
    size_t bytes;
    static ShardPlan make(int type, size_t rows, size_t cols, Axis axis, int rank, int ranks);
};
} // namespace shuntmod::parallel
