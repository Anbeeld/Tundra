// SPDX-License-Identifier: MIT
#pragma once
#include "strata/tp/split_kv.hpp"

namespace shuntmod::parallel {
using strata::tp::PositionShard;
using strata::tp::gather_window;
using strata::tp::update_position_shard;
using strata::tp::kv_stripes;
using strata::tp::pack_softmax;
using strata::tp::exchange_softmax;
using strata::tp::merge_softmax;
} // namespace shuntmod::parallel
