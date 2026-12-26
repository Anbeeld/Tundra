// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>

namespace strata::tp {
// A linear layer stores [outputs, inputs]. Column parallelism splits outputs,
// row parallelism splits inputs. Both use element coordinates.
enum class Axis { ColumnParallel, RowParallel };
struct Slice { size_t first, count; };
Slice split(size_t elements, int rank, int ranks, size_t alignment = 1);
// A rank owns [weight.first, weight.first+weight.count) out of total
// capacity units. Vary phase over [0,total) once per expert group to
// distribute indivisible blocks with exact totals across all the groups.
Slice weighted_split(size_t elements, size_t alignment, Slice weight, size_t total, size_t phase);
size_t row_bytes(int type, size_t cols);
size_t copy_shard(void* dst, size_t capacity, const void* src, int type,
                  size_t rows, size_t cols, Axis axis, Slice slice);
} // namespace strata::tp
