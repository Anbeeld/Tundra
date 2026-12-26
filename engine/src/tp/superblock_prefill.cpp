// SPDX-License-Identifier: MIT
#include "strata/tp/superblock_prefill.hpp"
#include <algorithm>
#include <stdexcept>

namespace strata::tp {

// Spread a short remainder across the tiles of this block. A caller can
// repeat the plan with a shorter final block without a scalar tail.
static int balanced_width(int rows, int width, int minimum) {
    width = std::min(width, rows);
    if (rows % width && rows % width < minimum) {
        const int count = 1 + (rows - 1) / width;
        width = 1 + (rows - 1) / count;
    }
    const int tail = rows % width;
    return width >= minimum && (!tail || tail >= minimum) ? width : 0;
}

SuperblockPrefill SuperblockPrefill::plan(int tokens, int limit, int tile, int minimum,
                                         std::size_t capacity, Price price, void* context) {
    if (minimum <= 0 || limit < minimum || tile < minimum || tokens < minimum || !price)
        return {};
    // Prefer wider logical blocks to fewer tiles. A smaller tile can keep
    // one weight transfer per expert even when the scratch peak is large.
    for (int rows = std::min(tokens, limit); rows >= minimum; ) {
        const int tail = tokens % rows;
        if (!tail || tail >= minimum) {
            for (int width = std::min(tile, rows); width >= minimum;
                 width = width == minimum ? 0 : std::max(minimum, width / 2)) {
                const int actual = balanced_width(rows, width, minimum);
                if (!actual) continue;
                auto bytes = price(rows, actual, context);
                if (!bytes || bytes > capacity) continue;
                // The last sweep may have fewer rows in which to reuse
                // activation storage for attention scratch.
                if (tail) {
                    const int last = balanced_width(tail, actual, minimum);
                    if (!last) continue;
                    const auto final_bytes = price(tail, last, context);
                    if (!final_bytes || final_bytes > capacity) continue;
                    bytes = std::max(bytes, final_bytes);
                }
                return {rows, actual, bytes};
            }
        }
        if (rows == minimum) break;
        if (tail && tail < minimum) {
            const int blocks = tokens / rows;
            rows = (tokens - minimum) / blocks;
        } else {
            rows = std::max(minimum, (rows - 1) / tile * tile);
        }
    }
    return {};
}

std::size_t SuperblockPrefill::resident_bytes(std::size_t capacity) const {
    if (loan_bytes > capacity) throw std::length_error("prompt loan exceeds expert arena");
    return capacity - loan_bytes;
}

} // namespace strata::tp
