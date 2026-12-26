// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>

namespace strata::tp {

// One weight sweep covers logical_rows. Only tile_rows of attention scratch
// are live. The adapter prices persistent activations and per-tile scratch.
struct SuperblockPrefill {
    int logical_rows = 0;
    int tile_rows = 0;
    std::size_t loan_bytes = 0;
    using Price = std::size_t (*)(int rows, int tile, void* context);
    static SuperblockPrefill plan(int tokens, int limit, int tile, int minimum,
                                  std::size_t capacity, Price price, void* context);
    // A synchronized prompt borrows the high end of the expert arena.
    // Returning it to decode is the same operation with loan_bytes = 0.
    std::size_t resident_bytes(std::size_t capacity) const;
};

} // namespace strata::tp
