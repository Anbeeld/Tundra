// SPDX-License-Identifier: MIT
#pragma once
#include "strata/tp/head_cert.hpp"
#include <memory>

namespace strata::tp {

// F32 activation rows for F16/BF16 weights. Quantized GGUF weights consume
// signed bytes followed by two 16-byte aligned float arrays (scale and
// scaled sum per 32 values). Activations and logits must be 16-byte aligned.
constexpr bool head_float_input(int type) { return type == 30 || type == 1; }
constexpr size_t head_input_bytes(int type, int width) {
    return head_float_input(type) ? size_t(width) * 4 : width + 2 * ((size_t(width)/8 + 15) & ~size_t(15));
}
bool head_supported(int type);
void head_product(int type, const void* weights, const void* input, float* logits,
                  int width, int vocab, int rows, void* stream);

struct HeadOptions {
    HeadScreenMode screen = HeadScreenMode::Off;
    int cap = 2048;
    bool paired = false;
    bool stats = false;
    // Optional contiguous host matrix, consumed only during preparation.
    // With this source only rank zero's own rows need a primary GPU copy.
    const void* host_matrix = nullptr;
    // Logical rank order, copied at prepare time. Null selects visible ordinals.
    const int* devices = nullptr;
};

// The caller establishes peer access and owns the rank-zero weight image
// (complete unless host_matrix is supplied). Prepare outside capture, then
// joins, the supplied rank-zero stream. Serialize invocations on this head.
class ShardedHead {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    static constexpr int kMaxRows = 16;
    static constexpr int kRanked = 65;
    ShardedHead();
    ~ShardedHead();
    bool ready() const { return bool(impl); }
    bool prepare(int ranks, const void* weights, int type, int input, int vocab,
                 void* stream, HeadOptions options = {});
    // candidates=0 returns all logits. For 1..65, return at least the exact
    // top K with finite sentinels elsewhere. Real nonfinite scores propagate.
    void run(const void* input, float* logits, int rows, int candidates, void* stream);
};
}  // namespace strata::tp
