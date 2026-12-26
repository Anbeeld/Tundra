// SPDX-License-Identifier: MIT
#pragma once
#include "peer_prompt.hpp"
#include <cstdlib>
#include <cstdint>

namespace strata::hy41_flash {
struct MlaPerQuery;
struct KvCache;
namespace peer {

// 1 = prompt, 2 = decode/verify, 3 = both. Add 4 to shard QB and RoPE,
// 8 to publish the union of selected linear keys during verification.
// Add 16 to cache verifier prefixes on peers with enough memory, or
// 32 to synchronize resident graph stages through posted step words.
// Add 64 for position-sharded linear KV and a softmax reduction at decode.
// Add 128 to evaluate SWA gate and WO with local head slices.
// Add 256 for position-parallel prompt DSA with a head-wise LSE exchange.
// Add 512 to omit peer-only matrices from the primary four-rank arena.
// Add 1024 to overlap the narrow shared expert with the verifier team.
// Add 2048 for one packed route per step and parallel receiver copies.
// Add 4096 to force sharded prompt execution of the narrow shared expert.
// Add 8192 to assign complete routed experts to contiguous rank ranges.
// Add 16384 to return shared and routed verifier rows together.
// Add 32768 for tiled batched GEMM on the sliding prompt window.
// Add 65536 for an eight-query ring sweep in the Q8 verifier.
// Add 131072 to receive WO inputs directly on the projection streams.
// Add 262144 for prompt tensor-core absorption and value products.
// Add 524288 to expand prompt window keys and values once per tile.
// Add 1048576 to relay prompt queries and sliding KV stripes.
// Add 2097152 to gather remote prompt heads in half precision.
// Add 4194304 to merge verifier position partials on the VB owners.
// Add 8388608 for one verifier DMA packet per receiver, including the shared input.
// Add 16777216 to receive the SWA gate input alongside query projection.
// Add 33554432 to post routed rows before the joined shared projection.
// Add 67108864 to populate decode stripes on first use of each selected row.
inline int attention_mode() {
    static const int mode = [] {
        const char* ep = peer::rank_env();
        const char* v = std::getenv("STRATA_HY4_FLASH_EP_HEADS");
        if (strata::tp::enabled()) {
            constexpr int resident = 8|32|64|128|512|1024|2048;
            const int defaults = strata::tp::world_size()==4 ? resident : 40;
            return (v ? std::atoi(v) : defaults) | 7;
        }
        return ep && std::atoi(ep) > 1 && v ? std::atoi(v) : 0;
    }();
    return mode;
}

inline bool sequence_parallel() {
    static const bool enabled = [] {
        const char* flag = std::getenv("STRATA_HY4_EP_SEQ_PAR");
        return flag && std::atoi(flag) == 1;
    }();
    return enabled;
}

struct SequenceShape {
    int block, heads, rows, stride, ring, window, max_sel;
    int qt, kt, vt, gate_type, wo_type;
    int qa_type = -1, kva_type = -1;
};

struct SequenceInput {
    int block, rows, base, qa_type, kva_type;
    const uint16_t* hidden;
    const void *qa, *kva;
    const float *qn, *kn;
    const int32_t* positions;
    float eps, rope_base;
    KvCache* cache;
    float* residual;
    void* quantized;
};

struct SequenceOutput {
    const uint16_t* hidden;
    const void *gate, *wo;
    int gate_type, wo_type;
    float* result;
    bool prepared = false;
    // Optional ungated full-width rows for device parity diagnostics.
    float* raw = nullptr;
};

struct AttentionTile {
    int block, heads, rows, n_kv, stride, window, ring;
    const float *query, *rope, *sinks;
    const void *kb, *vb, *lat, *pe;
    int kt, vt;
    const int32_t *pos, *kv_pos, *length, *sel;
    int n_sel, max_sel;
    bool linear, slots;
    const MlaPerQuery* pq;
    float* result;
    // Exclusive end of the Q8 prefix (or sliding ring) on every peer in this
    // layer of this superchunk. No reuse across calls or graph replays.
    int resident_rows = 0;
    // Optional 1024-wide normalized latent and the global QB matrix.
    const void* qb = nullptr;
    const void* latent = nullptr;
    int qt = 0;
    float rope_base = 0;
    // Host position is valid only for uncaptured contiguous prompt tiles.
    int prompt_base = -1;
    const void *hidden = nullptr, *gate = nullptr;
    float* output = nullptr;
    bool* projected = nullptr;
};

} // namespace peer
} // namespace strata::hy41_flash
