// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace strata::tp {

// A window shares one prefix and appends a causal suffix. The prefix is
// either a list of physical positions with -1 padding, or the dense range
// [0, positions[0]). Gather each row once into a local, linear image.
// Sparse slots are [rows][count+rows]. Live positions are device inputs.
cudaError_t gather_window(const void* latent, const void* rotary, int latent_bytes, int rotary_bytes,
                          int capacity, const int* positions, int rows, const int* prefix, int count,
                          void* local_latent, void* local_rotary, int* slots, cudaStream_t stream);

// Absolute position p belongs to rank p % ranks at offset p / ranks.
// The source is a linear prefix. The cache and its cursor live across
// graph replays. Zero all stripes when changing sessions or prefixes.
constexpr int kv_stripes = 32;
struct PositionShard {
    int rank, ranks, capacity;
    int latent_bytes, rotary_bytes;
    void *latent, *rotary;
    int* cursors; // [kv_stripes], first row to refresh in each stripe
    bool metadata_only=false; // rank already owns a strided view of the source
    // A contiguous prompt can supply a known committed frontier instead of
    // device cursors. The caller owns this prefix until the next layer.
    int committed=-1;
    // An optional rank-local bitmap of ceil(capacity/32) words. A sparse
    // decode fills only selected committed rows. Never share it between
    // caches. Zero the cursor stripes on a session change as usual.
    unsigned* present=nullptr;
};

// Update the visible slice through positions[rows-1] inclusive. The preceding
// speculative suffix is reread even on a partial commit. Metadata and row
// indices are generated locally, preserving the order of sparse selections.
cudaError_t update_position_shard(PositionShard dst, const void* latent, const void* rotary,
                                  const int* positions, int rows, const int* selected, int count,
                                  int* local_lengths, int* local_selected, cudaStream_t stream);

// Input is [head * rows + row][split][width] and [head * rows + row][split][2]
// (maximum, denominator). A rank's packet stores all unnormalised vectors,
// then all pairs. Empty splits have denominator zero and need no vector read.
cudaError_t pack_softmax(const float* parts, const float* stats, int splits, int width,
                         int queries, float* packet, cudaStream_t stream);
// A source rank computed every head on its position stripe. Send each
// contiguous group of heads to the rank that owns its value projection.
// On every destination the inbox is [source][local packet]. Join all
// source streams before consuming any inbox.
cudaError_t exchange_softmax(const float* values, const float* stats, int source,
                             int ranks, int width, int queries, float* const* inbox,
                             cudaStream_t stream);
// Merge consecutive rank packets into [row][head][width]. Count each
// attention sink once, including when some or all ranks contribute no keys.
cudaError_t merge_softmax(const float* packets, int ranks, int width, int heads, int rows,
                          const float* sinks, float* output, cudaStream_t stream);

} // namespace strata::tp
