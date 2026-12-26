// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/parallel/parallel_engine.hpp"
#include <cstdint>
#include <vector>

namespace strata::mgpu { struct Placement; }
namespace strata::comm::uniep { struct Placement; }
namespace shuntmod::experts { class TieredExpertStore; }

namespace shuntmod::parallel {
namespace detail { struct Channels; }

// rank indexes the EP group (not CUDA ordinals); -1 selects the CPU lane.
// local is the rank-local weight slot, independent of the global expert ID.
struct ExpertLocation { int rank, local; };
using ExpertMap = std::vector<ExpertLocation>;
ExpertMap expert_map(const strata::mgpu::Placement&, int layer, int experts);
ExpertMap expert_map(const strata::mgpu::Placement&, int layer, int experts, RankGroup group);
ExpertMap expert_map(const strata::comm::uniep::Placement&);
ExpertMap expert_map(const int* owners, const int* local_slots, int experts);

// Snapshot one TieredExpertStore per rank before graph preparation. A cold
// expert uses the CPU lane; replicated hot experts prefer the first owner.
// Rebuild the map before changing residency. No dependency on store internals.
template<class Store>
ExpertMap resident_expert_map(Store* const* stores, int ranks, int layer, int experts) {
    if (!stores || (ranks!=1 && ranks!=2 && ranks!=4) || layer<0 || experts<=0)
        throw std::invalid_argument("invalid expert store group");
    for (int r=0; r<ranks; ++r) if (!stores[r]) throw std::invalid_argument("missing expert store");
    ExpertMap map;
    map.reserve(experts);
    for (int e=0; e<experts; ++e) {
        ExpertLocation owner{-1,e};
        for (int r=0; r<ranks; ++r) {
            const int local=stores[r]->slot(layer,e);
            if (local>=0) { owner={r,local}; break; }
        }
        map.push_back(owner);
    }
    return map;
}

struct Q8Block { int8_t codes[32]; float scale; };
static_assert(sizeof(Q8Block)==36);
struct ExpertRoute { int token, slot, expert, local; };
struct ExpertBatch {
    int rank, tokens, top_k, width;
    const Q8Block* packets;     // [token][width/32], one copy per active token
    const int* count;           // device scalar; use up to tokens*top_k CTAs
    const ExpertRoute* routes;  // [count] local work in arbitrary arrival order
    float* slots;               // [token*top_k + slot][width], unweighted FP32
};

struct CpuBatch {
    int tokens, top_k, width;
    const float* input;         // pinned, original FP32 rows
    const int32_t* ids;         // only CPU slots, all other IDs are -1
    float* slots;               // same fixed-slot layout as ExpertBatch
};
struct ExpertConfig {
    int max_tokens, top_k, width;
    ExpertMap owners;
    // Enqueue local kernels on the supplied device/stream. They must write
    // one unweighted output per route. The CPU callback runs on replay in
    // parallel with these kernels and must not call CUDA or throw.
    using Execute = void (*)(void*, const ExpertBatch&, cudaStream_t);
    using Cpu = void (*)(void*, experts::TieredExpertStore*, const CpuBatch&) noexcept;
    Execute execute = nullptr;
    void* context = nullptr;
    Cpu cpu = nullptr;
    experts::TieredExpertStore* store = nullptr;
};

class ExpertDispatcher {
    friend class ParallelismEngine;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    ExpertDispatcher(const detail::Channels&, const ExpertConfig&);
public:
    ~ExpertDispatcher();
    // Inputs and output live on group rank zero. Negative IDs are padding.
    // Replays may change every ID, weight and activation. Only shape and
    // addresses are captured. A malformed positive ID sets device_error()
    // and produces NaN for that token instead of reading stale slot data.
    void run(const float* input, const int32_t* ids, const float* weights, int tokens, float* output);
    const unsigned* device_error() const noexcept;
};
} // namespace shuntmod::parallel
