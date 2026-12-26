// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/parallel/shard_plan.hpp"
#include "shuntmod/parallel/sharded_head.hpp"
#include "strata/tp/comm.hpp"
#include "strata/tp/hybrid_moe.hpp"
#include <array>
#include <memory>

namespace shuntmod::core { struct ExecutionConfig; }
namespace shuntmod::parallel {
using strata::tp::Graph;
using strata::tp::ColdLane;
using strata::tp::HybridCache;
using strata::tp::HybridSplit;

// Logical ranks, not physical CUDA ordinals. A grid is [expert][tensor].
// With more than four grid cells the two phases reuse the same devices.
struct RankGroup {
    int size;
    std::array<int,4> rank;
};

class Topology {
    int tp_, ep_, world_;
    std::array<int,4> devices_{};
public:
    explicit Topology(const core::ExecutionConfig&);
    int size() const noexcept { return world_; }
    int device(int rank) const;
    RankGroup tp_group(int rank = 0) const;
    RankGroup ep_group(int rank = 0) const;
};

enum class Algorithm { Direct, Butterfly };
class ExpertDispatcher;
struct ExpertConfig;

// Single host submitter. Each call forks from and rejoins the first rank's
// stream. Order inputs and consume outputs there, including in a CUDA graph.
// Buffers are in group order. Do not overlap calls sharing ranks on unrelated
// streams. Keep the engine and prepared resources alive through the last replay.
class ParallelismEngine {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit ParallelismEngine(const core::ExecutionConfig&, size_t max_reduce_elements = 131072);
    ~ParallelismEngine();
    ParallelismEngine(const ParallelismEngine&) = delete;
    ParallelismEngine& operator=(const ParallelismEngine&) = delete;
    const Topology& topology() const noexcept;
    cudaStream_t stream(int rank = 0) const;
    void all_reduce(RankGroup, float* const* buffers, size_t elements,
                    Algorithm algorithm = Algorithm::Butterfly);
    // Each rank's own shard starts at group_index * shard_bytes.
    void all_gather(RankGroup, void* const* buffers, size_t shard_bytes,
                    Algorithm algorithm = Algorithm::Butterfly);
    void relay_prefill(RankGroup, void* const* packets, size_t bytes);
    std::unique_ptr<ShardedHead> prepare_head(RankGroup, const void* weights, int type,
                                             int width, int vocab, HeadOptions = {});
    std::unique_ptr<ExpertDispatcher> prepare_experts(RankGroup, const ExpertConfig&);
};
} // namespace shuntmod::parallel
