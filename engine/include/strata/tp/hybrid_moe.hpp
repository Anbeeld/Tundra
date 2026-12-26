// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::tp {

// Two ranks share every hot expert. Budgets count whole-expert equivalents
// excluding the live reserve. Both projections use the same block boundary.
struct HybridSplit {
    int first, second, hot;
    static HybridSplit fit(int intermediate, int alignment, int experts, int left, int right);
    int width(int rank) const { return rank == 0 ? first : second; }
};

struct Promotion {
    int expert = -1, slot = -1, evicted = -1;
};

// One per layer. The same immutable slot map and live-slot decisions apply
// to every rank. Cold slot j is encoded as -1-j for prompt staging.
class HybridCache {
public:
    HybridCache(const uint64_t* counts, int experts, int hot, int live);
    const std::vector<int32_t>& slots() const { return slots_; }
    void observe(const int32_t* ids, int count);
    // A completed forward pass publishes the live map. Negative means
    // absent. The caller copies the chosen slot to every rank before reuse.
    Promotion choose(const int32_t* map, int prediction = -1) const;
private:
    int hot_, live_;
    std::vector<int32_t> slots_;
    std::vector<float> heat_;
};

// CPU expert callbacks run while the GPU shards execute. A group reads its
// weights once for all matching token positions. Entries index flattened
// [tokens, top_k] routes. Row callbacks must not throw or use CUDA.
struct ColdGroup {
    int expert, count;
    const int* entries;
};
class ColdLane {
public:
    using Rows = void (*)(void*, const ColdGroup&, int begin, int end) noexcept;
    ColdLane(int workers, int experts, int top_k, int max_tokens);
    ~ColdLane();
    std::string placement() const;
    // Called on the scheduler thread after the input fence. A null live map
    // means the immutable map is authoritative. No per-step allocation.
    int route(const int32_t* ids, int tokens, const int32_t* slots, const int32_t* live);
    const uint32_t* masks() const;
    // Fold only cold positions in router order. Keep FP32 through the
    // device merge so moving an expert does not add a rounding to half.
    void reduce(int channels, const float* parts, const float* weights, float* result) const;
    // The gate/up phase produces quantized intermediate rows. The pool
    // barrier makes those rows visible to all down-projection tasks.
    void compute(int intermediate, int output, int alignment, Rows gate_up, Rows down, void* ctx);
private:
    struct Impl;
    std::unique_ptr<Impl> p;
};

} // namespace strata::tp
