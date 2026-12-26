// SPDX-License-Identifier: MIT
#pragma once

#include "shuntmod/experts/expert_profile.hpp"
#include "shuntmod/experts/nvme_direct_stream.hpp"
#include "shuntmod/experts/vram_hot_cache.cuh"

namespace shuntmod::core { struct ExecutionConfig; }

namespace shuntmod::experts {

struct ExpertSource {
    std::size_t bytes;
    const std::uint8_t* host = nullptr;
    // Borrow immutable pinned memory for the lifetime of the store instead
    // of copying it into the store's pinned pool.
    bool borrow_pinned = false;
    std::shared_ptr<NvmeDirectStream> file;
    std::uint64_t offset = 0;
    // Alternative to a pre-opened file. The store shares one reader per
    // path and takes the direct-I/O policy from ExecutionConfig.
    std::string file_path;
};

struct Route { int expert; float weight; };

class TieredExpertStore {
public:
    // Sources are in layer-major order. Each blob may contain independent
    // gate, up and down planes, or opaque adapter-specific data.
    TieredExpertStore(const core::ExecutionConfig&, int layers, int experts,
                      std::vector<ExpertSource> sources, std::size_t reserve_bytes = 256u << 20);
    ~TieredExpertStore();
    // ids are host-readable and consumed before return. ready is optional.
    // A ready event orders DMA but does not pin a victim: use with_device_view
    // for arbitrary device lookups, or project() for automatic miss handling.
    void prefetch_async(int layer, const int* expert_ids, std::size_t count,
                        cudaStream_t prefetch_stream, cudaEvent_t ready_event = nullptr);
    void with_device_view(cudaStream_t stream, const std::function<void(DeviceCache)>& enqueue);
    int slot(int layer, int expert) const;
    const char* cpu_isa() const noexcept;
    // Weighted sum of routed projections. Host and device inputs represent
    // the same Act32 vector (host can be null in VRAM-only mode). Returns
    // the number of CPU misses; output is stream-ordered FP32 or binary16.
    std::size_t project(int layer, const Route* routes, std::size_t count, Projection op,
                        const Act32* host_x, const Act32* device_x, void* device_out,
                        cudaStream_t stream, bool fp16 = false);
    // Full expert: down(quantize32(silu(gate(x)) * up(x))). Gating and
    // activation packing happen on the same tier as the three projections.
    std::size_t swiglu(int layer, const Route* routes, std::size_t count, SwiGLU op,
                       const Act32* host_x, const Act32* device_x, void* device_out,
                       cudaStream_t stream, bool fp16 = false);
    void save_recorded_heat(const std::string& out_path) const;
private:
    std::size_t execute(int layer, const Route* routes, std::size_t count, Projection op,
                        const SwiGLU* ffn, const Act32* host_x, const Act32* device_x,
                        void* device_out, cudaStream_t stream, bool fp16);
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace shuntmod::experts
