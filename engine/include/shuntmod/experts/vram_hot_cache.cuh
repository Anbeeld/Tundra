// SPDX-License-Identifier: MIT
#pragma once

#include "shuntmod/experts/ram_cpu_lane.hpp"
#include <cuda_runtime_api.h>
#include <functional>
#include <vector>

namespace shuntmod::experts {

inline constexpr int MISS = -1;

struct DeviceCache {
    const int* slots;
    const std::uint8_t* base;
    std::size_t stride;
    int layers, experts;
#ifdef __CUDACC__
    __device__ __forceinline__ int lookup(int layer, int expert) const {
        return unsigned(layer) < unsigned(layers) && unsigned(expert) < unsigned(experts)
            ? slots[layer * experts + expert] : MISS;
    }
    __device__ __forceinline__ const std::uint8_t* address(int slot) const {
        return slot == MISS ? nullptr : base + std::size_t(slot) * stride;
    }
#endif
};

// Host callbacks enqueue work on the supplied stream before returning. They
// must not call back into this cache. The raw device view never escapes a
// fenced submission. One cache per CUDA device; bind it on every host thread.
class VramHotCache {
public:
    using Upload = std::function<void(int key, void* device, cudaStream_t)>;
    VramHotCache(int layers, int experts, std::size_t stride, const std::vector<int>& hot,
                 std::size_t ring, const Upload& upload);
    ~VramHotCache();
    void prefetch_async(int layer, const int* ids, std::size_t count, cudaStream_t stream,
                        cudaEvent_t ready, const Upload& upload);
    void with_device_view(cudaStream_t stream, const std::function<void(DeviceCache)>& enqueue);
    // Fences only this slot. Other live slots can be filled during compute.
    bool with_hit(int key, cudaStream_t stream, const std::function<void(const std::uint8_t*)>& enqueue);
    int slot(int key) const;
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

namespace detail {
void check(cudaError_t status);
void project_gpu(const std::uint8_t* blob, Projection op, const Act32* x,
                 float weight, float* out, cudaStream_t stream);
void swiglu_gpu(const std::uint8_t* blob, SwiGLU op, const Act32* x, float weight,
                float* out, float* scratch, cudaStream_t stream);
void fuse_gpu(float* hot, const float* cold, int rows, void* out, bool fp16, cudaStream_t stream);
} // namespace detail

} // namespace shuntmod::experts
