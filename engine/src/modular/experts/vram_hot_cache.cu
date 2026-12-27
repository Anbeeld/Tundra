// SPDX-License-Identifier: MIT
#define SHUNTMOD_EXPERT_KERNELS
#include "shuntmod/experts/vram_hot_cache.cuh"
#include "shuntmod/experts/device_guard.hpp"
#include <cuda_runtime.h>
#include <climits>
#include <mutex>
#include <stdexcept>

namespace shuntmod::experts {
namespace detail {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// One warp per output row. Packed signed products on integer activations keep
// both lanes on the same rounding schedule regardless of residency.
template<Quant T>
__global__ void project_kernel(const uint8_t* weights, std::size_t stride, int rows, int cols,
                               const Act32* x, float weight, float* out) {
    const int row_id = blockIdx.x * 4 + threadIdx.x / 32;
    if (row_id >= rows) return;
    const auto* row = weights + std::size_t(row_id) * stride;
    const int lane = threadIdx.x & 31;
    float result = 0;
    for (int group = lane; group < cols / 16; group += 32) {
        const auto* b = block<T>(row, group);
        const int h = group & (T == Quant::Q8_0 ? 1 : 15);
        const Act32& act = x[group / 2];
        const auto* a = act.q + 16 * (group & 1);
        const auto coeff = affine<T>(b, h);
        int dot = 0, sum = 0;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            uint32_t packed = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                packed |= uint32_t(uint8_t(code<T>(b, h, i + j))) << (8*j);
            int activation;
            memcpy(&activation, a + i, 4);
#if __CUDA_ARCH__ >= 610
            dot = __dp4a(int(packed), activation, dot);
            if constexpr (T == Quant::Q4_K || T == Quant::Q5_K)
                sum = __dp4a(0x01010101, activation, sum);
#else
            for (int j = 0; j < 4; ++j) {
                dot += int8_t(packed >> (8*j)) * a[i + j];
                sum += a[i + j];
            }
#endif
        }
        result += (coeff.scale * dot - coeff.minimum * sum) * act.scale;
    }
    for (int offset = 16; offset; offset >>= 1)
        result += __shfl_down_sync(0xffffffffu, result, offset);
    if (lane == 0) out[row_id] += weight * result;
}

void project_gpu(const uint8_t* blob, Projection op, const Act32* x,
                 float weight, float* out, cudaStream_t stream) {
    const auto stride = op.row_bytes();
    const unsigned blocks = (unsigned(op.rows) + 3) / 4;
    switch (op.type) {
#define LAUNCH(Q) case Quant::Q: project_kernel<Quant::Q><<<blocks,128,0,stream>>>( \
        blob + op.offset, stride, op.rows, op.cols, x, weight, out); break
    LAUNCH(Q3_K); LAUNCH(Q4_K); LAUNCH(Q5_K); LAUNCH(Q6_K);
    LAUNCH(Q8_0); LAUNCH(IQ3_XXS); LAUNCH(IQ3_S); LAUNCH(IQ4_XS);
#undef LAUNCH
    }
    check(cudaGetLastError());
}

__global__ void gate_pack(const float* gate, const float* up, Act32* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return; // all dimensions are multiples of a full warp
    const float g = gate[i];
    const float value = (g / (1.f + expf(-g))) * up[i];
    float peak = fabsf(value);
    for (int step = 16; step; step >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    if (!(i & 31)) out[i/32].scale = peak / 127.f;
    const float inv = peak > 1e-30f ? 127.f / peak : 0.f;
    out[i/32].q[i&31] = int8_t(__float2int_rn(value * inv));
}
void swiglu_gpu(const uint8_t* blob, SwiGLU op, const Act32* x, float weight,
                float* out, float* scratch, cudaStream_t stream) {
    const auto n = std::size_t(op.gate.rows);
    auto* hidden = reinterpret_cast<Act32*>(scratch + 2*n);
    check(cudaMemsetAsync(scratch, 0, 2*n*sizeof(float), stream));
    project_gpu(blob, op.gate, x, 1.f, scratch, stream);
    project_gpu(blob, op.up, x, 1.f, scratch+n, stream);
    gate_pack<<<(n+127)/128,128,0,stream>>>(scratch, scratch+n, hidden, int(n));
    check(cudaGetLastError());
    project_gpu(blob, op.down, hidden, weight, out, stream);
}

__global__ void fuse_kernel(const float* hot, const float* cold, int n, void* out, bool fp16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = hot[i] + (cold ? cold[i] : 0.f);
        if (fp16) static_cast<__half*>(out)[i] = __float2half_rn(v);
        else static_cast<float*>(out)[i] = v;
    }
}
void fuse_gpu(float* hot, const float* cold, int rows, void* out, bool fp16, cudaStream_t stream) {
    fuse_kernel<<<(unsigned(rows)+255)/256,256,0,stream>>>(hot, cold, rows, out, fp16);
    check(cudaGetLastError());
}

__global__ void publish(int* slots, int old_key, int key, int slot) {
    if (old_key != MISS) slots[old_key] = MISS;
    slots[key] = slot;
}
} // namespace detail

using detail::check;
struct VramHotCache::Impl {
    struct Slot {
        int key = MISS;
        bool referenced = false;
        uint64_t batch = 0;
        cudaEvent_t last = nullptr;
    };
    mutable std::mutex mutex;
    int device = -1;
    int layers = 0, experts = 0;
    std::size_t stride = 0, pinned = 0, hand = 0;
    uint64_t batch = 0;
    std::vector<Slot> slots;
    std::vector<int> index;
    uint8_t* base = nullptr;
    int* table = nullptr;
    cudaEvent_t table_fence = nullptr;
    bool failed = false;

    void valid() const {
        if (failed) throw std::runtime_error("expert cache invalid after failed upload");
    }
    int victim() {
        const auto n = slots.size() - pinned;
        for (std::size_t i = 0; i < 2*n; ++i) {
            const auto pos = pinned + hand;
            hand = (hand + 1) % n;
            auto& s = slots[pos];
            if (s.batch == batch) continue;
            if (!s.referenced) return int(pos);
            s.referenced = false;
        }
        return MISS;
    }
    ~Impl() {
        detail::DeviceGuard guard(device);
        if (table_fence) {
            cudaEventSynchronize(table_fence);
            cudaEventDestroy(table_fence);
        }
        for (auto& s : slots) if (s.last) {
            cudaEventSynchronize(s.last);
            cudaEventDestroy(s.last);
        }
        if (table) cudaFree(table);
        if (base) cudaFree(base);
    }
};

VramHotCache::VramHotCache(int layers, int experts, std::size_t stride, const std::vector<int>& hot,
                           std::size_t ring, const Upload& upload) : p_(std::make_unique<Impl>()) {
    auto& p = *p_;
    if (layers <= 0 || experts <= 0 || layers > INT_MAX / experts || !stride ||
        hot.size() > std::size_t(layers * experts) || ring > layers * experts - hot.size() ||
        ring + hot.size() > SIZE_MAX / stride) throw std::invalid_argument("invalid VRAM cache dimensions");
    p.layers = layers;
    check(cudaGetDevice(&p.device));
    p.experts = experts;
    p.stride = stride;
    p.pinned = hot.size();
    p.slots.resize(hot.size() + ring);
    p.index.assign(layers * experts, MISS);
    if (!p.slots.empty()) check(cudaMalloc(&p.base, p.slots.size() * stride));
    check(cudaMalloc(&p.table, p.index.size() * sizeof(int)));
    check(cudaEventCreateWithFlags(&p.table_fence, cudaEventDisableTiming));
    for (std::size_t i = p.pinned; i < p.slots.size(); ++i)
        check(cudaEventCreateWithFlags(&p.slots[i].last, cudaEventDisableTiming));
    cudaStream_t init = nullptr;
    check(cudaStreamCreateWithFlags(&init, cudaStreamNonBlocking));
    try {
        for (std::size_t i = 0; i < hot.size(); ++i) {
            const int k = hot[i];
            if (p.index.at(k) != MISS) throw std::invalid_argument("duplicate pinned expert");
            p.index[k] = int(i);
            p.slots[i].key = k;
            upload(k, p.base + i * stride, init);
        }
        check(cudaMemcpyAsync(p.table, p.index.data(), p.index.size()*sizeof(int), cudaMemcpyHostToDevice, init));
        check(cudaStreamSynchronize(init));
    } catch (...) {
        cudaStreamSynchronize(init);
        cudaStreamDestroy(init);
        throw;
    }
    check(cudaStreamDestroy(init));
}
VramHotCache::~VramHotCache() = default;

void VramHotCache::prefetch_async(int layer, const int* ids, std::size_t count, cudaStream_t stream,
                                  cudaEvent_t ready, const Upload& upload) {
    auto& p = *p_;
    if (unsigned(layer) >= unsigned(p.layers) || (count && !ids)) throw std::invalid_argument("prefetch layer");
    for (std::size_t i = 0; i < count; ++i)
        if (unsigned(ids[i]) >= unsigned(p.experts)) throw std::out_of_range("prefetch expert");
    std::lock_guard lock(p.mutex);
    p.valid();
    ++p.batch;
    // Protect even late hits before the first miss advances the clock.
    for (std::size_t i = 0; i < count; ++i) {
        const int slot = p.index[layer * p.experts + ids[i]];
        if (slot == MISS) continue;
        p.slots[slot].batch = p.batch;
        p.slots[slot].referenced = true;
    }
    check(cudaStreamWaitEvent(stream, p.table_fence, 0));
    try {
        for (std::size_t i = 0; i < count; ++i) {
            const int key = layer * p.experts + ids[i];
            int slot = p.index[key];
            if (slot == MISS) {
                slot = p.victim();
                if (slot == MISS) break; // keep the highest priority predictions
                auto& s = p.slots[slot];
                check(cudaStreamWaitEvent(stream, s.last, 0));
                upload(key, p.base + std::size_t(slot) * p.stride, stream);
                detail::publish<<<1,1,0,stream>>>(p.table, s.key, key, slot);
                check(cudaGetLastError());
                check(cudaEventRecord(s.last, stream));
                if (s.key != MISS) p.index[s.key] = MISS;
                p.index[key] = slot;
                s.key = key;
            }
            p.slots[slot].batch = p.batch;
            p.slots[slot].referenced = true;
        }
        check(cudaEventRecord(p.table_fence, stream));
    } catch (...) {
        p.failed = true;
        cudaStreamSynchronize(stream);
        throw;
    }
    if (ready) check(cudaEventRecord(ready, stream));
}

void VramHotCache::with_device_view(cudaStream_t stream, const std::function<void(DeviceCache)>& enqueue) {
    auto& p = *p_;
    std::lock_guard lock(p.mutex);
    p.valid();
    check(cudaStreamWaitEvent(stream, p.table_fence, 0));
    try {
        enqueue({p.table, p.base, p.stride, p.layers, p.experts});
        check(cudaEventRecord(p.table_fence, stream));
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
}

bool VramHotCache::with_hit(int key, cudaStream_t stream, const std::function<void(const uint8_t*)>& enqueue) {
    auto& p = *p_;
    std::lock_guard lock(p.mutex);
    p.valid();
    const int slot = p.index.at(key);
    if (slot == MISS) return false;
    auto& s = p.slots[slot];
    s.referenced = true;
    if (s.last) check(cudaStreamWaitEvent(stream, s.last, 0));
    try {
        enqueue(p.base + std::size_t(slot) * p.stride);
        if (s.last) check(cudaEventRecord(s.last, stream));
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    return true;
}
int VramHotCache::slot(int key) const {
    std::lock_guard lock(p_->mutex);
    p_->valid();
    return p_->index.at(key);
}
} // namespace shuntmod::experts
