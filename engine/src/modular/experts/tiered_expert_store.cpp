// SPDX-License-Identifier: MIT
#include "shuntmod/experts/tiered_expert_store.hpp"
#include "shuntmod/experts/device_guard.hpp"
#include "shuntmod/core/execution_config.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace shuntmod::experts {
using core::OffloadTier;
using detail::check;
namespace {
struct Workspace {
    cudaEvent_t done = nullptr;
    float* gpu = nullptr;
    float* cpu = nullptr;
    std::size_t capacity = 0;
    std::size_t extra = 0;
    ~Workspace() {
        if (done) {
            cudaEventSynchronize(done);
            cudaEventDestroy(done);
        }
        if (gpu) cudaFree(gpu);
        if (cpu) cudaFreeHost(cpu);
    }
    void prepare(std::size_t rows, bool hybrid, std::size_t scratch, cudaStream_t stream) {
        if (!done) check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        if (rows > capacity || scratch > extra) {
            rows = std::max(rows, capacity);
            scratch = std::max(scratch, extra);
            check(cudaEventSynchronize(done));
            if (gpu) check(cudaFree(gpu));
            gpu = nullptr;
            if (cpu) check(cudaFreeHost(cpu));
            cpu = nullptr;
            capacity = 0;
            check(cudaMalloc(&gpu, rows * sizeof(float) * (hybrid ? 2 : 1) + scratch));
            if (hybrid) check(cudaMallocHost(&cpu, rows * sizeof(float)));
            capacity = rows;
            extra = scratch;
        }
        check(cudaStreamWaitEvent(stream, done, 0));
    }
};

struct Pinned {
    uint8_t* data = nullptr;
    ~Pinned() { if (data) cudaFreeHost(data); }
};
} // namespace

struct TieredExpertStore::Impl {
    int device = -1;
    int layers, experts;
    ExpertProfile profile;
    std::vector<ExpertSource> sources;
    Pinned pool;
    std::unique_ptr<RamCpuLane> cpu;
    std::unique_ptr<VramHotCache> cache;
    std::mutex compute;
    Workspace work[2];
    unsigned next = 0;

    int key(int layer, int expert) const {
        if (unsigned(layer) >= unsigned(layers) || unsigned(expert) >= unsigned(experts))
            throw std::out_of_range("expert key");
        return layer * experts + expert;
    }
    void upload(int k, void* dst, cudaStream_t stream) const {
        const auto& s = sources[k];
        if (s.file) s.file->upload_async(s.offset, s.bytes, dst, stream);
        else check(cudaMemcpyAsync(dst, s.host, s.bytes, cudaMemcpyHostToDevice, stream));
    }
    Impl(const core::ExecutionConfig& cfg, int nl, int ne, std::vector<ExpertSource> src, std::size_t reserve)
        : layers(nl), experts(ne), profile(nl, ne, cfg.expert_profile_path), sources(std::move(src)) {
        check(cudaGetDevice(&device));
        const auto n = sources.size();
        if (n != std::size_t(nl) * ne) throw std::invalid_argument("missing expert sources");
        std::size_t stride = 0;
        std::unordered_map<std::string, std::size_t> capacities;
        for (const auto& s : sources) {
            if (!s.bytes || s.bytes > SIZE_MAX - 255 ||
                int(s.host != nullptr) + int(bool(s.file)) + int(!s.file_path.empty()) != 1)
                throw std::invalid_argument("expected one backing per expert");
            stride = std::max(stride, (s.bytes + 255) & ~std::size_t(255));
            if (!s.file_path.empty()) {
                auto& cap = capacities[s.file_path];
                cap = std::max(cap, s.bytes);
            }
        }
        std::unordered_map<std::string, std::shared_ptr<NvmeDirectStream>> files;
        for (auto& s : sources) {
            if (!s.file_path.empty()) {
                auto& reader = files[s.file_path];
                if (!reader) reader = std::make_shared<NvmeDirectStream>(
                    s.file_path, capacities.at(s.file_path), cfg.nvme_direct_io);
                s.file = reader;
            }
            if (s.file && (s.offset > s.file->size() || s.bytes > s.file->size() - s.offset))
                throw std::out_of_range("expert outside backing file");
        }
        std::size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total));
        const auto table_bytes = n * sizeof(int);
        const auto fit = free > reserve && free - reserve > table_bytes
            ? std::min(n, (free - reserve - table_bytes) / stride) : 0;
        std::size_t hot = n, ring = 0;
        if (cfg.offload_tier == OffloadTier::VRAM) {
            if (fit < n) throw std::runtime_error("VRAM-only experts do not fit; select RAM or NVMe");
        } else {
            ring = cfg.vram_live_ring_slots;
            hot = cfg.vram_hot_slots;
            if (ring > fit || hot > fit - ring) throw std::runtime_error("requested expert slots do not fit");
            if (!hot) {
                hot = fit - ring;
                if (profile.suggested_slots()) hot = std::min(hot, profile.suggested_slots());
            }
            if (!ring && hot < n) {
                const auto target = std::min<std::size_t>(64, std::max<std::size_t>(1, fit / 16));
                if (!cfg.vram_hot_slots && hot == fit && fit > 1) hot -= target;
                ring = std::min(target, fit - hot);
            }
        }
        const auto& rank = profile.ranked();
        std::size_t pool_bytes = 0;
        for (auto i = hot; i < n; ++i) {
            const auto& s = sources[rank[i]];
            if (s.file && cfg.offload_tier != OffloadTier::NVMe)
                throw std::invalid_argument("cold disk experts require NVMe offload");
            if (s.file || s.borrow_pinned) continue;
            const auto aligned = (s.bytes + 63) & ~std::size_t(63);
            if (aligned > SIZE_MAX - pool_bytes) throw std::overflow_error("pinned expert pool");
            pool_bytes += aligned;
        }
        if (pool_bytes) {
            check(cudaHostAlloc(&pool.data, pool_bytes, cudaHostAllocPortable));
            auto* dest = pool.data;
            for (auto i = hot; i < n; ++i) {
                auto& s = sources[rank[i]];
                if (s.file || s.borrow_pinned) continue;
                std::memcpy(dest, s.host, s.bytes);
                s.host = dest;
                dest += (s.bytes + 63) & ~std::size_t(63);
            }
        }
        if (hot < n) cpu = std::make_unique<RamCpuLane>(cfg.cpu_lane_threads);
        cache = std::make_unique<VramHotCache>(nl, ne, stride, std::vector<int>(rank.begin(), rank.begin()+hot),
            ring, [this](int k, void* dst, cudaStream_t stream) { upload(k, dst, stream); });
    }
};

TieredExpertStore::TieredExpertStore(const core::ExecutionConfig& cfg, int layers, int experts,
                                     std::vector<ExpertSource> sources, std::size_t reserve)
    : p_(std::make_unique<Impl>(cfg, layers, experts, std::move(sources), reserve)) {}
TieredExpertStore::~TieredExpertStore() {
    detail::DeviceGuard guard(p_->device);
    p_.reset();
}
void TieredExpertStore::prefetch_async(int layer, const int* ids, std::size_t count,
                                       cudaStream_t stream, cudaEvent_t ready) {
    p_->cache->prefetch_async(layer, ids, count, stream, ready,
        [this](int k, void* dst, cudaStream_t st) { p_->upload(k, dst, st); });
}
void TieredExpertStore::with_device_view(cudaStream_t stream, const std::function<void(DeviceCache)>& fn) {
    p_->cache->with_device_view(stream, fn);
}
int TieredExpertStore::slot(int layer, int expert) const { return p_->cache->slot(p_->key(layer, expert)); }
const char* TieredExpertStore::cpu_isa() const noexcept { return p_->cpu ? p_->cpu->isa() : "off"; }
void TieredExpertStore::save_recorded_heat(const std::string& path) const { p_->profile.save_recorded_heat(path); }

std::size_t TieredExpertStore::project(int layer, const Route* routes, std::size_t count, Projection op,
                                       const Act32* host_x, const Act32* device_x, void* out,
                                       cudaStream_t stream, bool fp16) {
    return execute(layer, routes, count, op, nullptr, host_x, device_x, out, stream, fp16);
}

std::size_t TieredExpertStore::swiglu(int layer, const Route* routes, std::size_t count, SwiGLU op,
                                      const Act32* host_x, const Act32* device_x, void* out,
                                      cudaStream_t stream, bool fp16) {
    return execute(layer, routes, count, op.down, &op, host_x, device_x, out, stream, fp16);
}

std::size_t TieredExpertStore::execute(int layer, const Route* routes, std::size_t count, Projection op,
                                       const SwiGLU* ffn, const Act32* host_x, const Act32* device_x,
                                       void* out, cudaStream_t stream, bool fp16) {
    auto& p = *p_;
    if (!count || !routes || !device_x || !out || (p.cpu && !host_x))
        throw std::invalid_argument("missing projection input");
    const auto end = ffn ? ffn->end() : op.end();
    for (std::size_t i = 0; i < count; ++i)
        if (end > p.sources[p.key(layer, routes[i].expert)].bytes) throw std::out_of_range("expert projection");

    std::lock_guard lock(p.compute);
    auto& w = p.work[p.next++ & 1];
    const auto bytes = std::size_t(op.rows) * sizeof(float);
    const bool direct = !p.cpu && !fp16 && !ffn;
    const auto scratch = ffn ? op.cols * (2*sizeof(float)) + (op.cols/32) * sizeof(Act32) : 0;
    if (!direct) w.prepare(op.rows, bool(p.cpu), scratch, stream);
    auto* hot = direct ? static_cast<float*>(out) : w.gpu;
    std::vector<Route> misses;
    try {
        check(cudaMemsetAsync(hot, 0, bytes, stream));
        for (std::size_t i = 0; i < count; ++i) {
            const auto route = routes[i];
            const int key = p.key(layer, route.expert);
            p.profile.observe(key);
            if (!p.cache->with_hit(key, stream, [&](const uint8_t* blob) {
                    if (ffn) detail::swiglu_gpu(blob, *ffn, device_x, route.weight, hot,
                                                w.gpu + w.capacity * (p.cpu ? 2 : 1), stream);
                    else detail::project_gpu(blob, op, device_x, route.weight, hot, stream);
                })) misses.push_back(route);
        }
        float* cold = nullptr;
        if (!misses.empty()) {
            // Wait for this staging buffer's previous use, never the GPU
            // hits just enqueued. Disk leases last through the worker join.
            check(cudaEventSynchronize(w.done));
            std::fill_n(w.cpu, op.rows, 0.f);
            for (const auto& route : misses) {
                const auto& s = p.sources[p.key(layer, route.expert)];
                if (ffn) {
                    const auto range = s.file ? s.file->read(s.offset, end) : nullptr;
                    p.cpu->accumulate(range ? range.get() : s.host, *ffn, host_x, route.weight, w.cpu);
                } else if (s.file) {
                    auto range = s.file->read(s.offset + op.offset, end - op.offset);
                    p.cpu->accumulate(range.get(), Projection{op.type, op.cols, op.rows}, host_x, route.weight, w.cpu);
                } else p.cpu->accumulate(s.host, op, host_x, route.weight, w.cpu);
            }
            cold = w.gpu + w.capacity;
            check(cudaMemcpyAsync(cold, w.cpu, bytes, cudaMemcpyHostToDevice, stream));
        }
        if (!direct) {
            detail::fuse_gpu(hot, cold, op.rows, out, fp16, stream);
            check(cudaEventRecord(w.done, stream));
        }
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    return misses.size();
}
} // namespace shuntmod::experts
