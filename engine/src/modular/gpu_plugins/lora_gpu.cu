// SPDX-License-Identifier: MIT
#include "tundra/gpu_plugins/lora_gpu.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace tundra::gpu_plugins {

namespace {

__device__ __forceinline__ float to_f32(float v) noexcept { return v; }
__device__ __forceinline__ float to_f32(__half v) noexcept { return __half2float(v); }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) noexcept { return __bfloat162float(v); }

// Step 1: tmp[t * rank + k] = sum_{i = 0}^{n_in - 1} float(x[t * x_ld + i]) * float(a[k * n_in + i])
// Grid: (rank, chunk_tok), Block: 128 (4 warps). Zero local arrays, zero stack frame.
template <typename ActT, typename WeightT>
__global__ void lora_project_a_kernel(const ActT* __restrict__ x,
                                      int64_t x_ld,
                                      const WeightT* __restrict__ a,
                                      float* __restrict__ tmp,
                                      int n_in,
                                      int rank) {
    __shared__ float warp_sums[4];
    const int k = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const ActT* x_row = x + static_cast<std::size_t>(t) * static_cast<std::size_t>(x_ld);
    const WeightT* a_row = a + static_cast<std::size_t>(k) * static_cast<std::size_t>(n_in);

    float sum = 0.0f;
    for (int i = tid; i < n_in; i += 128) {
        sum = fmaf(to_f32(x_row[i]), to_f32(a_row[i]), sum);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if ((tid & 31) == 0) {
        warp_sums[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        tmp[static_cast<std::size_t>(t) * static_cast<std::size_t>(rank) + static_cast<std::size_t>(k)] =
            (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
    }
}

// Step 2: y[t * y_ld + o] += scale * sum_{k = 0}^{rank - 1} float(b[o * rank + k]) * tmp[t * rank + k]
// Grid: ((n_out + 127) / 128, chunk_tok), Block: 128. Stages token t's rank vector in 1 KiB shared memory.
template <typename WeightT>
__global__ void lora_project_b_add_kernel(const float* __restrict__ tmp,
                                          const WeightT* __restrict__ b,
                                          float* __restrict__ y,
                                          int64_t y_ld,
                                          int n_out,
                                          int rank,
                                          float scale) {
    __shared__ float s_tmp[core::kMaxLoraRank];
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float* tmp_row = tmp + static_cast<std::size_t>(t) * static_cast<std::size_t>(rank);
    for (int k = tid; k < rank; k += 128) {
        s_tmp[k] = tmp_row[k];
    }
    __syncthreads();

    const int o = static_cast<int>(blockIdx.x) * 128 + tid;
    if (o < n_out) {
        const WeightT* b_row = b + static_cast<std::size_t>(o) * static_cast<std::size_t>(rank);
        float sum = 0.0f;
        for (int k = 0; k < rank; ++k) {
            sum = fmaf(to_f32(b_row[k]), s_tmp[k], sum);
        }
        float* dst = y + static_cast<std::size_t>(t) * static_cast<std::size_t>(y_ld) + static_cast<std::size_t>(o);
        *dst = fmaf(scale, sum, *dst);
    }
}

__global__ void lora_gdn_ab_epilogue_kernel(const float* __restrict__ alpha,
                                            const float* __restrict__ beta,
                                            const float* __restrict__ dt,
                                            const float* __restrict__ ssm_a,
                                            float* __restrict__ gate_out,
                                            float* __restrict__ beta_out,
                                            int hv,
                                            int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                        static_cast<int64_t>(threadIdx.x);
    if (idx >= total) return;
    const int h = static_cast<int>(idx % static_cast<int64_t>(hv));
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(__expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + __expf(-b));
}

template <typename ActT>
void launch_project_a(const ActT* x,
                      int64_t x_ld,
                      const void* a_ptr,
                      core::LoraDType a_type,
                      float* tmp,
                      int n_in,
                      int rank,
                      int nt,
                      cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned>(rank), static_cast<unsigned>(nt));
    switch (a_type) {
        case core::LoraDType::F32:
            lora_project_a_kernel<<<grid, 128, 0, stream>>>(
                x, x_ld, static_cast<const float*>(a_ptr), tmp, n_in, rank);
            break;
        case core::LoraDType::F16:
            lora_project_a_kernel<<<grid, 128, 0, stream>>>(
                x, x_ld, static_cast<const __half*>(a_ptr), tmp, n_in, rank);
            break;
        case core::LoraDType::BF16:
            lora_project_a_kernel<<<grid, 128, 0, stream>>>(
                x, x_ld, static_cast<const __nv_bfloat16*>(a_ptr), tmp, n_in, rank);
            break;
    }
}

void launch_project_b_add(const float* tmp,
                          const void* b_ptr,
                          core::LoraDType b_type,
                          float* y,
                          int64_t y_ld,
                          int n_out,
                          int rank,
                          float scale,
                          int nt,
                          cudaStream_t stream) noexcept {
    const dim3 grid(static_cast<unsigned>((n_out + 127) / 128), static_cast<unsigned>(nt));
    switch (b_type) {
        case core::LoraDType::F32:
            lora_project_b_add_kernel<<<grid, 128, 0, stream>>>(
                tmp, static_cast<const float*>(b_ptr), y, y_ld, n_out, rank, scale);
            break;
        case core::LoraDType::F16:
            lora_project_b_add_kernel<<<grid, 128, 0, stream>>>(
                tmp, static_cast<const __half*>(b_ptr), y, y_ld, n_out, rank, scale);
            break;
        case core::LoraDType::BF16:
            lora_project_b_add_kernel<<<grid, 128, 0, stream>>>(
                tmp, static_cast<const __nv_bfloat16*>(b_ptr), y, y_ld, n_out, rank, scale);
            break;
    }
}

std::size_t align16(std::size_t n) noexcept {
    return (n + 15u) & ~std::size_t{15u};
}

} // namespace

LoraBankGPU::~LoraBankGPU() {
    clear();
}

void LoraBankGPU::clear() noexcept {
    if (num_devices_ > 0) {
        int prev_dev = -1;
        const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        for (int dev = 0; dev < kLoraMaxDevices; ++dev) {
            DeviceImage& img = devices_[static_cast<std::size_t>(dev)];
            if (!img.ready && img.slab == nullptr && img.tmp[0] == nullptr && img.tmp[1] == nullptr) {
                continue;
            }
            (void)cudaSetDevice(dev);
            if (img.slab != nullptr) (void)cudaFree(img.slab);
            if (img.tmp[0] != nullptr) (void)cudaFree(img.tmp[0]);
            if (img.tmp[1] != nullptr) (void)cudaFree(img.tmp[1]);
            img = DeviceImage{};
        }
        if (had_prev && prev_dev >= 0) {
            (void)cudaSetDevice(prev_dev);
        }
    }

    active_ = false;
    any_gdn_ab_ = false;
    model_layers_ = 0;
    max_rank_ = 0;
    digest_ = 0;
    head_mask_ = 0;
    layer_masks_.clear();
    slot_ranges_.clear();
    entries_.clear();
    host_slab_.clear();
    primary_device_ = -1;
    num_devices_ = 0;
}

bool LoraBankGPU::init(const std::vector<core::LoraAdapterData>& adapters,
                       int32_t model_layers,
                       std::string& err) {
    clear();
    if (model_layers <= 0) {
        err = "LoraBankGPU::init: invalid model_layers";
        return false;
    }
    model_layers_ = model_layers;
    layer_masks_.assign(static_cast<std::size_t>(model_layers), 0u);
    const std::size_t total_slots = static_cast<std::size_t>(model_layers + 1) * core::kLoraTargetCount;
    slot_ranges_.assign(total_slots, SlotRange{0u, 0u});

    if (adapters.empty()) {
        return true;
    }

    struct StagedPair {
        const core::LoraPairData* pair = nullptr;
        float eff_scale = 0.0f;
    };
    std::vector<std::vector<StagedPair>> per_slot(total_slots);
    std::size_t slab_bytes = 0;
    uint64_t combined_digest = 14695981039346656037ULL;

    for (const core::LoraAdapterData& adapter : adapters) {
        if (!std::isfinite(adapter.user_scale) || !std::isfinite(adapter.alpha)) {
            err = adapter.path + ": non-finite LoRA adapter scalar";
            clear();
            return false;
        }
        if (adapter.user_scale == 0.0f) continue;
        bool adapter_has_effective_pair = false;
        for (const core::LoraPairData& pair : adapter.pairs) {
            const uint32_t target_u = static_cast<uint32_t>(pair.target);
            if (pair.layer < -1 || pair.layer >= model_layers || target_u >= core::kLoraTargetCount) {
                err = adapter.path + ": LoRA pair '" + pair.base_name + "' layer or target out of bounds";
                clear();
                return false;
            }
            if (pair.layer < 0 && pair.target != core::LoraTarget::LmHead) {
                err = adapter.path + ": non-head LoRA target on layer -1 ('" + pair.base_name + "')";
                clear();
                return false;
            }
            if (pair.n_in <= 0 || pair.n_out <= 0 || pair.rank <= 0 || pair.rank > core::kMaxLoraRank) {
                err = adapter.path + ": invalid dimensions or rank on LoRA pair '" + pair.base_name + "'";
                clear();
                return false;
            }
            const std::size_t a_elem = core::lora_dtype_bytes(pair.a_type);
            const std::size_t b_elem = core::lora_dtype_bytes(pair.b_type);
            const uint64_t want_a_bytes =
                static_cast<uint64_t>(pair.n_in) * static_cast<uint64_t>(pair.rank) * static_cast<uint64_t>(a_elem);
            const uint64_t want_b_bytes =
                static_cast<uint64_t>(pair.n_out) * static_cast<uint64_t>(pair.rank) * static_cast<uint64_t>(b_elem);
            if (a_elem == 0u || b_elem == 0u ||
                static_cast<uint64_t>(pair.a_bytes.size()) != want_a_bytes ||
                static_cast<uint64_t>(pair.b_bytes.size()) != want_b_bytes) {
                err = adapter.path + ": payload byte size mismatch on LoRA pair '" + pair.base_name + "'";
                clear();
                return false;
            }
            const float eff_scale = adapter.pair_effective_scale(pair);
            if (!std::isfinite(eff_scale)) {
                err = adapter.path + ": non-finite effective LoRA scale on '" + pair.base_name + "'";
                clear();
                return false;
            }
            if (eff_scale == 0.0f) continue;
            // Filter out pairs where A or B is identically zero before populating layer/head masks,
            // so a zero-delta adapter never alters fused kernel selection or floating-point reduction order.
            if (core::is_lora_payload_all_zero(pair.a_bytes, pair.a_type) ||
                core::is_lora_payload_all_zero(pair.b_bytes, pair.b_type)) {
                continue;
            }

            const std::size_t sidx = slot_index(pair.layer, pair.target);
            per_slot[sidx].push_back(StagedPair{&pair, eff_scale});
            slab_bytes = align16(slab_bytes) + align16(pair.a_bytes.size()) + align16(pair.b_bytes.size());
            max_rank_ = (std::max)(max_rank_, pair.rank);
            adapter_has_effective_pair = true;
        }
        if (adapter_has_effective_pair) {
            combined_digest ^= adapter.digest + 0x9e3779b97f4a7c15ULL + (combined_digest << 6) + (combined_digest >> 2);
        }
    }

    if (max_rank_ <= 0 || slab_bytes == 0u) {
        // Every adapter had scale == 0 (pure no-op with zero VRAM overhead).
        return true;
    }

    host_slab_.assign(slab_bytes, 0u);
    std::size_t cursor = 0;
    for (std::size_t sidx = 0; sidx < total_slots; ++sidx) {
        const auto& bucket = per_slot[sidx];
        if (bucket.empty()) continue;
        slot_ranges_[sidx].begin = static_cast<uint32_t>(entries_.size());
        slot_ranges_[sidx].count = static_cast<uint32_t>(bucket.size());
        for (const StagedPair& sp : bucket) {
            const core::LoraPairData& p = *sp.pair;
            cursor = align16(cursor);
            const std::size_t a_off = cursor;
            std::memcpy(host_slab_.data() + a_off, p.a_bytes.data(), p.a_bytes.size());
            cursor = align16(cursor + p.a_bytes.size());
            const std::size_t b_off = cursor;
            std::memcpy(host_slab_.data() + b_off, p.b_bytes.data(), p.b_bytes.size());
            cursor = align16(cursor + p.b_bytes.size());

            PairEntry entry;
            entry.n_in = p.n_in;
            entry.n_out = p.n_out;
            entry.rank = p.rank;
            entry.a_type = p.a_type;
            entry.b_type = p.b_type;
            entry.scale = sp.eff_scale;
            entry.a_offset = a_off;
            entry.b_offset = b_off;
            entries_.push_back(entry);

            const uint32_t bit = uint32_t{1} << static_cast<uint32_t>(p.target);
            if (p.layer < 0) {
                head_mask_ |= bit;
            } else {
                layer_masks_[static_cast<std::size_t>(p.layer)] |= bit;
                if (p.target == core::LoraTarget::GdnSsmAlpha || p.target == core::LoraTarget::GdnSsmBeta) {
                    any_gdn_ab_ = true;
                }
            }
        }
    }

    active_ = true;
    digest_ = combined_digest;
    if (!replicate_to_current_device(err)) {
        clear();
        return false;
    }
    return true;
}

bool LoraBankGPU::replicate_to_current_device(std::string& err) {
    if (!active_) return true;
    int dev = -1;
    cudaError_t ce = cudaGetDevice(&dev);
    if (ce != cudaSuccess || dev < 0 || dev >= kLoraMaxDevices) {
        err = std::string("LoraBankGPU: invalid CUDA device: ") + cudaGetErrorString(ce);
        return false;
    }
    DeviceImage& img = devices_[static_cast<std::size_t>(dev)];
    if (img.ready) return true;

    const std::size_t tmp_bytes =
        static_cast<std::size_t>(kLoraChunkTok) * static_cast<std::size_t>(max_rank_) * sizeof(float);

    ce = cudaMalloc(reinterpret_cast<void**>(&img.slab), host_slab_.size());
    if (ce != cudaSuccess) {
        err = std::string("LoraBankGPU: cudaMalloc slab failed: ") + cudaGetErrorString(ce);
        img.slab = nullptr;
        return false;
    }
    ce = cudaMemcpy(img.slab, host_slab_.data(), host_slab_.size(), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        (void)cudaFree(img.slab);
        img.slab = nullptr;
        err = std::string("LoraBankGPU: cudaMemcpy slab failed: ") + cudaGetErrorString(ce);
        return false;
    }
    for (int lane = 0; lane < 2; ++lane) {
        ce = cudaMalloc(reinterpret_cast<void**>(&img.tmp[lane]), tmp_bytes);
        if (ce != cudaSuccess) {
            if (lane == 1 && img.tmp[0] != nullptr) (void)cudaFree(img.tmp[0]);
            (void)cudaFree(img.slab);
            img = DeviceImage{};
            err = std::string("LoraBankGPU: cudaMalloc scratch failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }

    img.ready = true;
    if (num_devices_ == 0) primary_device_ = dev;
    ++num_devices_;
    return true;
}

cudaError_t LoraBankGPU::apply_typed(int32_t layer,
                                     core::LoraTarget target,
                                     const void* x,
                                     core::LoraDType x_type,
                                     int64_t x_ld,
                                     float* y,
                                     int64_t y_ld,
                                     int n_tok,
                                     cudaStream_t stream,
                                     LoraStreamLane lane) const noexcept {
    if (!has(layer, target) || n_tok <= 0) return cudaSuccess;
    if (x == nullptr || y == nullptr || x_ld <= 0 || y_ld <= 0) return cudaErrorInvalidValue;

    int dev = -1;
    if (const cudaError_t ce = cudaGetDevice(&dev); ce != cudaSuccess) return ce;
    if (dev < 0 || dev >= kLoraMaxDevices) return cudaErrorInvalidDevice;
    const DeviceImage& img = devices_[static_cast<std::size_t>(dev)];
    if (!img.ready) return cudaErrorInitializationError;

    const int lane_idx = (lane == LoraStreamLane::SharedAux) ? 1 : 0;
    float* tmp = img.tmp[lane_idx];
    const SlotRange range = slot_ranges_[slot_index(layer, target)];
    const std::size_t x_elem_bytes = core::lora_dtype_bytes(x_type);
    if (x_elem_bytes == 0u) return cudaErrorInvalidValue;

    const uint64_t n_tok_u64 = static_cast<uint64_t>(n_tok);
    const uint64_t x_ld_u64 = static_cast<uint64_t>(x_ld);
    const uint64_t y_ld_u64 = static_cast<uint64_t>(y_ld);
    if (x_ld_u64 > (std::numeric_limits<std::size_t>::max)() / x_elem_bytes ||
        n_tok_u64 > (std::numeric_limits<std::size_t>::max)() / (x_ld_u64 * x_elem_bytes) ||
        y_ld_u64 > (std::numeric_limits<std::size_t>::max)() / sizeof(float) ||
        n_tok_u64 > (std::numeric_limits<std::size_t>::max)() / (y_ld_u64 * sizeof(float))) {
        return cudaErrorInvalidValue;
    }

    for (uint32_t idx = 0; idx < range.count; ++idx) {
        const PairEntry& pe = entries_[range.begin + idx];
        if (x_ld < pe.n_in || y_ld < pe.n_out) return cudaErrorInvalidValue;
        const void* a_ptr = img.slab + pe.a_offset;
        const void* b_ptr = img.slab + pe.b_offset;

        for (int64_t t0 = 0; t0 < static_cast<int64_t>(n_tok); t0 += static_cast<int64_t>(kLoraChunkTok)) {
            const int nt = static_cast<int>(
                (std::min)(static_cast<int64_t>(kLoraChunkTok), static_cast<int64_t>(n_tok) - t0));
            const auto* xp_bytes = static_cast<const uint8_t*>(x) +
                                   static_cast<std::size_t>(t0) * static_cast<std::size_t>(x_ld) * x_elem_bytes;
            float* yp = y + static_cast<std::size_t>(t0) * static_cast<std::size_t>(y_ld);

            switch (x_type) {
                case core::LoraDType::F32:
                    launch_project_a(reinterpret_cast<const float*>(xp_bytes),
                                     x_ld, a_ptr, pe.a_type, tmp, pe.n_in, pe.rank, nt, stream);
                    break;
                case core::LoraDType::F16:
                    launch_project_a(reinterpret_cast<const __half*>(xp_bytes),
                                     x_ld, a_ptr, pe.a_type, tmp, pe.n_in, pe.rank, nt, stream);
                    break;
                case core::LoraDType::BF16:
                    launch_project_a(reinterpret_cast<const __nv_bfloat16*>(xp_bytes),
                                     x_ld, a_ptr, pe.a_type, tmp, pe.n_in, pe.rank, nt, stream);
                    break;
            }
            if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) return ce;
            launch_project_b_add(tmp, b_ptr, pe.b_type, yp, y_ld, pe.n_out, pe.rank, pe.scale, nt, stream);
            if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) return ce;
        }
    }
    return cudaSuccess;
}

cudaError_t LoraBankGPU::apply_f32(int32_t layer,
                                   core::LoraTarget target,
                                   const float* x,
                                   int64_t x_ld,
                                   float* y,
                                   int64_t y_ld,
                                   int n_tok,
                                   cudaStream_t stream,
                                   LoraStreamLane lane) const noexcept {
    return apply_typed(layer, target, x, core::LoraDType::F32, x_ld, y, y_ld, n_tok, stream, lane);
}

cudaError_t LoraBankGPU::apply_f16(int32_t layer,
                                   core::LoraTarget target,
                                   const void* x_f16,
                                   int64_t x_ld,
                                   float* y,
                                   int64_t y_ld,
                                   int n_tok,
                                   cudaStream_t stream,
                                   LoraStreamLane lane) const noexcept {
    return apply_typed(layer, target, x_f16, core::LoraDType::F16, x_ld, y, y_ld, n_tok, stream, lane);
}

cudaError_t LoraBankGPU::apply_bf16(int32_t layer,
                                    core::LoraTarget target,
                                    const void* x_bf16,
                                    int64_t x_ld,
                                    float* y,
                                    int64_t y_ld,
                                    int n_tok,
                                    cudaStream_t stream,
                                    LoraStreamLane lane) const noexcept {
    return apply_typed(layer, target, x_bf16, core::LoraDType::BF16, x_ld, y, y_ld, n_tok, stream, lane);
}

cudaError_t LoraBankGPU::gdn_ab_epilogue(const float* alpha,
                                         const float* beta,
                                         const float* dt,
                                         const float* ssm_a,
                                         float* gate_out,
                                         float* beta_out,
                                         int hv,
                                         int n_tok,
                                         cudaStream_t stream) noexcept {
    if (n_tok <= 0 || hv <= 0) return cudaSuccess;
    if (!alpha || !beta || !dt || !ssm_a || !gate_out || !beta_out) return cudaErrorInvalidValue;
    const int64_t total = static_cast<int64_t>(n_tok) * static_cast<int64_t>(hv);
    const uint64_t blocks = (static_cast<uint64_t>(total) + 127ULL) / 128ULL;
    if (blocks == 0ULL || blocks > 0x7fffffffULL) return cudaErrorInvalidConfiguration;
    lora_gdn_ab_epilogue_kernel<<<static_cast<unsigned>(blocks), 128, 0, stream>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, total);
    return cudaGetLastError();
}

LoraBankGPU& global_lora_bank() noexcept {
    static LoraBankGPU bank;
    return bank;
}

} // namespace tundra::gpu_plugins
