// SPDX-License-Identifier: MIT
#include "shuntmod/gpu_plugins/control_bank_gpu.hpp"
#include "shuntmod/experts/device_guard.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace shuntmod::gpu_plugins {
namespace {
template<class T>
__global__ void steer(T* dst, const float* direction, int width, int rows, size_t stride) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float add = direction[col];
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        T& x = dst[size_t(r) * stride + col];
        x = T(float(x) + add);
    }
}

// Additive steering never needs a reduction. Explicit ablation banks use
// one CTA per full residual row and round only the final result to T.
template<class T>
__global__ void project_and_add(T* dst, const float* slab, int width, int rank, size_t stride) {
    __shared__ float dots[64], partial[16];
    T* row = dst + blockIdx.x * stride;
    int tid = threadIdx.x;
    const float* scales = slab + width;
    const float* basis = scales + rank;
    for (int b = 0; b < rank; ++b) {
        float sum = 0;
        for (int j = tid; j < width; j += blockDim.x)
            sum = fmaf(float(row[j]), basis[b * width + j], sum);
        // Match the residual path's two-level warp tree. A serial fold of
        // the warp sums can cross a BF16 rounding boundary before RMSNorm.
        for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
        if (tid % 32 == 0) partial[tid / 32] = sum;
        __syncthreads();
        if (tid < 32) {
            float dot = tid < 16 ? partial[tid] : 0.f;
            for (int d = 16; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
            if (!tid) dots[b] = dot * scales[b];
        }
        __syncthreads();
    }
    for (int j = tid; j < width; j += blockDim.x) {
        float x = float(row[j]);
        for (int b = 0; b < rank; ++b) x = fmaf(-dots[b], basis[b * width + j], x);
        row[j] = T(x + slab[j]);
    }
}

plugins::ControlBank compose(const std::vector<core::ControlVecSpec>& specs, int layers, int dim) {
    plugins::ControlBank bank(layers, dim);
    for (const auto& spec : specs) {
        plugins::ModuleManifest manifest;
        auto status = plugins::inspect_gguf_file(spec.path, manifest);
        if (!status) throw std::invalid_argument(status.message);
        plugins::ControlVector cv;
        std::string error;
        if (!plugins::load_control_vector_range(spec.path, manifest, spec.layer_begin, spec.layer_end, cv, &error) ||
            !bank.add(std::move(cv), spec.scale, spec.layer_begin, spec.layer_end, &error))
            throw std::invalid_argument(error);
    }
    return bank;
}

// Twice-modified Gram-Schmidt on load. Dot products use the global basis,
// so never silently project against an independent local TP fragment.
void append_basis(std::vector<float>& data, const plugins::ControlBank& bank, int l, int rank, int dim) {
    for (int i = 0; i < rank; ++i) data.push_back(bank.projection(l, i).scale);
    std::vector<double> basis(size_t(rank) * dim);
    for (int i = 0; i < rank; ++i) {
        auto x = basis.data() + size_t(i) * dim;
        std::copy_n(bank.projection(l, i).direction, dim, x);
        double original = 0;
        for (int j = 0; j < dim; ++j) original += x[j] * x[j];
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < i; ++k) {
                auto v = basis.data() + size_t(k) * dim;
                double dot = 0;
                for (int j = 0; j < dim; ++j) dot += x[j] * v[j];
                for (int j = 0; j < dim; ++j) x[j] -= dot * v[j];
            }
        }
        double norm = 0;
        for (int j = 0; j < dim; ++j) norm += x[j] * x[j];
        if (!std::isfinite(norm) || !(norm > original * 1e-12))
            throw std::invalid_argument("cvec: zero or dependent ablation direction");
        norm = std::sqrt(norm);
        const double inv = 1 / norm;
        for (int j = 0; j < dim; ++j)
            data.push_back(float(x[j] = rank == 1 ? x[j] * inv : x[j] / norm));
    }
}
} // namespace

ControlBankGPU::ControlBankGPU(const std::vector<core::ControlVecSpec>& specs, int layers,
                               int dim, int offset, int width)
    : ControlBankGPU(compose(specs, layers, dim), offset, width) {}

ControlBankGPU::ControlBankGPU(const plugins::ControlBank& bank, int offset, int width)
    : width_(width ? width : bank.hidden_dim()) {
    int dim = bank.hidden_dim();
    if (width_ <= 0 || offset < 0 || offset > dim - width_ || dim > (1 << 20))
        throw std::invalid_argument("cvec: invalid TP interval");
    slots_.assign(bank.layer_count(), {0, -1});
    std::vector<float> data;
    for (int l = 0; l < bank.layer_count(); ++l) {
        auto row = bank.additive_row(l);
        int rank = bank.projection_count(l);
        if (rank > 64 || (rank && width_ != dim))
            throw std::invalid_argument("cvec: ablation requires replicated residuals and rank <= 64");
        if (!rank && (!row || std::all_of(row + offset, row + offset + width_,
                                          [](float x) { return x == 0; }))) continue;
        slots_[l] = {data.size(), rank};
        if (row) data.insert(data.end(), row + offset, row + offset + width_);
        else data.resize(data.size() + width_);
        if (rank) append_basis(data, bank, l, rank, width_);
    }
    upload(data);
}

void ControlBankGPU::upload(const std::vector<float>& data) {
    if (data.empty()) return;
    size_t bytes = data.size() * sizeof(float);
    if (auto e = cudaGetDevice(&device_)) throw std::runtime_error(cudaGetErrorString(e));
    if (auto e = cudaMalloc(&slab_, bytes)) throw std::runtime_error(cudaGetErrorString(e));
    if (auto e = cudaMemcpy(slab_, data.data(), bytes, cudaMemcpyHostToDevice)) {
        cudaFree(slab_);
        throw std::runtime_error(cudaGetErrorString(e));
    }
}

ControlBankGPU::~ControlBankGPU() {
    experts::detail::DeviceGuard guard(device_);
    if (slab_) cudaFree(slab_);
}
bool ControlBankGPU::covers(int layer) const noexcept {
    return layer >= 0 && size_t(layer) < slots_.size() && slots_[layer].rank >= 0;
}

plugins::LayerSet ControlBankGPU::layers() const noexcept {
    plugins::LayerSet set;
    for (int i = 0; i < int(slots_.size()); ++i) if (covers(i)) set.set(i);
    return set;
}

void ControlBankGPU::on_layer_residual(int layer, void* x, int rows, int dim, int dtype, void* stream) {
    if (dim != width_) throw std::invalid_argument("cvec: wrong residual width");
    if (auto e = apply(layer, x, HiddenType(dtype), rows, dim, static_cast<cudaStream_t>(stream)))
        throw std::runtime_error(cudaGetErrorString(e));
}

cudaError_t ControlBankGPU::apply(int layer, void* hidden, HiddenType type, int rows,
                                  size_t stride, cudaStream_t s) const {
    if (!covers(layer) || !rows) return cudaSuccess;
    if (!hidden || rows < 0 || stride < size_t(width_) || stride > SIZE_MAX / rows / 4)
        return cudaErrorInvalidValue;
    dim3 grid((width_ + 255) / 256, std::min(rows, 65535));
    auto slot = slots_[layer];
    const float* d = slab_ + slot.offset;
    auto launch = [&](auto* x) {
        if (slot.rank) project_and_add<<<rows, 512, 0, s>>>(x, d, width_, slot.rank, stride);
        else steer<<<grid, 256, 0, s>>>(x, d, width_, rows, stride);
    };
    switch (type) {
    case HiddenType::FP32:
        launch(static_cast<float*>(hidden));
        break;
    case HiddenType::FP16:
        launch(static_cast<__half*>(hidden));
        break;
    case HiddenType::BF16:
        launch(static_cast<__nv_bfloat16*>(hidden));
        break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
} // namespace shuntmod::gpu_plugins
