// SPDX-License-Identifier: MIT
#include "shuntmod/gpu_plugins/expert_predictor_gpu.hpp"
#include "shuntmod/experts/tiered_expert_store.hpp"
#include "shuntmod/experts/device_guard.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace shuntmod::gpu_plugins {
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Tensor {
    const uint8_t* data = nullptr;
    int format = 0;
    __device__ __forceinline__ float get(size_t i) const {
        if (format == 0) return reinterpret_cast<const float*>(data)[i];
        if (format == 1) return __half2float(reinterpret_cast<const __half*>(data)[i]);
        if (format == 30) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(data)[i]);
        const uint8_t* block = data + (i / 32) * 34;
        return __half2float(*reinterpret_cast<const __half*>(block)) *
               reinterpret_cast<const int8_t*>(block + 2)[i % 32];
    }
};
struct Head {
    Tensor w1, b1, w2, b2;
    int rank = 0;
};
enum class Activation { Linear, Silu, Relu };

__global__ void project(Tensor x, Tensor weights, Tensor bias, float* y, int in, int out,
                        Activation activation) {
    int lane = threadIdx.x % 32, row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= out) return;
    float acc = 0;
    for (int j = lane; j < in; j += 32)
        acc = fmaf(weights.get(size_t(row) * in + j), x.get(j), acc);
    #pragma unroll
    for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(0xffffffff, acc, d);
    if (!lane) {
        if (bias.data) acc += bias.get(row);
        if (activation == Activation::Silu) acc /= 1.f + expf(-acc);
        if (activation == Activation::Relu) acc = fmaxf(acc, 0.f);
        y[row] = acc;
    }
}

__global__ void best_experts(float* scores, int n, int k, int* ids) {
    int lane = threadIdx.x;
    for (int i = 0; i < k; ++i) {
        float best = -CUDART_INF_F;
        int id = n;
        for (int j = lane; j < n; j += 32) {
            float v = scores[j];
            if (v > best) { best = v; id = j; }
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_down_sync(0xffffffff, best, d);
            int candidate = __shfl_down_sync(0xffffffff, id, d);
            if (other > best || (other == best && candidate < id)) {
                best = other;
                id = candidate;
            }
        }
        if (!lane) {
            ids[i] = id < n ? id : -1;
            if (id < n) scores[id] = -CUDART_INF_F;
        }
        __syncwarp();
    }
}

struct Job {
    int device = -1;
    void* snapshot = nullptr;
    int* ids = nullptr;
    int layer = -1;
    cudaEvent_t copied = nullptr, predicted = nullptr;
    void allocate(const PredictorShape& shape) {
        check(cudaGetDevice(&device));
        check(cudaMalloc(&snapshot, size_t(shape.hidden) * sizeof(float)));
        check(cudaMallocHost(&ids, size_t(shape.top_k) * sizeof(int)));
        check(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&predicted, cudaEventDisableTiming | cudaEventBlockingSync));
    }
    ~Job() {
        experts::detail::DeviceGuard guard(device);
        if (copied) cudaEventDestroy(copied);
        if (predicted) cudaEventDestroy(predicted);
        if (snapshot) cudaFree(snapshot);
        if (ids) cudaFreeHost(ids);
    }
};
} // namespace

struct ExpertPredictorGPU::Impl {
    experts::TieredExpertStore& store;
    PredictorShape shape;
    std::vector<Head> heads;
    std::vector<void*> weights;
    Activation activation = Activation::Silu;
    cudaStream_t predict_stream = nullptr, dma_stream = nullptr;
    cudaEvent_t ready = nullptr;
    int device = -1;
    float *hidden = nullptr, *scores = nullptr;
    int* top = nullptr;
    Job jobs[2];
    size_t submitted = 0, completed = 0;
    std::mutex lock;
    std::condition_variable changed;
    std::thread worker;
    bool stopping = false;
    std::exception_ptr error;

    explicit Impl(experts::TieredExpertStore& s) : store(s) {}
    ~Impl() {
        experts::detail::DeviceGuard device_guard(device);
        {
            std::lock_guard guard(lock);
            stopping = true;
        }
        changed.notify_one();
        if (worker.joinable()) worker.join();
        if (predict_stream) cudaStreamSynchronize(predict_stream);
        if (dma_stream) cudaStreamSynchronize(dma_stream);
        if (ready) cudaEventDestroy(ready);
        if (predict_stream) cudaStreamDestroy(predict_stream);
        if (dma_stream) cudaStreamDestroy(dma_stream);
        for (auto ptr : weights) cudaFree(ptr);
        if (hidden) cudaFree(hidden);
        if (scores) cudaFree(scores);
        if (top) cudaFree(top);
    }

    Tensor load(const strata::GgufFile& f, const std::string& name, int in, int out = 0) {
        auto t = f.find(name);
        if (!t && !out) return {};
        if (!t || t->shape.size() != (out ? 2 : 1) || t->shape[0] != uint64_t(in) ||
            (out && t->shape[1] != uint64_t(out)) ||
            (t->type != 0 && t->type != 1 && t->type != 30 && t->type != 8) ||
            (t->type == 8 && in % 32))
            throw std::invalid_argument("expert predictor: incompatible " + name);
        size_t count = size_t(in) * std::max(1, out);
        size_t bytes = t->type == 8 ? count / 32 * 34 : count * (t->type == 0 ? 4 : 2);
        size_t available = f.file_size() - f.data_start();
        if (t->offset > available || bytes > available - t->offset)
            throw std::invalid_argument("expert predictor: truncated " + name);
        weights.push_back(nullptr);
        check(cudaMalloc(&weights.back(), bytes));
        check(cudaMemcpyAsync(weights.back(), f.tensor_data(*t), bytes, cudaMemcpyHostToDevice, predict_stream));
        return {static_cast<const uint8_t*>(weights.back()), int(t->type)};
    }

    void init(const strata::GgufFile& f, PredictorShape spec) {
        shape = std::move(spec);
        if (shape.layers < 2 || shape.layers > 65536 || shape.hidden < 1 || shape.hidden > (1 << 20) ||
            shape.experts < 1 || shape.experts > 65536 || shape.top_k < 1 || shape.top_k > shape.experts ||
            shape.lookahead < 1 || shape.lookahead > 2 ||
            (!shape.stems.empty() && shape.stems.size() != size_t(shape.layers)))
            throw std::invalid_argument("expert predictor: invalid geometry");
        if (auto m = f.get("expert_predictor.lookahead"); m && (!m->is_num() || m->num() != shape.lookahead))
            throw std::invalid_argument("expert predictor: wrong lookahead");
        if (auto m = f.get("expert_predictor.activation")) {
            if (m->s == "linear") activation = Activation::Linear;
            else if (m->s == "relu") activation = Activation::Relu;
            else if (m->s != "silu") throw std::invalid_argument("expert predictor: unknown activation");
        }
        check(cudaGetDevice(&device));
        check(cudaStreamCreateWithFlags(&predict_stream, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&dma_stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        heads.resize(shape.layers);
        int max_rank = 0;
        for (int l = shape.lookahead; l < shape.layers; ++l) {
            auto& h = heads[l];
            auto stem = shape.stems.empty() ? "blk." + std::to_string(l) : shape.stems[l];
            if (stem.empty()) continue;
            auto w1 = f.find(stem + ".w1.weight");
            if (w1 || f.find(stem + ".w2.weight")) {
                if (!w1 || w1->shape.size() != 2 || !w1->shape[1] ||
                    w1->shape[1] > (1u << 20) || f.find(stem + ".weight"))
                    throw std::invalid_argument("expert predictor: ambiguous or invalid MLP " + stem);
                h.rank = int(w1->shape[1]);
                max_rank = std::max(max_rank, h.rank);
                h.w1 = load(f, stem + ".w1.weight", shape.hidden, h.rank);
                h.b1 = load(f, stem + ".w1.bias", h.rank);
                stem += ".w2";
            } else if (!f.find(stem + ".weight")) continue; // sparse MoE heads
            h.w2 = load(f, stem + ".weight", h.rank ? h.rank : shape.hidden, shape.experts);
            h.b2 = load(f, stem + ".bias", shape.experts);
        }
        if (weights.empty()) throw std::invalid_argument("expert predictor: no matching heads");
        if (max_rank) check(cudaMalloc(&hidden, max_rank * sizeof(float)));
        check(cudaMalloc(&scores, shape.experts * sizeof(float)));
        check(cudaMalloc(&top, shape.top_k * sizeof(int)));
        for (auto& job : jobs) job.allocate(shape);
        check(cudaStreamSynchronize(predict_stream));
        worker = std::thread([this] { consume(); });
    }

    // The store consumes host IDs. A normal host thread, not a CUDA callback,
    // may safely call its CUDA API. Only the store selects and fences victims.
    void consume() noexcept {
        try {
            check(cudaSetDevice(device));
            for (;;) {
                std::unique_lock guard(lock);
                changed.wait(guard, [&] { return stopping || completed != submitted; });
                if (completed == submitted) return;
                auto& job = jobs[completed % 2];
                guard.unlock();
                check(cudaEventSynchronize(job.predicted));
                // Deduplicate under the store's victim-selection lock. A
                // separate slot() probe would race eviction and let a lower
                // priority miss evict a hit from this same top-K batch.
                int count = 0;
                while (count < shape.top_k && job.ids[count] >= 0) ++count;
                store.prefetch_async(job.layer, job.ids, count, dma_stream, ready);
                guard.lock();
                ++completed;
                guard.unlock();
                changed.notify_all();
            }
        } catch (...) {
            std::lock_guard guard(lock);
            error = std::current_exception();
            changed.notify_all();
        }
    }
};

ExpertPredictorGPU::ExpertPredictorGPU(const std::string& path, PredictorShape shape,
                                       experts::TieredExpertStore& store) : p_(std::make_unique<Impl>(store)) {
    strata::GgufFile f(path);
    try {
        p_->init(f, std::move(shape));
    } catch (...) {
        // The local GGUF mapping unwinds before the partially built Impl.
        if (p_->predict_stream) cudaStreamSynchronize(p_->predict_stream);
        throw;
    }
}
ExpertPredictorGPU::~ExpertPredictorGPU() = default;

int ExpertPredictorGPU::lookahead() const noexcept { return p_->shape.lookahead; }
plugins::LayerSet ExpertPredictorGPU::trigger_layers() const noexcept {
    plugins::LayerSet set;
    for (int i = lookahead(); i < p_->shape.layers; ++i)
        if (p_->heads[i].w2.data) set.set(i - lookahead());
    return set;
}

plugins::ExpertPrediction ExpertPredictorGPU::on_layer_lookahead(
        int layer, const void* x, int rows, void* stream) {
    if (!x || rows < 1) return {};
    // A multi-token prefill/verification tile warms the next decode from
    // the newest row. Predictor input is the replicated normalized residual.
    auto type = p_->shape.input_type;
    size_t stride = size_t(p_->shape.hidden) * (type == HiddenType::FP32 ? 4 : 2);
    const auto* last = static_cast<const uint8_t*>(x) + (rows - 1) * stride;
    bool queued = predict(layer, last, type, static_cast<cudaStream_t>(stream));
    return {nullptr, 0, layer + lookahead(), queued};
}

bool ExpertPredictorGPU::predict(int layer, const void* x, HiddenType type, cudaStream_t compute) {
    auto& p = *p_;
    const auto& g = p.shape;
    if (layer < 0 || layer >= g.layers - g.lookahead) return false;
    int target = layer + g.lookahead;
    auto& head = p.heads[target];
    if (!head.w2.data) return false;
    if (!x || (type != HiddenType::FP32 && type != HiddenType::FP16 && type != HiddenType::BF16))
        throw std::invalid_argument("expert predictor: invalid residual");
    // A CPU mailbox cannot be replayed by a captured CUDA graph. Never
    // signal the worker with an event that only exists inside the capture.
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(compute, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;
    std::unique_lock guard(p.lock);
    if (p.error) std::rethrow_exception(p.error);
    if (p.submitted - p.completed == 2) return false;
    auto& job = p.jobs[p.submitted % 2];
    job.layer = target;
    int format = type == HiddenType::FP32 ? 0 : type == HiddenType::FP16 ? 1 : 30;
    auto s = p.predict_stream;
    check(cudaMemcpyAsync(job.snapshot, x, size_t(g.hidden) * (format ? 2 : 4),
                          cudaMemcpyDeviceToDevice, compute));
    check(cudaEventRecord(job.copied, compute));
    check(cudaStreamWaitEvent(s, job.copied));
    Tensor input{static_cast<const uint8_t*>(job.snapshot), format};
    if (head.rank) {
        project<<<(head.rank + 3) / 4, 128, 0, s>>>(input, head.w1, head.b1, p.hidden,
                                                   g.hidden, head.rank, p.activation);
        check(cudaGetLastError());
        input = {reinterpret_cast<const uint8_t*>(p.hidden), 0};
    }
    project<<<(g.experts + 3) / 4, 128, 0, s>>>(input, head.w2, head.b2, p.scores,
            head.rank ? head.rank : g.hidden, g.experts, Activation::Linear);
    check(cudaGetLastError());
    best_experts<<<1, 32, 0, s>>>(p.scores, g.experts, g.top_k, p.top);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(job.ids, p.top, g.top_k * sizeof(int), cudaMemcpyDeviceToHost, s));
    check(cudaEventRecord(job.predicted, s));
    ++p.submitted;
    guard.unlock();
    p.changed.notify_one();
    return true;
}

void ExpertPredictorGPU::join(cudaStream_t consumer) {
    auto& p = *p_;
    std::unique_lock guard(p.lock);
    p.changed.wait(guard, [&] { return p.error || p.submitted == p.completed; });
    if (p.error) std::rethrow_exception(p.error);
    if (p.completed) check(cudaStreamWaitEvent(consumer, p.ready));
}
} // namespace shuntmod::gpu_plugins
