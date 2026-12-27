// SPDX-License-Identifier: MIT
#include "strata/tp/sharded_head.hpp"
#include "strata/tp/shard_loader.hpp"
#include <cub/block/block_radix_sort.cuh>
#include <algorithm>
#include <cfloat>
#include <math_constants.h>
#include "strata/tp/comm.hpp"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "head_product.cuh"

namespace strata::tp {
namespace {
void head_check(cudaError_t status, const char* where) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("TP head ") + where + ": " + cudaGetErrorString(status));
}

// Keep one BAR target per launch. Interleaved stores to three cards lose
// PCIe write combining. The source event after these kernels publishes all
// writes to the consuming streams, including the initial sparse score fill.
__global__ void head_publish(const uint4* input, int count, uint4* peer, float4* clear, int fill) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) peer[i] = input[i];
    if (i < fill) {
        // The sampler checks every score for finiteness before its argmax.
        const float z = -FLT_MAX;
        clear[i] = make_float4(z, z, z, z);
    }
}

// Retain the best K per tile. The global best K must be among these,
// including tied scores and a possible single banned token. The consumer
// already picks across the original vocabulary, in original token order.
__global__ void head_candidates(const float* scores, float* logits, int offset, int width,
                                int vocab, int k) {
    const int t = blockIdx.y;
    const int i = threadIdx.x;
    const int first = blockIdx.x * 2048;
    scores += t * width;
    logits += t * vocab + offset;
    __shared__ float values[8];
    __shared__ int ids[8];
    __shared__ int exclude;
    for (int pass = 0; pass < k; ++pass) {
        const int skip = pass ? exclude : -1;
        float best = __int_as_float(0xff800000);
        int id = width;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = first + i + 256 * j;
            if (col < width && col != skip) {
                const float v = scores[col];
                if (!isfinite(v)) {
                    if (!pass) logits[col] = v;  // Preserve genuine model errors.
                    continue;
                }
                if (v > best || (v == best && col < id)) { best = v; id = col; }
            }
        }
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, best, d);
            int oid = __shfl_xor_sync(0xffffffffu, id, d);
            if (other > best || (other == best && oid < id)) { best = other; id = oid; }
        }
        if (!(i & 31)) { values[i >> 5] = best; ids[i >> 5] = id; }
        __syncthreads();
        if (!i) {
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (values[w] > best || (values[w] == best && ids[w] < id)) {
                    best = values[w];
                    id = ids[w];
                }
            }
            exclude = id;
            if (id < width) logits[id] = best;
        }
        __syncthreads();
    }
    if (!i) __threadfence_system();
}

// Stable blocked sort retains vocabulary order for tied scores. Each
// tile contributes 65 entries, so the last sort sees at most 31 tiles.
// Genuine nonfinite scores bypass pruning and reach the sampler unchanged.
struct Ranked { float score; int id; };
constexpr int keep = ShardedHead::kRanked;
constexpr int tile = 2048;
template<bool Merge>
__global__ void ranked(const float* scores, Ranked* tiles, float* logits, int offset, int width,
                       int vocab, int blocks, int k) {
    using Sort = cub::BlockRadixSort<float,256,8,int>;
    __shared__ typename Sort::TempStorage temp;
    const int t = blockIdx.y;
    auto* candidates = tiles + size_t(t) * blocks * keep;
    auto* out = logits + size_t(t) * vocab + offset;
    float keys[8];
    int ids[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = blockIdx.x * tile + threadIdx.x * 8 + j;
        keys[j] = -CUDART_INF_F;
        ids[j] = -1;
        if constexpr (Merge) {
            if (i < blocks * keep) {
                keys[j] = candidates[i].score;
                ids[j] = candidates[i].id;
            }
        } else if (i < width) {
            const float v = scores[t*width+i];
            if (isfinite(v)) { keys[j] = v; ids[j] = i; }
            else out[i] = v;
        }
    }
    Sort(temp).SortDescending(keys, ids);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = threadIdx.x * 8 + j;
        if constexpr (Merge) {
            if (r < k && ids[j] >= 0) out[ids[j]] = keys[j];
        } else if (r < keep) candidates[blockIdx.x*keep+r] = {keys[j], ids[j]};
    }
}

__global__ void head_rows(const float4* scores, float4* logits, int offset4, int width4, int vocab4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < width4) logits[t * vocab4 + offset4 + i] = scores[t * width4 + i];
}

struct HeadDeviceGuard {
    int device = 0;
    HeadDeviceGuard() { cudaGetDevice(&device); }
    ~HeadDeviceGuard() { cudaSetDevice(device); }
};
} // namespace

struct ShardedHead::Impl {
    struct Rank : Worker {
        void* weight{};
        uint4* image{};
        float* scores{};
        Ranked* tiles{};
        HeadScreenIndex cert;
    } rank[4]{};
    cudaEvent_t ready{};
    const void* base{};
    HeadOptions prepared{};
    int ranks{}, type{}, input{}, vocab{};
    int devices[4]{};

    ~Impl() {
        HeadDeviceGuard guard;
        for (int g = 0; g < ranks; ++g) {
            cudaSetDevice(devices[g]);
            auto& r = rank[g];
            r.cert.release();
            if (r.tiles) cudaFree(r.tiles);
            if (r.image) cudaFree(r.image);
            if (r.scores) cudaFree(r.scores);
            if (r.weight) cudaFree(r.weight);
        }
        cudaSetDevice(devices[0]);
        if (ready) cudaEventDestroy(ready);
    }
};

bool ShardedHead::prepare(int ranks, const void* weights, int type, int input, int vocab, void* stream, HeadOptions options) {
    if ((ranks != 1 && ranks != 2 && ranks != 4) || !weights || !head_supported(type) || input <= 0 ||
        input % 256 || vocab <= 0 || vocab % (4 * ranks)) return false;
    HeadDeviceGuard guard;
    int devices[4]{};
    for (int g=0; g<ranks; ++g) {
        devices[g]=options.devices ? options.devices[g] : g;
        if (devices[g]<0) return false;
        for (int j=0; j<g; ++j) if (devices[g]==devices[j]) return false;
    }
    if (impl) {
        if (impl->base!=weights || impl->type!=type || impl->ranks!=ranks ||
            impl->vocab!=vocab || impl->input!=input) return false;
        const auto& old=impl->prepared;
        if (old.screen==options.screen && old.cap==options.cap && old.paired==options.paired &&
            old.stats==options.stats && old.host_matrix==options.host_matrix &&
            std::equal(devices,devices+ranks,impl->devices)) return true;
    }
    head_check(cudaSetDevice(devices[0]),"head primary");
    auto main = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus status{};
    head_check(cudaStreamIsCapturing(main, &status), "capture state");
    if (status != cudaStreamCaptureStatusNone) return false;
    auto h = std::make_unique<Impl>();
    std::copy_n(devices, ranks, h->devices);
    h->prepared=options;
    h->prepared.devices=h->devices;
    h->ranks = ranks;
    h->base = weights;
    h->type = type;
    h->input = input;
    h->vocab = vocab;
    const int width = vocab / ranks;
    const size_t bytes = width * row_bytes(type, input);
    head_check(cudaEventCreateWithFlags(&h->ready, cudaEventDisableTiming), "ready event");
    head_check(cudaEventRecord(h->ready, main), "weight readiness");
    std::vector<char> staging;
    if (options.host_matrix) staging.resize(std::min<size_t>(bytes,16u<<20));
    for (int g = 0; g < ranks; ++g) {
        head_check(cudaSetDevice(devices[g]), "initialization device");
        auto& r = h->rank[g];
        head_check(cudaMalloc(&r.scores, size_t(kMaxRows) * width * sizeof(float)), "shard scores");
        const auto slice = split(vocab, g, ranks);
        const int blocks = (width + tile - 1) / tile;
        if (blocks * keep <= tile)
            head_check(cudaMalloc(&r.tiles, kMaxRows * blocks * keep * sizeof(Ranked)), "ranked tiles");
        if (g) {
            r.open(devices[g]);
            head_check(cudaMalloc(&r.image, head_input_bytes(type, input) * kMaxRows), "shard activations");
            head_check(cudaMalloc(&r.weight, bytes), "shard weights");
            head_check(cudaStreamWaitEvent(r.stream, h->ready, 0), "weight dependency");
            const auto first = slice.first * row_bytes(type, input);
            if (options.host_matrix) {
                // Mapping registration can differ across adjacent file pages.
                // Stage each slice through a uniform, bounded host buffer.
                const auto* src=static_cast<const char*>(options.host_matrix)+first;
                for (size_t off=0;off<bytes;off+=staging.size()) {
                    const size_t n=std::min(staging.size(),bytes-off);
                    std::memcpy(staging.data(),src+off,n);
                    head_check(cudaMemcpy(static_cast<char*>(r.weight)+off,staging.data(),n,
                                          cudaMemcpyHostToDevice),"host shard copy");
                }
                head_check(cudaStreamSynchronize(nullptr),"host shard ready");
            } else {
                head_check(cudaMemcpyPeerAsync(r.weight,devices[g],static_cast<const char*>(weights)+first,
                                               devices[0],bytes,r.stream),"weight copy");
            }
            head_check(cudaStreamSynchronize(r.stream), "weight initialization");
        }
        if (options.screen != HeadScreenMode::Off && (type == 30 || type == 8 || type == 14)) {
            r.cert.mma = !options.paired;
            r.cert.stats = options.stats;
            r.cert.paired = options.paired;
            const auto s = g ? r.stream : main;
            std::string error;
            bool out_of_memory = false;
            if (!head_screen_build(r.cert, options.screen, type, g ? r.weight : weights,
                                   input, width, 8, options.cap, true, s, error, &out_of_memory)) {
                // The optional estimate can exceed the original Q6 matrix in size.
                // Keep this rank's dense projection and the same ranked gather.
                if (!out_of_memory) throw std::runtime_error("TP head certificate: " + error);
                std::fprintf(stderr, "TP_HEAD rank=%d using exact shard without screening (%s)\n",
                             g, error.c_str());
            }
            head_check(cudaStreamSynchronize(s), "certificate initialization");
        }
    }
    std::fprintf(stderr, "TP_HEAD ranks=%d width=%d type=%d bytes_per_rank=%zu mma=%d\n",
                 ranks, width, type, bytes, int(h->rank[0].cert.mma && h->rank[0].cert.mode == HeadScreenMode::Q8Row));
    impl = std::move(h);
    return true;
}

void ShardedHead::run(const void* input, float* logits, int rows, int candidates, void* stream) {
    if (!impl || !input || !logits || rows < 1 || rows > kMaxRows) throw std::logic_error("invalid TP head call");
    HeadDeviceGuard guard;
    auto& h = *impl;
    head_check(cudaSetDevice(h.devices[0]),"head primary");
    auto main = static_cast<cudaStream_t>(stream);
    const int width = h.vocab / h.ranks;
    const int count = int(head_input_bytes(h.type, h.input) * rows / sizeof(uint4));
    const bool sparse = candidates >= 1 && candidates <= keep &&
                        (candidates <= 2 || h.rank[0].tiles);
    const int fill = sparse ? rows * h.vocab / 4 : 0;
    const int send = h.ranks > 1 ? count : 0;
    if (send || fill) head_publish<<<(std::max(send,fill)+255)/256,256,0,main>>>(
        static_cast<const uint4*>(input),send,h.rank[1].image,reinterpret_cast<float4*>(logits),fill);
    for (int g=2; g<h.ranks; ++g)
        head_publish<<<(count+255)/256,256,0,main>>>(static_cast<const uint4*>(input),
                                                     count,h.rank[g].image,nullptr,0);
    head_check(cudaEventRecord(h.ready, main), "publish");
    for (int g = h.ranks - 1; g >= 0; --g) {
        head_check(cudaSetDevice(h.devices[g]), "rank");
        auto& r = h.rank[g];
        const auto s = g ? r.stream : main;
        if (g) head_check(cudaStreamWaitEvent(s, h.ready, 0), "fork");
        const void* act = g ? r.image : input;
        if (sparse && r.cert.screen_data) {
            const size_t pitch = head_input_bytes(h.type, h.input);
            for (int t = 0; t < rows; t += 8) {
                auto* x = static_cast<const char*>(act) + t * pitch;
                if (!head_screen_run(r.cert, h.type == 30 ? reinterpret_cast<const float*>(x) : nullptr,
                                     h.type == 30 ? nullptr : x, r.scores + t * width,
                                     std::min(rows - t, 8), candidates, s))
                    throw std::logic_error("invalid TP head certificate");
            }
        } else {
            head_product(h.type, g ? r.weight : h.base, act, r.scores, h.input, width, rows, s);
        }
        const int blocks = (width + tile - 1) / tile;
        if (sparse && candidates <= 2) {
            head_candidates<<<dim3(blocks, rows), 256, 0, s>>>(
                r.scores, logits, g * width, width, h.vocab, candidates);
        } else if (sparse) {
            ranked<false><<<dim3(blocks, rows), 256, 0, s>>>(
                r.scores, r.tiles, logits, g * width, width, h.vocab, blocks, candidates);
            ranked<true><<<dim3(1, rows), 256, 0, s>>>(
                nullptr, r.tiles, logits, g * width, width, h.vocab, blocks, candidates);
        } else {
            head_rows<<<dim3((width / 4 + 255) / 256, rows), 256, 0, s>>>(
                reinterpret_cast<const float4*>(r.scores), reinterpret_cast<float4*>(logits),
                g * width / 4, width / 4, h.vocab / 4);
        }
        head_check(cudaPeekAtLastError(), "result");
        if (g) head_check(cudaEventRecord(r.done, s), "rank complete");
    }
    for (int g = 1; g < h.ranks; ++g)
        head_check(cudaStreamWaitEvent(main, h.rank[g].done, 0), "join");
}

ShardedHead::ShardedHead() = default;
ShardedHead::~ShardedHead() = default;

}  // namespace strata::tp
