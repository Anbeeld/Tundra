// SPDX-License-Identifier: MIT
#include "shuntmod/gpu_plugins/specdec_engine.hpp"
#include "shuntmod/gpu_plugins/expert_predictor_gpu.hpp"
#include "shuntmod/plugins/core_bridge.hpp"
#include "shuntmod/gpu_plugins/tree_ancestry_sm86.cuh"
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace shuntmod::gpu_plugins {
namespace {
constexpr int threads = 256;

struct HostRows { int parent[16], token[16]; };
__global__ void copy_rows(HostRows src, int n, int* parent, int* tokens) {
    int i = threadIdx.x;
    if (i < n) {
        parent[i] = src.parent[i];
        tokens[i] = src.token[i];
    }
}

__global__ void fill_int_kernel(int* out, int n, int value) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = value;
}

// All lanes participate, including on short vocabularies. The last barrier
// protects the read of the result against reuse on the next reduction.
template<class T, bool Max = false>
__device__ __forceinline__ T reduce_block(T x) {
    __shared__ T partial[threads / 32 + 1];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        T y = __shfl_down_sync(0xffffffff, x, d);
        x = Max ? (x > y ? x : y) : x + y;
    }
    if (!lane) partial[warp] = x;
    __syncthreads();
    if (!warp) {
        x = partial[lane % (threads / 32)];
        #pragma unroll
        for (int d = threads / 64; d; d >>= 1) {
            T y = __shfl_down_sync(0xffffffff, x, d);
            x = Max ? (x > y ? x : y) : x + y;
        }
        if (!lane) partial[threads / 32] = x;
    }
    __syncthreads();
    T answer = partial[threads / 32];
    __syncthreads();
    return answer;
}

__global__ void prepare_rows(DraftTree tree, float* dist, int* winners, AcceptedPath* out) {
    int row = blockIdx.x, n = tree.vocab, tid = threadIdx.x;
    bool draft = row >= tree.rows;
    if (row == tree.rows) return; // no proposal for root
    const float* x = (draft ? tree.proposal : tree.target) + size_t(row % tree.rows) * n;
    float best = -CUDART_INF_F;
    int winner = n;
    for (int j = tid; j < n; j += threads) {
        float v = x[j];
        if (isnan(v)) v = CUDART_INF_F;
        if (v > best) { best = v; winner = j; }
    }
    float peak = reduce_block<float, true>(best);
    if (!isfinite(peak)) {
        if (!tid) atomicExch(&out->valid, 0);
        return;
    }
    if (tree.temperature == 0) {
        int id = reduce_block<int, true>(best == peak ? -winner : -n);
        if (!tid) winners[row] = -id;
        return;
    }

    float* p = dist + size_t(row) * n;
    double local = 0;
    for (int j = tid; j < n; j += threads) {
        float w = expf((x[j] - peak) / tree.temperature);
        p[j] = w;
        local += w;
    }
    double mass = reduce_block(local);
    if (tree.top_p < 1) {
        // Select the nucleus boundary by descending positive-float radix,
        // without sorting vocab rows or materializing a permutation.
        double need = tree.top_p * mass;
        uint32_t prefix = 0, mask = 0;
        for (uint32_t bit = 1u << 29; bit; bit >>= 1) {
            mask |= bit;
            double sum = 0;
            for (int j = tid; j < n; j += threads)
                if ((__float_as_uint(p[j]) & mask) == (prefix | bit)) sum += p[j];
            double above = reduce_block(sum);
            if (above >= need) prefix |= bit;
            else need -= above;
        }
        float boundary = __uint_as_float(prefix);
        // Ties are resolved by ascending token ID, not by thread scheduling.
        int count = int(ceil(need / double(boundary)));
        int lo = 0, hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2, m = 0;
            for (int j = lo + tid; j <= mid; j += threads) m += p[j] == boundary;
            int k = reduce_block(m);
            if (k >= count) hi = mid;
            else { count -= k; lo = mid + 1; }
        }
        local = 0;
        for (int j = tid; j < n; j += threads) {
            if (p[j] < boundary || (p[j] == boundary && j > lo)) p[j] = 0;
            local += p[j];
        }
        mass = reduce_block(local);
    }
    for (int j = tid; j < n; j += threads) p[j] = float(p[j] / mass);
}

__global__ void accept_greedy(DraftTree t, const int* winners, AcceptedPath* out) {
    if (!out->valid) return;
    int row = 0, depth = 0;
    out->indices[0] = 0;
    for (int i = 0; i < t.rows; ++i) {
        if (!ancestry<uint16_t>(t.parent, i) || (i && unsigned(t.tokens[i]) >= unsigned(t.vocab))) {
            out->valid = 0;
            return;
        }
        if (i && t.parent[i] == row && t.tokens[i] == winners[row]) {
            out->tokens[depth] = t.tokens[i];
            out->indices[++depth] = row = i;
        }
    }
    out->accepted = depth;
    out->tokens[depth] = winners[row];
}

__global__ void accept_sample(DraftTree t, float* dist, AcceptedPath* out) {
    __shared__ double masses[threads];
    __shared__ int decision;
    int tid = threadIdx.x, n = t.vocab;
    if (!tid) {
        decision = out->valid;
        out->indices[0] = 0;
        for (int i = 0; i < t.rows; ++i) {
            if (!ancestry<uint16_t>(t.parent, i) ||
                (i && unsigned(t.tokens[i]) >= unsigned(n))) decision = 0;
        }
    }
    __syncthreads();
    int valid = decision;
    __syncthreads();
    if (!valid) { if (!tid) out->valid = 0; return; }
    int row = 0, depth = 0;
    for (;;) {
        float* p = dist + size_t(row) * n;
        int next = -1;
        for (int i = row + 1; i < t.rows; ++i) {
            if (t.parent[i] != row) continue;
            const float* q = dist + size_t(t.rows + i) * n;
            int token = t.tokens[i];
            if (!tid) {
                float u = t.uniforms[i];
                decision = q[token] > 0 && u >= 0 && u < 1
                    ? int(double(u) * q[token] < p[token]) : -1;
            }
            __syncthreads();
            int accept = decision;
            __syncthreads();
            if (accept < 0) { if (!tid) out->valid = 0; return; }
            if (accept) { next = i; break; }
            // Subsequent siblings must be tested against the *updated*
            // residual, not the original target or a renormalized sibling list.
            double local = 0;
            for (int j = tid; j < n; j += threads) {
                p[j] = fmaxf(0.f, p[j] - q[j]);
                local += p[j];
            }
            double mass = reduce_block(local);
            if (!(mass > 0)) { if (!tid) out->valid = 0; return; }
            for (int j = tid; j < n; j += threads) p[j] = float(p[j] / mass);
            __syncthreads();
        }
        if (next < 0) {
            int chunk = (n + threads - 1) / threads;
            int start = tid * chunk, end = min(start + chunk, n);
            double s = 0;
            for (int j = start; j < end; ++j) s += p[j];
            masses[tid] = s;
            __syncthreads();
            if (!tid) {
                float u = t.uniforms[t.rows + row];
                if (!(u >= 0 && u < 1)) { out->valid = 0; return; }
                double mass = 0;
                for (int k = 0; k < threads; ++k) mass += masses[k];
                double draw = u * mass;
                int k = 0;
                while (k < threads - 1 && draw >= masses[k]) draw -= masses[k++];
                for (int j = k * chunk; j < min(n, (k + 1) * chunk); ++j) {
                    if (draw < p[j]) { out->tokens[depth] = j; out->accepted = depth; return; }
                    draw -= p[j];
                }
                out->valid = 0;
            }
            return;
        }
        if (!tid) {
            out->tokens[depth] = t.tokens[next];
            out->indices[depth + 1] = next;
        }
        row = next;
        ++depth;
    }
}

__global__ void commit_rows(const AcceptedPath* path, StateCommit c) {
    int i = blockIdx.x;
    bool valid = path->valid == 1 && unsigned(path->accepted) <= 15 &&
                 (c.kind != StateKind::KV || size_t(path->accepted) < c.capacity - c.first_slot);
    if (c.rows_written && !i && !threadIdx.x) {
        int n = valid ? path->accepted + 1 : 0;
        if (n && c.kind == StateKind::GDN) n = 1;
        if (size_t(n) > c.capacity) n = int(c.capacity);
        *c.rows_written = n;
    }
    if (!valid || i > path->accepted) return;
    size_t slot = c.first_slot + i;
    if (c.kind == StateKind::GDN) {
        if (i != path->accepted) return;
        slot = c.first_slot;
    } else if (c.kind == StateKind::SWA) {
        // Only the newest write to each wrapped slot may run.
        if (size_t(path->accepted - i) >= c.capacity) return;
        slot %= c.capacity;
    }
    auto src = static_cast<const uint8_t*>(c.staging) + c.row_bytes * path->indices[i];
    auto dst = static_cast<uint8_t*>(c.destination) + c.row_bytes * slot;
    for (size_t j = threadIdx.x; j < c.row_bytes; j += threads) dst[j] = src[j];
}
} // namespace

SpecDecEngineGPU::SpecDecEngineGPU(const core::ExecutionConfig& cfg, core::SpecDecKind native,
                                   plugins::ISpecDrafterPlugin* proposal)
    : kind_(cfg.specdec_kind == core::SpecDecKind::Auto ? native : cfg.specdec_kind),
      proposal_(proposal), cap_(cfg.specdec_max_draft ? cfg.specdec_max_draft : 15),
      width_(std::min(cap_, 3)) {
    if (kind_ == core::SpecDecKind::Auto || kind_ > core::SpecDecKind::MTP || cap_ < 0 || cap_ > 15)
        throw std::invalid_argument("invalid native drafter or draft cap");
    if (kind_ == core::SpecDecKind::Off) cap_ = width_ = 0;
    if (proposal_ && proposal_->traits().kind != plugins::resolve_drafter(kind_, native))
        throw std::invalid_argument("specdec: native drafter kind mismatch");
}

std::string_view SpecDecEngineGPU::name() const noexcept {
    return plugins::drafter_kind_name(plugins::resolve_drafter(kind_, kind_));
}

plugins::DrafterTraits SpecDecEngineGPU::traits() const noexcept {
    auto t = proposal_ ? proposal_->traits() : plugins::DrafterTraits{};
    t.max_nodes = std::min(t.max_nodes, cap_);
    t.max_depth = std::min(t.max_depth, t.max_nodes);
    return t;
}

void SpecDecEngineGPU::on_reset(size_t prefix) {
    if (proposal_) proposal_->on_reset(prefix);
    width_ = std::min(cap_, 3);
    rounds_ = 0;
    rate_ = .6f;
    hot_ = 1;
}

int SpecDecEngineGPU::propose_tree(const plugins::DraftRequest& request, plugins::DraftTree* tree) {
    if (!tree || !proposal_) return -1;
    tree->count = 0;
    auto limited = request;
    auto t = traits();
    limited.max_nodes = std::min({budget(), t.max_nodes, request.max_nodes, tree->capacity});
    limited.max_depth = std::min({limited.max_nodes, t.max_depth, request.max_depth});
    if (limited.max_depth <= 0) { observe(0, 0); return 0; }
    int n = proposal_->propose_tree(limited, tree);
    if (n < 0 || n > limited.max_nodes || n != tree->count ||
        (n && !plugins::validate_draft_tree(*tree, 0))) return -1;
    for (int i = 0; i < n; ++i) if (tree->nodes[i].depth > limited.max_depth) return -1;
    return n;
}

cudaError_t SpecDecEngineGPU::upload_tree(const plugins::DraftTree& tree, int root,
                                         int* parents, int* tokens, cudaStream_t s) {
    if (!parents || !tokens || root < 0 || tree.count < 0 || tree.count > 15 ||
        (tree.count && !plugins::validate_draft_tree(tree, 0))) return cudaErrorInvalidValue;
    HostRows rows{};
    rows.parent[0] = -1;
    rows.token[0] = root;
    for (int i = 0; i < tree.count; ++i) {
        rows.parent[i + 1] = tree.nodes[i].parent + 1;
        rows.token[i + 1] = tree.nodes[i].token;
    }
    copy_rows<<<1, 32, 0, s>>>(rows, tree.count + 1, parents, tokens);
    return cudaGetLastError();
}

void SpecDecEngineGPU::commit_accepted(const plugins::DraftTree& tree, const int32_t* nodes,
                                       int n, int32_t next) {
    if (!proposal_ || n < 0 || n > tree.count || (n && !nodes) || next < 0 ||
        tree.count > cap_ || (tree.count && !plugins::validate_draft_tree(tree, 0)))
        throw std::invalid_argument("specdec: invalid commit");
    int depth = 0;
    for (int i = 0; i < tree.count; ++i) depth = std::max(depth, int(tree.nodes[i].depth));
    for (int i = 0; i < n; ++i)
        if (unsigned(nodes[i]) >= unsigned(tree.count) ||
            tree.nodes[nodes[i]].parent != (i ? nodes[i-1] : -1))
            throw std::invalid_argument("specdec: disconnected commit path");
    proposal_->commit_accepted(tree, nodes, n, next);
    observe(depth, n);
}

void SpecDecEngineGPU::advance(const plugins::DraftTree& tree, const AcceptedPath& host) {
    if (host.valid != 1 || unsigned(host.accepted) > 15 || host.indices[0] != 0)
        throw std::invalid_argument("specdec: invalid verification result");
    int32_t nodes[15];
    for (int i = 0; i < host.accepted; ++i) {
        int row = host.indices[i + 1];
        if (!tree.nodes || row < 1 || row > tree.count || row > tree.capacity ||
            tree.nodes[row - 1].token != host.tokens[i])
            throw std::invalid_argument("specdec: token mismatch");
        nodes[i] = row - 1;
    }
    commit_accepted(tree, nodes, host.accepted, host.tokens[host.accepted]);
}

int SpecDecEngineGPU::budget(int suffix) const noexcept {
    if (suffix > 0) return std::min(suffix, cap_);
    if (cap_ && !width_ && rounds_ % 16 == 0) return 1;
    return width_;
}

void SpecDecEngineGPU::observe(int verified, int accepted, float hot) noexcept {
    if (!cap_ || verified < 0 || verified > cap_ || accepted < 0 || accepted > verified) return;
    ++rounds_;
    if (!verified) return;
    if (std::isfinite(hot)) hot_ += .4f * (std::clamp(hot, 0.f, 1.f) - hot_);
    rate_ += .2f * (float(accepted) / verified - rate_);
    // PCIe misses penalize extra rows more than resident reads. Keep periodic
    // probes at zero so a change in the request can restart speculation.
    int target = int(std::round(cap_ * rate_ * rate_ * (.25f + .75f * hot_)));
    width_ = std::clamp(target, std::max(0, width_ - 2), std::min(cap_, width_ + 1));
}

size_t SpecDecEngineGPU::workspace_bytes(const DraftTree& t) noexcept {
    if (t.rows < 1 || t.rows > 16 || t.vocab < 1 || t.vocab > (1 << 26)) return 0;
    return t.temperature == 0 ? sizeof(int) * t.rows : sizeof(float) * 2 * t.rows * t.vocab;
}

cudaError_t SpecDecEngineGPU::verify(const DraftTree& t, void* work, size_t bytes,
                                     AcceptedPath* out, cudaStream_t s) const {
    size_t needed = workspace_bytes(t);
    if (!cap_ || t.rows > cap_ + 1 || !needed || !work || bytes < needed || !out ||
        !t.parent || !t.tokens || !t.target || !std::isfinite(t.temperature) ||
        t.temperature < 0 || !(t.top_p > 0 && t.top_p <= 1) ||
        (t.temperature && ((!t.proposal && t.rows > 1) || !t.uniforms))) return cudaErrorInvalidValue;
    fill_int_kernel<<<1, 32, 0, s>>>(&out->valid, 1, 1);
    if (auto err = cudaGetLastError()) return err;
    auto p = static_cast<float*>(work);
    auto winners = static_cast<int*>(work);
    prepare_rows<<<t.temperature ? 2 * t.rows : t.rows, threads, 0, s>>>(t, p, winners, out);
    if (auto err = cudaGetLastError()) return err;
    if (t.temperature) accept_sample<<<1, threads, 0, s>>>(t, p, out);
    else accept_greedy<<<1, 1, 0, s>>>(t, winners, out);
    return cudaGetLastError();
}

cudaError_t SpecDecEngineGPU::commit(const AcceptedPath* path, StateCommit c, cudaStream_t s) {
    if (!path || !c.staging || !c.destination || c.staging == c.destination ||
        (c.kind != StateKind::KV && c.kind != StateKind::SWA && c.kind != StateKind::GDN) ||
        !c.row_bytes || c.first_slot >= c.capacity || c.capacity > SIZE_MAX - 16 ||
        c.row_bytes > SIZE_MAX / std::max<size_t>(16, c.capacity)) return cudaErrorInvalidValue;
    commit_rows<<<16, threads, 0, s>>>(path, c);
    return cudaGetLastError();
}

bool register_gpu_plugins(plugins::PluginRegistry& registry, std::string* error) {
    using plugins::PluginKind;
    auto factory = [](const plugins::PluginCreateInfo& info, std::string& why)
            -> std::unique_ptr<plugins::IPlugin> {
        auto ctx = static_cast<GPUPluginContext*>(info.backend_context);
        try {
            if (info.kind == PluginKind::ControlVector && info.control_bank)
                return std::make_unique<ControlBankGPU>(*info.control_bank,
                        ctx ? ctx->hidden_offset : 0, ctx ? ctx->local_width : 0);
            if (info.kind == PluginKind::ExpertPredictor && ctx && ctx->store &&
                info.model && info.manifest) {
                auto& m = *info.model;
                auto& f = *info.manifest;
                PredictorShape shape{m.layer_count, m.hidden_dim, m.expert_count,
                    f.predictor_top_k > 0 ? int(f.predictor_top_k) : m.expert_used_count,
                    f.predictor_lookahead > 0 ? int(f.predictor_lookahead) : 1};
                shape.input_type = HiddenType(ctx->predictor_dtype);
                return std::make_unique<ExpertPredictorGPU>(std::string(info.path),
                                                            std::move(shape), *ctx->store);
            }
            if (info.kind == PluginKind::SpecDrafter && ctx && ctx->native_drafter &&
                info.drafter != plugins::DrafterKind::None) {
                core::ExecutionConfig cfg;
                cfg.specdec_max_draft = ctx->max_draft;
                return std::make_unique<SpecDecEngineGPU>(cfg, core::SpecDecKind(info.drafter),
                                                         ctx->native_drafter);
            }
            why = "GPU hook requires its control bank, tiered expert store or native drafter";
        } catch (const std::exception& e) { why = e.what(); }
        return nullptr;
    };
    if (!registry.add(PluginKind::ExpertPredictor, "expertnet", factory, error) ||
        !registry.add(PluginKind::ControlVector, "controlbank", factory, error)) return false;
    for (auto id : {"dflash2", "dfly", "dspark", "mtp"})
        if (!registry.add(PluginKind::SpecDrafter, id, factory, error)) return false;
    return true;
}
} // namespace shuntmod::gpu_plugins
