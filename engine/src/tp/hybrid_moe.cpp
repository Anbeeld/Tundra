// SPDX-License-Identifier: MIT
#include "strata/tp/hybrid_moe.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace strata::tp {
namespace cpu = strata::kernels::cpu;

HybridSplit HybridSplit::fit(int width, int alignment, int experts, int left, int right) {
    if (alignment <= 0 || width <= 0 || width%alignment || width/alignment < 2 ||
        left < 1 || right < 1 || int64_t(left)+right >= experts)
        throw std::invalid_argument("partial TP needs two nonempty budgets and aligned shards");
    const int bands = width/alignment;
    // One capacity decreases monotonically, the other increases. Only
    // the two boundaries flanking their crossing can be optimal.
    const int crossing = int(int64_t(left)*bands/(left+right));
    HybridSplit best{};
    for (int i : {bands/2, crossing, crossing+1}) {
        if (i <= 0 || i >= bands) continue;
        const auto n = std::min(int64_t(bands)*left/i, int64_t(bands)*right/(bands-i));
        if (n > best.hot) best = {alignment*i,width-alignment*i,int(n)};
    }
    return best;
}

HybridCache::HybridCache(const uint64_t* counts, int experts, int hot, int live)
    : hot_(hot), live_(live) {
    if (hot < 0 || live < 0 || experts <= 0 || int64_t(hot)+live > experts)
        throw std::invalid_argument("invalid TP residency");
    slots_.resize(experts);
    heat_.resize(experts);
    std::vector<int> order(experts);
    std::iota(order.begin(), order.end(), 0);
    if (counts) std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
    for (int i=0; i<experts; ++i) slots_[order[i]] = i < hot ? i : hot-1-i;
}

void HybridCache::observe(const int32_t* ids, int count) {
    if (!ids || count < 0) throw std::invalid_argument("invalid TP routes");
    for (int i=0; i<count; ++i)
        if (unsigned(ids[i]) >= slots_.size()) throw std::out_of_range("TP expert id");
    for (auto& h : heat_) h *= 0.94f;
    for (int i=0; i<count; ++i) heat_[ids[i]] += 1.f;
}

Promotion HybridCache::choose(const int32_t* map, int prediction) const {
    if (!live_) return {};
    if (!map || prediction < -1 || prediction >= int(slots_.size()))
        throw std::invalid_argument("invalid TP live map or forecast");
    int best = prediction, victim = -1, used = 0;
    // Warm-up and promotion fill a dense prefix of the spare slots.
    for (int e=0; e<int(slots_.size()); ++e) {
        if (slots_[e] >= 0) continue;
        if (map[e] >= 0) {
            if (map[e] < hot_ || map[e] >= hot_+live_ || ++used > live_)
                throw std::logic_error("invalid TP live slot");
            if (victim < 0 || heat_[e] < heat_[victim]) victim = e;
        } else if (prediction < 0 && (best < 0 || heat_[e] > heat_[best])) best = e;
    }
    if (best < 0 || slots_[best] >= 0 || map[best] >= 0 || (prediction < 0 && heat_[best] < 1.f)) return {};
    if (used < live_) return {best,hot_+used,-1};
    if (prediction < 0 && heat_[best] <= heat_[victim]+0.5f) return {};
    return {best,map[victim],victim};
}

struct ColdLane::Impl {
    cpu::ExpertPool pool;
    const int k, window;
    std::vector<int> index, positions;
    std::vector<ColdGroup> groups;
    std::vector<uint32_t> mask;
    int count = 0, rows = 0;
    Impl(int workers, int experts, int picks, int tokens)
        // The shared pool owns NUMA placement and explicit core overrides.
        // Its last argument is lazy startup, not a placement callback.
        : pool(workers,true,false,cpu::PoolAffinity::All), k(picks), window(tokens),
          index(experts), positions(size_t(std::min(experts,picks*tokens))*tokens),
          groups(std::min(experts,picks*tokens)), mask(tokens) {}

    void phase(int rows, int align, Rows fn, void* ctx) {
        const int blocks = rows/align;
        const int slices = std::min(blocks, 1+(3*pool.workers()-1)/count);
        struct Phase {
            const ColdGroup* groups;
            int slices, blocks, align;
            Rows fn;
            void* ctx;
        } phase{groups.data(),slices,blocks,align,fn,ctx};
        pool.run_range(slices*count, [](void* data, int task) {
            const auto& p = *static_cast<const Phase*>(data);
            const int s = task%p.slices;
            const auto edge = [&](int i) { return int(int64_t(i)*p.blocks/p.slices)*p.align; };
            p.fn(p.ctx,p.groups[task/p.slices],edge(s),edge(s+1));
        }, &phase);
    }
};

ColdLane::ColdLane(int workers, int experts, int k, int tokens) {
    if (workers <= 0 || workers > cpu::ExpertPool::kMaxTasks || experts <= 0 || k <= 0 ||
        k > 32 || k > experts || tokens <= 0 || tokens > cpu::ExpertPool::kMaxTasks/k)
        throw std::invalid_argument("invalid TP cold lane shape");
    p = std::make_unique<Impl>(workers,experts,k,tokens);
}
ColdLane::~ColdLane() = default;
std::string ColdLane::placement() const { return p->pool.placement_line(); }
const uint32_t* ColdLane::masks() const { return p->mask.data(); }

int ColdLane::route(const int32_t* ids, int tokens, const int32_t* slots, const int32_t* live) {
    p->count = p->rows = 0;
    if (!ids || !slots || tokens < 1 || tokens > p->window)
        throw std::invalid_argument("invalid TP cold window");
    std::fill(p->index.begin(),p->index.end(),-1);
    std::fill(p->mask.begin(),p->mask.end(),0);
    int misses = 0, count = 0;
    for (int i=0; i<tokens*p->k; ++i) {
        const int e = ids[i];
        if (unsigned(e) >= p->index.size()) throw std::out_of_range("TP route");
        if (slots[e] >= 0 || (live && live[e] >= 0)) continue;
        int& j = p->index[e];
        if (j < 0) {
            j = count++;
            p->groups[j] = {e,0,p->positions.data()+size_t(j)*p->window};
        }
        auto& g = p->groups[j];
        if (g.count && g.entries[g.count-1]/p->k == i/p->k)
            throw std::invalid_argument("duplicate cold expert in token");
        p->positions[size_t(j)*p->window + g.count++] = i;
        p->mask[i/p->k] |= uint32_t(1) << (i%p->k);
        ++misses;
    }
    p->count = count;
    p->rows = tokens;
    return misses;
}

void ColdLane::reduce(int channels, const float* parts, const float* weights, float* result) const {
    if (!p->rows || channels < 1 || !parts || !weights || !result)
        throw std::invalid_argument("invalid TP cold reduction");
    for (int t=0; t<p->rows; ++t) {
        float* dst = result + size_t(t)*channels;
        std::fill_n(dst,channels,0.f);
        for (int j=0; j<p->k; ++j) if (p->mask[t] & (uint32_t(1)<<j)) {
            const int route = t*p->k+j;
            const float* src = parts + size_t(route)*channels;
            const float weight = weights[route];
            for (int i=0; i<channels; ++i) dst[i] += weight*src[i];
        }
    }
}

void ColdLane::compute(int intermediate, int output, int alignment, Rows gu, Rows down, void* ctx) {
    if (alignment < 1 || intermediate <= 0 || intermediate%alignment || output < 1 || !gu || !down)
        throw std::invalid_argument("invalid TP row phase");
    if (!p->count) return;
    p->phase(intermediate,alignment,gu,ctx);
    p->phase(output,output%alignment ? 1 : alignment,down,ctx);
}

} // namespace strata::tp
