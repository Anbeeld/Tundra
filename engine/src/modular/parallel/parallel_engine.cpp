// SPDX-License-Identifier: MIT
#include "shuntmod/parallel/tp_collectives.cuh"
#include "shuntmod/parallel/ep_dispatch.cuh"
#include <climits>
#include <stdexcept>

namespace shuntmod::parallel {
using strata::tp::check;
using strata::tp::Restore;
using strata::tp::Worker;
using strata::tp::Word;
using detail::Channels;

cudaStream_t Channels::select(int i) const {
    check(cudaSetDevice(worker[i]->rank),"select group device");
    return worker[i]->stream;
}
void Channels::fork() const {
    check(cudaEventRecord(worker[0]->ready,select(0)),"group ready");
    for (int i=1; i<n; ++i)
        check(cudaStreamWaitEvent(select(i),worker[0]->ready,0),"group fork");
}
void Channels::barrier() const {
    for (int i=0; i<n; ++i) check(cudaEventRecord(worker[i]->ready,select(i)),"group post");
    for (int i=0; i<n; ++i) {
        auto s = select(i);
        for (int j=0; j<n; ++j) if (i!=j)
            check(cudaStreamWaitEvent(s,worker[j]->ready,0),"group exchange");
    }
}
void Channels::join() const {
    for (int i=1; i<n; ++i) check(cudaEventRecord(worker[i]->done,select(i)),"group done");
    auto root = select(0);
    for (int i=1; i<n; ++i)
        check(cudaStreamWaitEvent(root,worker[i]->done,0),"group join");
}

struct ParallelismEngine::Impl {
    Topology topo;
    size_t capacity;
    struct Rank : Worker {
        float* inbox{};
        ~Rank() {
            if (!inbox) return;
            int prev=0;
            cudaGetDevice(&prev);
            cudaSetDevice(rank);
            cudaFree(inbox);
            cudaSetDevice(prev);
        }
    } ranks[4];

    Impl(const core::ExecutionConfig& cfg, size_t limit) : topo(cfg), capacity(limit) {
        if (!limit || limit>INT_MAX) throw std::invalid_argument("invalid collective capacity");
        Restore restore;
        int devices[4]{};
        Word* probe[4]{};
        for (int i=0; i<topo.size(); ++i) {
            auto& r = ranks[i];
            devices[i] = topo.device(i);
            r.open(devices[i]);
            const size_t bytes = topo.size()==1 ? sizeof(Word) : limit * topo.size() * sizeof(float);
            check(cudaMalloc(&r.inbox,bytes),"collective inbox");
            probe[i] = reinterpret_cast<Word*>(r.inbox);
        }
        if (!strata::tp::connect_devices(topo.size(),devices,probe))
            throw std::runtime_error("parallel group requires a verified CUDA P2P mesh");
    }

    Channels channels(RankGroup g) {
        if (g.size!=1 && g.size!=2 && g.size!=4) throw std::invalid_argument("bad rank group size");
        Channels c{g.size,{},{}};
        unsigned seen=0;
        for (int i=0; i<g.size; ++i) {
            const int r=g.rank[i];
            topo.device(r);
            if (seen & (1u<<r)) throw std::invalid_argument("duplicate group member");
            seen |= 1u<<r;
            c.worker[i]=&ranks[r];
            c.scratch[i]=ranks[r].inbox;
        }
        return c;
    }
};

ParallelismEngine::ParallelismEngine(const core::ExecutionConfig& c, size_t count)
    : impl_(std::make_unique<Impl>(c,count)) {}
ParallelismEngine::~ParallelismEngine() = default;
const Topology& ParallelismEngine::topology() const noexcept { return impl_->topo; }
cudaStream_t ParallelismEngine::stream(int r) const {
    topology().device(r);
    return impl_->ranks[r].stream;
}

namespace {
template<class T>
void validate(int n, T* const* p, size_t count) {
    if (!count || !p || count>SIZE_MAX/n) throw std::invalid_argument("invalid collective size");
    for (int i=0; i<n; ++i) if (!p[i]) throw std::invalid_argument("missing rank buffer");
}
}

void ParallelismEngine::all_reduce(RankGroup group, float* const* data, size_t count, Algorithm algo) {
    const auto c = impl_->channels(group);
    validate(c.n,data,count);
    if (count>impl_->capacity) throw std::length_error("collective inbox too small");
    if (c.n==1) return;
    Restore restore;
    c.fork();
    const bool direct = algo==Algorithm::Direct;
    for (int hop=1; hop<c.n; hop*=2) {
        // Each butterfly stage has a separate bank. Earlier inputs cannot
        // be overwritten by the next stage before their consumer runs.
        for (int i=0; i<c.n; ++i) {
            auto s = c.select(i);
            if (direct) {
                for (int j=1; j<c.n; ++j)
                    detail::post(c.scratch[i^j]+i*count,data[i],count*sizeof(float),s);
            } else detail::post(c.scratch[i^hop]+(hop-1)*count,data[i],count*sizeof(float),s);
        }
        c.barrier();
        for (int i=0; i<c.n; ++i)
            detail::sum(data[i],c.scratch[i]+(hop-1)*count,direct ? c.n : 2,
                        direct ? i : -1,int(count),c.select(i));
        if (direct) break;
    }
    c.join();
}

void ParallelismEngine::all_gather(RankGroup group, void* const* data, size_t bytes, Algorithm algo) {
    const auto c = impl_->channels(group);
    validate(c.n,data,bytes);
    if (c.n==1) return;
    Restore restore;
    c.fork();
    for (int hop=1; hop<c.n; hop*=2) {
        for (int i=0; i<c.n; ++i) {
            auto s=c.select(i);
            const size_t first = size_t(i & ~(hop-1))*bytes;
            const auto* src=static_cast<const char*>(data[i])+first;
            for (int j=hop; j<(algo==Algorithm::Direct ? c.n : hop+1); ++j)
                detail::post(static_cast<char*>(data[i^j])+first,src,hop*bytes,s);
        }
        if (algo==Algorithm::Direct || hop*2==c.n) break;
        c.barrier();
    }
    c.join();
}

void ParallelismEngine::relay_prefill(RankGroup group, void* const* data, size_t bytes) {
    const auto c=impl_->channels(group);
    validate(c.n,data,bytes);
    if (c.n==1) return;
    Restore restore;
    // Send each byte over the primary's outbound link only once. Round
    // internal cuts down to vector boundaries, retaining the final tail.
    auto cut = [&](int i) { return i==c.n-1 ? bytes : bytes*i/(c.n-1)/16*16; };
    auto copy = [&](int dst,int src,int stripe,cudaStream_t s) {
        const auto first=cut(stripe-1), len=cut(stripe)-first;
        if (len) detail::post(static_cast<char*>(data[dst])+first,
                              static_cast<char*>(data[src])+first,len,s);
    };
    auto root=c.select(0);
    for (int i=1; i<c.n; ++i) copy(i,0,i,root);
    c.fork();
    for (int i=1; i<c.n; ++i) {
        auto s=c.select(i);
        for (int j=1; j<c.n-1; ++j) copy(1+(i-1+j)%(c.n-1),i,i,s);
    }
    c.join();
}

std::unique_ptr<ShardedHead> ParallelismEngine::prepare_head(RankGroup group, const void* weights,
                                             int type, int width, int vocab, HeadOptions options) {
    auto c = impl_->channels(group);
    int ids[4]{};
    for (int i=0; i<c.n; ++i) ids[i]=c.worker[i]->rank;
    options.devices=ids;
    auto head=std::make_unique<ShardedHead>();
    if (!head->prepare(c.n,weights,type,width,vocab,c.worker[0]->stream,options))
        throw std::invalid_argument("unsupported sharded vocabulary head");
    return head;
}

std::unique_ptr<ExpertDispatcher> ParallelismEngine::prepare_experts(RankGroup group, const ExpertConfig& cfg) {
    return std::unique_ptr<ExpertDispatcher>(new ExpertDispatcher(impl_->channels(group),cfg));
}
} // namespace shuntmod::parallel
