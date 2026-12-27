// SPDX-License-Identifier: MIT
#include "shuntmod/parallel/tp_collectives.cuh"
#include "shuntmod/parallel/ep_dispatch.cuh"
#include <climits>
#include <algorithm>
#include <stdexcept>
#include <vector>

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

namespace {
// Fork first so all streams participate in a capture. External event nodes
// also order successive replays whose roots belong to different groups.
void begin_collective(const Channels& c) {
    c.fork();
    cudaStreamCaptureStatus status{};
    check(cudaStreamIsCapturing(c.select(0),&status),"collective capture state");
    const unsigned flags=status==cudaStreamCaptureStatusActive ? cudaEventWaitExternal : cudaEventWaitDefault;
    for (int i=0; i<c.n; ++i) {
        auto s=c.select(i);
        for (int j=0; j<c.n; ++j)
            check(cudaStreamWaitEvent(s,c.worker[j]->last_collective_done,flags),
                  "previous collective");
    }
}
void end_collective(const Channels& c) {
    // A rank may be a destination for any other rank's last posted write.
    c.barrier();
    cudaStreamCaptureStatus status{};
    check(cudaStreamIsCapturing(c.select(0),&status),"collective completion state");
    const unsigned flags=status==cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault;
    for (int i=0; i<c.n; ++i)
        check(cudaEventRecordWithFlags(c.worker[i]->last_collective_done,c.select(i),
                                       flags),"collective complete");
    c.join();
}
}

struct ParallelismEngine::Impl {
    Topology topo;
    struct Rank : Worker {
        struct Inbox { float* data{}; size_t capacity{}; };
        Inbox groups[16]{};
        // A graph may still reference an older allocation. Keep its address
        // valid until engine teardown; grow geometrically to bound retention.
        std::vector<float*> allocations;
        float* reserve(unsigned mask, size_t elements) {
            auto& box=groups[mask];
            if (box.capacity>=elements) return box.data;
            check(cudaSetDevice(rank),"collective allocation device");
            const size_t next=std::max(elements,box.capacity*2);
            allocations.emplace_back(nullptr);
            cudaStreamCaptureMode mode=cudaStreamCaptureModeRelaxed;
            check(cudaThreadExchangeStreamCaptureMode(&mode),"inbox allocation mode");
            auto status=cudaMalloc(&allocations.back(),next*sizeof(float));
            check(cudaThreadExchangeStreamCaptureMode(&mode),"restore capture mode");
            check(status,"collective inbox");
            box={allocations.back(),next};
            return box.data;
        }
        ~Rank() {
            if (allocations.empty()) return;
            int prev=0;
            cudaGetDevice(&prev);
            cudaSetDevice(rank);
            for (auto* p : allocations) if (p) cudaFree(p);
            cudaSetDevice(prev);
        }
    } ranks[4];

    Impl(const core::ExecutionConfig& cfg, size_t limit) : topo(cfg) {
        if (!limit || limit>INT_MAX) throw std::invalid_argument("invalid collective capacity");
        Restore restore;
        int devices[4]{};
        Word* probe[4]{};
        for (int i=0; i<topo.size(); ++i) {
            auto& r = ranks[i];
            devices[i] = topo.device(i);
            r.open(devices[i]);
            for (auto g : {topo.tp_group(i),topo.ep_group(i)}) {
                unsigned mask=0;
                for (int j=0;j<g.size;++j) mask |= 1u<<g.rank[j];
                if (g.size>1 || !probe[i])
                    probe[i]=reinterpret_cast<Word*>(r.reserve(mask,g.size==1 ? 2 : limit*g.size));
            }
        }
        if (!strata::tp::connect_devices(topo.size(),devices,probe))
            throw std::runtime_error("parallel group requires a verified CUDA P2P mesh");
    }

    Channels channels(RankGroup g, size_t count=0) {
        if (g.size!=1 && g.size!=2 && g.size!=4) throw std::invalid_argument("bad rank group size");
        Channels c{g.size,{},{}};
        unsigned seen=0;
        for (int i=0; i<g.size; ++i) {
            const int r=g.rank[i];
            topo.device(r);
            if (seen & (1u<<r)) throw std::invalid_argument("duplicate group member");
            seen |= 1u<<r;
            c.worker[i]=&ranks[r];
        }
        if (count && c.n>1) for (int i=0;i<c.n;++i)
            c.scratch[i]=ranks[g.rank[i]].reserve(seen,count*c.n);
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
    Restore restore;
    if (count>INT_MAX) throw std::length_error("collective exceeds kernel index range");
    const auto c = impl_->channels(group,count);
    validate(c.n,data,count);
    begin_collective(c);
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
    end_collective(c);
}

void ParallelismEngine::all_gather(RankGroup group, void* const* data, size_t bytes, Algorithm algo) {
    const auto c = impl_->channels(group);
    validate(c.n,data,bytes);
    Restore restore;
    begin_collective(c);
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
    end_collective(c);
}

void ParallelismEngine::relay_prefill(RankGroup group, void* const* data, size_t bytes) {
    const auto c=impl_->channels(group);
    validate(c.n,data,bytes);
    Restore restore;
    begin_collective(c);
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
    end_collective(c);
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
