// SPDX-License-Identifier: MIT
#include "shuntmod/parallel/ep_dispatch.cuh"
#include "shuntmod/parallel/tp_collectives.cuh"
#include "strata/tp/comm.cuh"
#include "../../comm/uniep_kernels.cuh"
#include <algorithm>
#include <climits>
#include <stdexcept>

namespace shuntmod::parallel {
using strata::tp::check;
using strata::tp::Restore;
namespace uniep = strata::comm::uniep::gpu;

namespace detail {
template<class T>
__global__ void post_tail(T* dst, const T* src, size_t n) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<n; i+=size_t(gridDim.x)*blockDim.x)
        dst[i]=src[i];
}
void post(void* dst, const void* src, size_t bytes, cudaStream_t s) {
    const uintptr_t alignment=uintptr_t(dst)|uintptr_t(src)|bytes;
    if (!(alignment&15) && bytes/16<=INT_MAX) {
        strata::tp::post_copy(dst,src,bytes,s);
        return;
    }
    const int grid=int(std::min<size_t>(65535,1+(bytes-1)/256));
    if (!(alignment&3))
        post_tail<<<grid,256,0,s>>>(static_cast<unsigned*>(dst),static_cast<const unsigned*>(src),bytes/4);
    else post_tail<<<grid,256,0,s>>>(static_cast<char*>(dst),static_cast<const char*>(src),bytes);
    check(cudaPeekAtLastError(),"posted peer tail");
}

__global__ void sum_inbox(float* dst, const float* box, int ranks, int self, int n) {
    const int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if (i>=n) return;
    if (self<0) { dst[i]+=box[i]; return; }
    float v=0;
    for (int r=0; r<ranks; ++r) v+=r==self ? dst[i] : box[size_t(r)*n+i];
    dst[i]=v;
}
void sum(float* data, const float* inbox, int ranks, int rank, int n, cudaStream_t s) {
    sum_inbox<<<1+(n-1)/256,256,0,s>>>(data,inbox,ranks,rank,n);
    check(cudaPeekAtLastError(),"reduce peer inbox");
}
} // namespace detail

namespace {
// One CTA per token per destination. Reserve the compact list on the
// source, where atomics are local even on PCIe without peer atomics.
__global__ void route(const int32_t* ids, const ExpertLocation* map, int experts, int k, int dst,
                      int* count, ExpertRoute* work, const unsigned* q, unsigned* packets,
                      int width, float* slots, unsigned* error) {
    const int t=blockIdx.x, j=threadIdx.x;
    __shared__ unsigned active, bad;
    if (j<32) {
        const int e=j<k ? ids[t*k+j] : -1;
        const ExpertLocation loc=e>=0 && e<experts ? map[e] : ExpertLocation{-2,0};
        const unsigned mask=__ballot_sync(0xffffffffu,loc.rank==dst);
        const unsigned invalid=__ballot_sync(0xffffffffu,e>=experts);
        int base=0;
        if (j==0) {
            active=mask;
            bad=invalid;
            if (mask) base=atomicAdd(count,__popc(mask));
            if (invalid && !dst) atomicOr(error,1u);
        }
        base=__shfl_sync(0xffffffffu,base,0);
        if (loc.rank==dst) work[base+__popc(mask&((1u<<j)-1))]={t,j,e,loc.local};
    }
    __syncthreads();
    if (!dst) {
        for (unsigned bits=bad; bits; bits&=bits-1) {
            const size_t slot=size_t(t)*k+__ffs(bits)-1;
            for (int i=j; i<width; i+=blockDim.x) slots[slot*width+i]=__int_as_float(0x7fc00000);
        }
    } else if (active) {
        const int words=(width/32)*9;
        const size_t off=size_t(t)*words;
        for (int i=j; i<words; i+=blockDim.x) packets[off+i]=q[off+i];
    }
}

__global__ void import_cold(const int32_t* ids, const ExpertLocation* map, int experts,
                            const float* host, float* slots, int width) {
    const int e=ids[blockIdx.x];
    if (e<0 || e>=experts || map[e].rank!=-1) return;
    const size_t off=size_t(blockIdx.x)*width;
    for (int i=threadIdx.x; i<width; i+=blockDim.x) slots[off+i]=host[off+i];
}

// Store the device with each allocation for exception-safe unwinding after
// partially prepared peer groups. No allocation or synchronization in run().
template<class T> struct Allocation {
    T* ptr{};
    int device=-1;
    void allocate(size_t n, bool host=false) {
        if (n>SIZE_MAX/sizeof(T)) throw std::length_error("EP workspace overflow");
        if (host) check(cudaHostAlloc(&ptr,n*sizeof(T),cudaHostAllocMapped),"EP pinned rows");
        else {
            check(cudaGetDevice(&device),"EP allocation device");
            check(cudaMalloc(&ptr,n*sizeof(T)),"EP workspace");
        }
    }
    ~Allocation() {
        if (!ptr) return;
        if (device<0) { cudaFreeHost(ptr); return; }
        int prev=0;
        cudaGetDevice(&prev);
        cudaSetDevice(device);
        cudaFree(ptr);
        cudaSetDevice(prev);
    }
};
} // namespace

struct ExpertDispatcher::Impl {
    detail::Channels c;
    ExpertConfig cfg;
    Allocation<ExpertLocation> map;
    Allocation<Q8Block> packets[4];
    Allocation<ExpertRoute> routes[4];
    Allocation<int> counts, local[4];
    Allocation<unsigned> error;
    Allocation<float> slots, host_input, host_output;
    Allocation<int32_t> host_ids;
    float* mapped{};
    strata::tp::Worker cold;
    struct Call { Impl* self; int tokens; };
    std::vector<Call> calls;

    Impl(const detail::Channels& channels, const ExpertConfig& config) : c(channels), cfg(config) {
        Restore restore;
        if (cfg.max_tokens<1 || cfg.max_tokens>65535 || cfg.top_k<1 || cfg.top_k>32 ||
            cfg.width<1 || cfg.width%32 || cfg.width>INT_MAX/2 || cfg.owners.empty() ||
            cfg.owners.size()>INT_MAX || !cfg.execute)
            throw std::invalid_argument("invalid expert dispatch configuration");
        bool cpu=false;
        for (const auto& e : cfg.owners) {
            if (e.rank < -1 || e.rank>=c.n || e.local<0) throw std::invalid_argument("invalid expert owner");
            cpu |= e.rank==-1;
        }
        if (cpu && !cfg.cpu) throw std::invalid_argument("CPU-owned experts require a cold callback");
        const size_t entries=size_t(cfg.max_tokens)*cfg.top_k;
        const size_t values=size_t(cfg.max_tokens)*cfg.width;
        auto root=c.select(0);
        map.allocate(cfg.owners.size());
        check(cudaMemcpyAsync(map.ptr,cfg.owners.data(),cfg.owners.size()*sizeof(ExpertLocation),
                              cudaMemcpyHostToDevice,root),"upload expert owners");
        check(cudaStreamSynchronize(root),"expert map ready");
        counts.allocate(c.n);
        error.allocate(1);
        slots.allocate(entries*cfg.width);
        if (cpu) {
            cold.open(c.worker[0]->rank);
            host_input.allocate(values,true);
            host_ids.allocate(entries,true);
            host_output.allocate(entries*cfg.width,true);
            check(cudaHostGetDevicePointer(&mapped,host_output.ptr,0),"map CPU expert output");
            calls.resize(cfg.max_tokens);
            for (int i=0; i<cfg.max_tokens; ++i) calls[i]={this,i+1};
        }
        for (int i=0; i<c.n; ++i) {
            c.select(i);
            packets[i].allocate(values/32);
            routes[i].allocate(entries);
            if (i) local[i].allocate(1);
        }
    }
    static void CUDART_CB run_cpu(void* opaque) {
        const auto call=*static_cast<Call*>(opaque);
        auto& p=*call.self;
        const auto& cfg=p.cfg;
        for (int i=0; i<call.tokens*cfg.top_k; ++i) {
            auto& id=p.host_ids.ptr[i];
            if (unsigned(id)>=cfg.owners.size() || cfg.owners[id].rank!=-1) id=-1;
        }
        cfg.cpu(cfg.context,cfg.store,{call.tokens,cfg.top_k,cfg.width,
                                    p.host_input.ptr,p.host_ids.ptr,p.host_output.ptr});
    }

    void run(const float* input, const int32_t* ids, const float* weights, int n, float* output) {
        if (!input || !ids || !weights || !output || n<1 || n>cfg.max_tokens)
            throw std::invalid_argument("invalid EP input");
        Restore restore;
        const int k=cfg.top_k, w=cfg.width, experts=int(cfg.owners.size());
        auto root=c.select(0);
        if (mapped) {
            check(cudaEventRecord(cold.ready,root),"cold input");
            check(cudaStreamWaitEvent(cold.stream,cold.ready,0),"cold fork");
            check(cudaMemcpyAsync(host_input.ptr,input,size_t(n)*w*sizeof(float),cudaMemcpyDeviceToHost,
                                  cold.stream),"cold activations");
            check(cudaMemcpyAsync(host_ids.ptr,ids,size_t(n)*k*sizeof(int32_t),cudaMemcpyDeviceToHost,
                                  cold.stream),"cold routes");
            check(cudaLaunchHostFunc(cold.stream,run_cpu,&calls[n-1]),"cold compute");
            check(cudaEventRecord(cold.done,cold.stream),"cold done");
        }
        check(cudaMemsetAsync(counts.ptr,0,c.n*sizeof(int),root),"EP counts");
        check(cudaMemsetAsync(error.ptr,0,sizeof(unsigned),root),"EP status");
        uniep::quantize_q8(input,n,w,reinterpret_cast<uint8_t*>(packets[0].ptr),root);
        for (int i=c.n-1; i>=0; --i) {
            route<<<n,128,0,root>>>(ids,map.ptr,experts,k,i,counts.ptr+i,routes[i].ptr,
                reinterpret_cast<unsigned*>(packets[0].ptr),reinterpret_cast<unsigned*>(packets[i].ptr),
                w,slots.ptr,error.ptr);
            check(cudaPeekAtLastError(),"EP route");
            if (i) detail::post(local[i].ptr,counts.ptr+i,sizeof(int),root);
        }
        c.fork();
        for (int i=c.n-1; i>=0; --i) {
            auto s=c.select(i);
            cfg.execute(cfg.context,{i,n,k,w,packets[i].ptr,i ? local[i].ptr : counts.ptr,
                                     routes[i].ptr,slots.ptr},s);
            check(cudaPeekAtLastError(),"EP expert execution");
        }
        c.join();
        if (mapped) {
            check(cudaStreamWaitEvent(root,cold.done,0),"cold join");
            import_cold<<<n*k,256,0,root>>>(ids,map.ptr,experts,mapped,slots.ptr,w);
            check(cudaPeekAtLastError(),"EP cold slots");
        }
        uniep::combine_fixed_slot(slots.ptr,weights,ids,n,k,w,output,root);
    }
};

ExpertDispatcher::ExpertDispatcher(const detail::Channels& c, const ExpertConfig& cfg)
    : impl_(std::make_unique<Impl>(c,cfg)) {}
ExpertDispatcher::~ExpertDispatcher() = default;
void ExpertDispatcher::run(const float* x, const int32_t* ids, const float* w, int n, float* y) {
    impl_->run(x,ids,w,n,y);
}
const unsigned* ExpertDispatcher::device_error() const noexcept { return impl_->error.ptr; }
} // namespace shuntmod::parallel
