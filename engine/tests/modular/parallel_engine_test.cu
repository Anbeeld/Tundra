// SPDX-License-Identifier: MIT
// parallel_engine_test ranks [bf16.gguf byte_offset q6_k.gguf byte_offset]
// File mode reads only output.weight [120832,3072]. Both modes generate
// 4096 independent input rows per format on device; no model runner needed.
#include "shuntmod/core/execution_config.hpp"
#include "shuntmod/parallel/ep_dispatch.cuh"
#include "shuntmod/parallel/split_kv.hpp"
#include "strata/mgpu/placement.hpp"
#include "../../src/comm/uniep.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
using namespace shuntmod::parallel;
using shuntmod::core::ExecutionConfig;
using shuntmod::core::ParallelMode;
#define CK(x) strata::tp::check((x),#x)
void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<class T> struct Buffer {
    T* ptr{};
    int dev{};
    Buffer() = default;
    Buffer(size_t n,int d) { init(n,d); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void init(size_t n,int d) {
        strata::tp::Restore guard;
        dev=d;
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&ptr,n*sizeof(T)));
    }
    void put(const T* src,size_t n) {
        strata::tp::Restore guard;
        CK(cudaSetDevice(dev));
        CK(cudaMemcpy(ptr,src,n*sizeof(T),cudaMemcpyHostToDevice));
        // A pageable upload may return after staging, before the DMA ends.
        // The nonblocking graph stream has no dependency on stream zero.
        CK(cudaStreamSynchronize(nullptr));
    }
    std::vector<T> get(size_t n) {
        strata::tp::Restore guard;
        CK(cudaSetDevice(dev));
        std::vector<T> v(n);
        CK(cudaMemcpy(v.data(),ptr,n*sizeof(T),cudaMemcpyDeviceToHost));
        return v;
    }
    ~Buffer() {
        if (!ptr) return;
        int prev=0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        cudaFree(ptr);
        cudaSetDevice(prev);
    }
};

float time_us(Graph& graph, cudaStream_t s, int repeats=100) {
    cudaEvent_t a{},b{};
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i=0; i<8; ++i) graph.replay(s);
    CK(cudaEventRecord(a,s));
    for (int i=0; i<repeats; ++i) graph.replay(s);
    CK(cudaEventRecord(b,s));
    CK(cudaEventSynchronize(b));
    float ms=0;
    CK(cudaEventElapsedTime(&ms,a,b));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return 1000*ms/repeats;
}

ExecutionConfig config(int tp,int ep) {
    ExecutionConfig c;
    c.tp_degree=tp;
    c.ep_degree=ep;
    c.parallel_mode=tp>1 && ep>1 ? ParallelMode::Hybrid : tp>1 ? ParallelMode::TP :
                    ep>1 ? ParallelMode::EP : ParallelMode::Single;
    return c;
}

void test_plans(int n) {
    constexpr int cols=1280, rows=13;
    for (int type : {1,30,2,3,6,7,8,10,11,12,13,14,18,20,21,23,39}) {
        const size_t stride=row_bytes(type,cols);
        std::vector<unsigned char> original(rows*stride);
        for (size_t i=0; i<original.size(); ++i) original[i]=static_cast<unsigned char>((i*13)^(i>>8));
        for (auto axis : {Axis::RowParallel,Axis::ColumnParallel}) {
            std::vector<unsigned char> image(original.size());
            size_t offset=0;
            for (int i=0; i<n; ++i) {
                auto plan=ShardPlan::make(type,rows,cols,axis,i,n);
                require(plan.slice.first==offset,"noncontiguous shard");
                offset+=plan.slice.count;
                std::vector<unsigned char> shard(plan.bytes);
                require(copy_shard(shard.data(),plan.bytes,original.data(),type,rows,cols,axis,plan.slice)
                        ==plan.bytes,"wrong shard bytes");
                if (axis==Axis::ColumnParallel)
                    std::memcpy(image.data()+plan.slice.first*stride,shard.data(),plan.bytes);
                else for (int r=0; r<rows; ++r)
                    std::memcpy(image.data()+r*stride+row_bytes(type,plan.slice.first),
                                shard.data()+r*(plan.bytes/rows),plan.bytes/rows);
            }
            require(image==original,"GGUF shard roundtrip");
        }
    }
    bool rejected=false;
    try { (void)row_bytes(14,255); } catch (const std::invalid_argument&) { rejected=true; }
    require(rejected,"partial block accepted");
    auto plan=SuperblockPrefill::plan(57600,57600,2048,32,1u<<25,
        [](int n,int tile,void*) -> size_t { return size_t(n)*32+tile*256; },nullptr);
    require(plan.logical_rows==57600 && plan.tile_rows<=2048,"57.6k prefill plan");
    const Topology grid(config(2,2)), overlay(config(4,4));
    require(grid.size()==4 && grid.ep_group(1).rank[1]==3 && grid.tp_group(2).rank[1]==3,
            "hybrid grid");
    require(overlay.size()==4 && overlay.tp_group().size==4 && overlay.ep_group().size==4,
            "shared TP/EP mesh");
    auto bad=config(2,1);
    bad.device_ids={1,1};
    rejected=false;
    try { Topology invalid(bad); } catch (const std::invalid_argument&) { rejected=true; }
    require(rejected,"duplicate device accepted");
    strata::mgpu::Placement p;
    using Tier=strata::mgpu::Tier;
    p.ok=true;
    p.tiers={{Tier::Primary,0},{Tier::Peer,1},{Tier::PinnedRam,-1},{Tier::Ssd,-1}};
    p.tier_of={0,0,1,1,1,0,2,3};
    auto map=expert_map(p,1,4);
    require(map[0].rank==1 && map[1].rank==0 && map[2].rank==-1 && map[3].rank==-1,
            "mgpu placement");
    p.tiers[0].device=1;
    p.tiers[1].device=3;
    map=expert_map(p,1,4,grid.ep_group(1));
    require(map[0].rank==1 && map[1].rank==0,"hybrid EP placement");
    struct Store {
        int rank;
        int slot(int layer,int expert) const { return layer==2 && expert==rank ? 7 : -1; }
    } a{0},b{1};
    Store* stores[]={&a,&b};
    map=resident_expert_map(stores,2,2,4);
    require(map[0].rank==0 && map[1].rank==1 && map[1].local==7 && map[2].rank==-1,
            "tiered residency");
}

void collectives(ParallelismEngine& e, RankGroup g) {
    const int n=g.size;
    const auto& topo=e.topology();
    CK(cudaSetDevice(topo.device(g.rank[0])));
    auto s=e.stream(g.rank[0]);
    constexpr int size=131072, shard=32771;
    Buffer<float> values[4];
    Buffer<unsigned char> packets[4];
    float* v[4]{};
    void* p[4]{};
    constexpr int bytes=57600*32+7;
    for (int i=0; i<n; ++i) {
        const int d=topo.device(g.rank[i]);
        values[i].init(size,d);
        packets[i].init(bytes,d);
        v[i]=values[i].ptr;
        p[i]=packets[i].ptr;
    }
    std::vector<unsigned char> host(bytes);
    for (int i=0; i<bytes; ++i) host[i]=static_cast<unsigned char>(i+i/257);
    for (Algorithm alg : {Algorithm::Direct,Algorithm::Butterfly}) {
        const char* name=alg==Algorithm::Direct ? "direct" : "butterfly";
        Graph reduce,gather;
        if (n>1) {
            reduce.capture(s,[&]{ e.all_reduce(g,v,size,alg); });
            gather.capture(s,[&]{ e.all_gather(g,p,shard,alg); });
        }
        for (int replay=0; replay<3; ++replay) {
            std::vector<float> input(size);
            for (int i=0; i<n; ++i) {
                for (int j=0; j<size; ++j) input[j]=float(i+1+replay+(j%13));
                values[i].put(input.data(),size);
                std::vector<unsigned char> local(n*shard,0);
                std::copy_n(host.data()+i*shard,shard,local.data()+i*shard);
                packets[i].put(local.data(),local.size());
            }
            if (n>1) { reduce.replay(s); gather.replay(s); }
            else { e.all_reduce(g,v,size,alg); e.all_gather(g,p,shard,alg); }
            CK(cudaStreamSynchronize(s));
            for (int i=0; i<n; ++i) {
                auto got=values[i].get(size);
                for (int j=0; j<size; ++j) require(got[j]==float(n*(n+1)/2+n*(replay+j%13)),
                                                   "all-reduce mismatch");
                auto image=packets[i].get(n*shard);
                require(std::equal(image.begin(),image.end(),host.begin()),"all-gather mismatch");
            }
        }
        if (n>1) {
            std::vector<float> zero(size,0);
            for (int i=0; i<n; ++i) values[i].put(zero.data(),size);
            const float us=time_us(reduce,s);
            const float transfers=alg==Algorithm::Direct ? n-1.f : n==4 ? 2.f : 1.f;
            std::printf("TP=%d %s reduce=%g us payload=%g GB/s outbound/rank=%g GB/s gather=%g us\n",
                        n,name,us,size*4/(1000*us),transfers*size*4/(1000*us),time_us(gather,s));
        }
    }
    if (n>1) {
        Graph relay;
        relay.capture(s,[&]{ e.relay_prefill(g,p,bytes); });
        for (int rep=0; rep<8; ++rep) {
            for (auto& byte : host) byte^=static_cast<unsigned char>(rep+1);
            packets[0].put(host.data(),bytes);
            relay.replay(s);
            CK(cudaStreamSynchronize(s));
            for (int i=1; i<n; ++i) {
                auto got=packets[i].get(bytes);
                const auto at=std::mismatch(got.begin(),got.end(),host.begin()).first-got.begin();
                if (at!=bytes) throw std::runtime_error("striped relay rank "+std::to_string(i)+
                    " replay "+std::to_string(rep)+" byte "+std::to_string(at));
            }
        }
    }
}

__global__ void skew_rank() {
    const auto start=clock64();
    while (clock64()-start<5000000ull) __nanosleep(256);
}

void hybrid_race(ParallelismEngine& e) {
    constexpr int size=131072, large=64*3072;
    Buffer<float> t[4],p[4];
    float* tp[4]{}, *ep[4]{};
    const auto& topo=e.topology();
    for (int r=0;r<4;++r) {
        t[r].init(large,topo.device(r));
        p[r].init(large,topo.device(r));
        tp[r]=t[r].ptr;
        ep[(r%2)*2+r/2]=p[r].ptr;
    }
    int corrupt=0;
    for (int it=0;it<=20;++it) {
        const int n=it==20 ? large : size;
        for (int r=0;r<4;++r) {
            t[r].put(std::vector<float>(n,float(r%2+1)*(r<2 ? 1 : 10)).data(),n);
            p[r].put(std::vector<float>(n,float(100*(r+1))).data(),n);
        }
        CK(cudaSetDevice(topo.device(2)));
        skew_rank<<<1,1,0,e.stream(2)>>>();
        CK(cudaPeekAtLastError());
        e.all_reduce(topo.tp_group(0),tp,n);
        e.all_reduce(topo.tp_group(2),tp+2,n);
        e.all_reduce(topo.ep_group(0),ep,n);
        e.all_reduce(topo.ep_group(1),ep+2,n);
        bool bad=false;
        for (int r=0;r<4;++r) {
            CK(cudaSetDevice(topo.device(r)));
            CK(cudaStreamSynchronize(e.stream(r)));
            for (auto v:t[r].get(n)) bad |= v!=(r<2 ? 3.f : 30.f);
            for (auto v:p[r].get(n)) bad |= v!=(r%2 ? 600.f : 400.f);
        }
        if (it==20) require(!bad,"64-token prefill after scratch growth");
        else corrupt+=bad;
    }
    std::printf("HYBRID_RACE_SUMMARY corrupt_iters=%d/20 large=%d\n",corrupt,large);
    require(!corrupt,"cross-group overwrite");
}

void exchange_graph(ParallelismEngine& e) {
    const int ranks=e.topology().size();
    if (ranks==1) return;
    constexpr int width=17, rows=3, v=width*rows, m=rows*2;
    Buffer<float> box[4],values(v*ranks,0),stats(m*ranks,0);
    float* inbox[4]{};
    for (int r=0;r<ranks;++r) { box[r].init((v+m)*ranks,r); inbox[r]=box[r].ptr; }
    auto s=e.stream(0);
    Graph graph;
    CK(cudaSetDevice(1));
    try {
        graph.capture(s,[&]{ CK(cudaSetDevice(1)); throw std::logic_error("rollback"); });
        require(false,"missing capture exception");
    } catch (const std::logic_error&) {}
    cudaStreamCaptureStatus status;
    CK(cudaStreamIsCapturing(s,&status));
    require(status==cudaStreamCaptureStatusNone,"capture not rolled back");
    for (int rep=0;rep<2;++rep) {
        graph.capture(s,[&]{ CK(exchange_softmax(values.ptr,stats.ptr,0,ranks,width,rows*ranks,inbox,s)); });
        std::vector<float> data(v*ranks),md(m*ranks);
        for (int i=0;i<v*ranks;++i) data[i]=float(i+rep);
        for (int i=0;i<m*ranks;++i) md[i]=float(-i-rep);
        values.put(data.data(),data.size()); stats.put(md.data(),md.size());
        graph.replay(s);
        CK(cudaStreamSynchronize(s));
        graph.reset();
        int device;
        CK(cudaGetDevice(&device));
        require(device==1 && !graph,"graph reset/device restore");
        for (int r=0;r<ranks;++r) {
            auto packet=box[r].get(v+m);
            require(std::equal(packet.begin(),packet.begin()+v,data.begin()+r*v) &&
                    std::equal(packet.begin()+v,packet.end(),md.begin()+r*m),"graph softmax packet");
        }
    }
    CK(cudaSetDevice(0));
    std::printf("exchange_softmax graph PASS ranks=%d\n",ranks);
}

void split_kv(ParallelismEngine& e, RankGroup g) {
    constexpr int width=64, rows=3, heads=2, queries=rows*heads;
    constexpr int stride=queries*(width+2);
    const int n=g.size;
    Buffer<float> parts[4], stats[4], box[4];
    void* packets[4]{};
    for (int i=0; i<n; ++i) {
        const int dev=e.topology().device(g.rank[i]);
        parts[i].init(queries*2*width,dev);
        stats[i].init(queries*4,dev);
        box[i].init(n*stride,dev);
        packets[i]=box[i].ptr;
        std::vector<float> v(queries*2*width), st(queries*4);
        for (int q=0; q<queries; ++q) for (int j=0; j<2; ++j) {
            const int at=q*2+j;
            st[at*2]=float(i+2*j-4);
            st[at*2+1]=(q==0 || (q==1 && i)) ? 0.f : float(j+1);
            for (int h=0; h<width; ++h) v[at*width+h]=st[at*2+1] ?
                (i+1+j+h%5)*st[at*2+1] : NAN;
        }
        parts[i].put(v.data(),v.size());
        stats[i].put(st.data(),st.size());
        CK(cudaSetDevice(dev));
        CK(pack_softmax(parts[i].ptr,stats[i].ptr,2,width,queries,box[i].ptr+i*stride,e.stream(g.rank[i])));
        CK(cudaStreamSynchronize(e.stream(g.rank[i])));
    }
    const int root=e.topology().device(g.rank[0]);
    CK(cudaSetDevice(root));
    auto s=e.stream(g.rank[0]);
    Buffer<float> out(queries*width,root),sink(2,root);
    const float sinks[]={-2.f,0.f};
    sink.put(sinks,2);
    Graph graph;
    graph.capture(s,[&] {
        e.all_gather(g,packets,stride*sizeof(float));
        CK(merge_softmax(box[0].ptr,n,width,heads,rows,sink.ptr,out.ptr,s));
    });
    std::vector<float> before;
    for (int rep=0; rep<3; ++rep) {
        graph.replay(s);
        CK(cudaStreamSynchronize(s));
        auto got=out.get(queries*width);
        if (rep) require(got==before,"nondeterministic split KV");
        before=got;
        for (int q=0; q<queries; ++q) for (int h=0; h<width; ++h) {
            double sum=0,den=std::exp(double(sinks[q/rows]));
            for (int i=0; i<n; ++i) for (int j=0; j<2; ++j) {
                if (q==0 || (q==1 && i)) continue;
                const double w=std::exp(double(i+2*j-4))*(j+1);
                sum+=w*(i+1+j+h%5);
                den+=w;
            }
            require(std::abs(got[((q%rows)*heads+q/rows)*width+h]-sum/den)<3e-6,"split KV LSE");
        }
    }
}

__global__ void expert_rows(ExpertBatch b) {
    if (blockIdx.x>=*b.count) return;
    const auto r=b.routes[blockIdx.x];
    for (int i=threadIdx.x; i<b.width; i+=blockDim.x) {
        const auto& p=b.packets[(r.token*b.width+i)/32];
        float v=float(p.codes[i%32])*p.scale;
        b.slots[(r.token*b.top_k+r.slot)*b.width+i]=__fmaf_rn(v,float(r.expert+1),float(r.local+b.rank));
    }
}
void execute(void*,const ExpertBatch& b,cudaStream_t s) {
    expert_rows<<<b.tokens*b.top_k,128,0,s>>>(b);
}
void cold(void* context,shuntmod::experts::TieredExpertStore*,const CpuBatch& b) noexcept {
    ++*static_cast<std::atomic<int>*>(context);
    for (int i=0; i<b.tokens*b.top_k; ++i) if (b.ids[i]>=0)
        for (int h=0; h<b.width; ++h) b.slots[i*b.width+h]=b.input[i/b.top_k*b.width+h]*3.f;
}
void ep(ParallelismEngine& e, RankGroup g, bool cpu) {
    constexpr int n=13,w=96,k=4;
    const int root=e.topology().device(g.rank[0]);
    CK(cudaSetDevice(root));
    auto s=e.stream(g.rank[0]);
    ExpertConfig cfg{n,k,w,expert_map(strata::comm::uniep::Placement::blocks(16,g.size)),execute};
    std::atomic<int> calls{0};
    if (cpu) { cfg.owners[0]={-1,0}; cfg.cpu=cold; cfg.context=&calls; }
    auto dispatch=e.prepare_experts(g,cfg);
    Buffer<float> x(n*w,root),weights(n*k,root),out(n*w,root);
    Buffer<int32_t> ids(n*k,root);
    std::vector<float> in(n*w),wt(n*k);
    std::vector<int32_t> id(n*k);
    for (int i=0; i<n*k; ++i) wt[i]=float(i%k+1)/16;
    weights.put(wt.data(),n*k);
    Graph graph;
    graph.capture(s,[&]{ dispatch->run(x.ptr,ids.ptr,weights.ptr,n,out.ptr); });
    for (int rep=0; rep<4; ++rep) {
        for (int i=0; i<n*w; ++i)
            in[i]=i<32 ? 0.f : float((i*37+rep*31)%211-105)/64;
        for (int i=0; i<n*k; ++i) id[i]=i<k ? -1 : ((i/k)*3+(i%k)*5+rep)%16;
        id[k]=0;
        id[k+1]=1;
        if (rep==2) std::replace(id.begin(),id.end(),0,1);
        x.put(in.data(),n*w);
        ids.put(id.data(),n*k);
        const int before=calls.load();
        graph.replay(s);
        CK(cudaStreamSynchronize(s));
        require(calls.load()==before+int(cpu && rep!=2),"wrong cold callback count");
        auto got=out.get(n*w);
        unsigned error=1;
        CK(cudaMemcpy(&error,dispatch->device_error(),sizeof(error),cudaMemcpyDeviceToHost));
        require(!error,"EP unexpected device error");
        for (int i=0; i<n*w; ++i) {
            float peak=0;
            for (int j=0; j<32; ++j) peak=std::max(peak,std::abs(in[i/32*32+j]));
            const float scale=peak/127.f;
            const float val=scale==0 ? 0.f : std::nearbyint(in[i]/scale)*scale;
            float ref=0;
            for (int j=0; j<k; ++j) {
                const int idx=i/w*k+j, expert=id[idx];
                if (expert<0) continue;
                const auto loc=cfg.owners[expert];
                const float y=loc.rank<0 ? in[i]*3 : std::fma(val,float(expert+1),float(loc.local+loc.rank));
                ref=std::fma(wt[idx],y,ref);
            }
            require(got[i]==ref,"EP Q8 packet or ordered slot mismatch");
        }
    }
    std::printf("EP=%d CPU=%d graph=%g us\n",g.size,int(cpu),time_us(graph,s,40));
    id[0]=16;
    ids.put(id.data(),n*k);
    graph.replay(s);
    CK(cudaStreamSynchronize(s));
    unsigned error=0;
    CK(cudaMemcpy(&error,dispatch->device_error(),sizeof(error),cudaMemcpyDeviceToHost));
    require(error==1 && std::isnan(out.get(1)[0]),"EP invalid route");
}

// Fixed addresses, fresh activations on every graph replay.
__global__ void advance(unsigned* step) { ++*step; }
__global__ void inputs(unsigned* step, char* data, int type, int width, size_t pitch) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=8*width) return;
    const int col=i%width, lane=col&31;
    unsigned seed=*step*8*width+i;
    seed=(seed^(seed>>16))*0x7feb352du;
    seed=(seed^(seed>>15))*0x846ca68bu;
    seed^=seed>>16;
    auto* row=data+(i/width)*pitch;
    const float v=float(int(seed&65535)-32768)/16384.f;
    if (type==30) { reinterpret_cast<float*>(row)[col]=v; return; }
    float peak=fabsf(v);
    for (int d=16; d; d>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
    const float scale=peak/127.f;
    int q=scale>0 ? __float2int_rn(v/scale) : 0;
    reinterpret_cast<int8_t*>(row)[col]=static_cast<int8_t>(q);
    for (int d=16; d; d>>=1) q+=__shfl_xor_sync(0xffffffffu,q,d);
    if (!lane) {
        auto* scales=reinterpret_cast<float*>(row+width);
        scales[col/32]=scale;
        scales[width/32+col/32]=q*scale;
    }
}

struct Best { float value; int id; };
__device__ Best better(Best a,Best b) {
    return b.value>a.value || (b.value==a.value && b.id<a.id) ? b : a;
}
__device__ Best warp_best(Best a) {
    for (int d=16; d; d>>=1)
        a=better(a,{__shfl_xor_sync(0xffffffffu,a.value,d),__shfl_xor_sync(0xffffffffu,a.id,d)});
    return a;
}
__global__ void compare_head(const float* ref,const float* dense,const float* sparse,int vocab,
                             unsigned* counts) {
    __shared__ Best exact[8],ranked[8];
    const int t=blockIdx.x,j=threadIdx.x;
    Best a={-INFINITY,vocab},b=a;
    int bad=0;
    for (int i=j; i<vocab; i+=256) {
        const int idx=t*vocab+i;
        const float r=ref[idx],v=sparse[idx];
        bad+=!isfinite(r) || !isfinite(v) || __float_as_uint(r)!=__float_as_uint(dense[idx]);
        a=better(a,{r,i});
        b=better(b,{v,i});
    }
    if (bad) atomicAdd(counts+1,unsigned(bad));
    a=warp_best(a);
    b=warp_best(b);
    if (!(j&31)) { exact[j/32]=a; ranked[j/32]=b; }
    __syncthreads();
    if (!j) {
        for (int w=1; w<8; ++w) {
            a=better(a,exact[w]);
            b=better(b,ranked[w]);
        }
        if (a.id==b.id && __float_as_uint(a.value)==__float_as_uint(b.value)) atomicAdd(counts,1u);
    }
}

void head(ParallelismEngine& e,int type,const char* path,size_t offset) {
    auto g=e.topology().tp_group();
    auto s=e.stream();
    const int dev=e.topology().device(0);
    CK(cudaSetDevice(dev));
    const int width=path ? 3072 : 256, vocab=path ? 120832 : 2048;
    const size_t pitch=head_input_bytes(type,width), bytes=row_bytes(type,width)*vocab;
    Buffer<char> weights(bytes,dev),x(8*pitch,dev);
    Buffer<float> ref(8*vocab,dev),dense(8*vocab,dev),sparse(8*vocab,dev);
    Buffer<unsigned> counters(3,dev);
    {
        std::vector<char> w(bytes);
        if (path) {
            std::ifstream file(path,std::ios::binary);
            require(bool(file.seekg(offset).read(w.data(),std::streamsize(bytes))),"cannot read head matrix");
        } else {
            unsigned random=71;
            for (auto& b : w) {
                random=random*1664525u+1013904223u;
                b=static_cast<char>(random>>24);
            }
            if (type==30) {
                for (size_t i=1; i<bytes; i+=2) w[i]=char((w[i]&128)|0x3c);
            } else {
                for (size_t i=208; i<bytes; i+=210) { w[i]=0; w[i+1]=0x0c; }
            }
        }
        weights.put(w.data(),bytes);
    }
    HeadOptions options;
    options.screen=HeadScreenMode::Q8Row;
    auto projection=e.prepare_head(g,weights.ptr,type,width,vocab,options);
    CK(cudaMemsetAsync(counters.ptr,0,3*sizeof(unsigned),s));
    CK(cudaStreamSynchronize(s));
    Graph check,bench;
    auto greedy=[&]{ projection->run(x.ptr,sparse.ptr,8,1,s); };
    check.capture(s,[&] {
        advance<<<1,1,0,s>>>(counters.ptr+2);
        inputs<<<8*width/128,128,0,s>>>(counters.ptr+2,x.ptr,type,width,pitch);
        head_product(type,weights.ptr,x.ptr,ref.ptr,width,vocab,8,s);
        projection->run(x.ptr,dense.ptr,8,0,s);
        greedy();
        compare_head<<<8,256,0,s>>>(ref.ptr,dense.ptr,sparse.ptr,vocab,counters.ptr);
    });
    for (int i=0; i<512; ++i) check.replay(s);
    CK(cudaStreamSynchronize(s));
    const auto c=counters.get(3);
    // Identity of every finite FP32 logit is stronger than a numerical KL
    // threshold. Never compare a pruned sentinel distribution to a dense one.
    std::printf("TP=%d %s %dx%d %s top1+score=%u/4096 full_logits_bit_mismatches=%u steps=%u\n",
                g.size,type==30 ? "BF16" : "Q6_K",width,vocab,path ? "GGUF" : "synthetic",c[0],c[1],c[2]);
    require(c[0]==4096 && !c[1] && c[2]==512,"vocabulary head parity");
    bench.capture(s,greedy);
    std::vector<float> samples;
    for (int i=0; i<11; ++i) {
        if (i) {
            advance<<<1,1,0,s>>>(counters.ptr+2);
            inputs<<<8*width/128,128,0,s>>>(counters.ptr+2,x.ptr,type,width,pitch);
        }
        samples.push_back(time_us(bench,s,32));
    }
    const float repeat=samples.front();
    std::sort(samples.begin(),samples.end());
    std::printf("TP=%d %s full KL=0 certified M=8 min/median/max=%g/%g/%g us last_check_batch=%g us\n",
                g.size,type==30 ? "BF16" : "Q6_K",samples.front(),samples[5],samples.back(),repeat);
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=2 && argc!=6) throw std::invalid_argument("ranks [bf16_path offset q6k_path offset]");
    const int n=std::stoi(argv[1]);
    require(n==1 || n==2 || n==4,"ranks must be 1, 2 or 4");
    test_plans(n);
    int count=0;
    const auto status=cudaGetDeviceCount(&count);
    if (status==cudaErrorNoDevice || (status==cudaSuccess && count<n)) return 77;
    CK(status);
    {
        ParallelismEngine e(config(n,1));
        collectives(e,e.topology().tp_group());
        exchange_graph(e);
        split_kv(e,e.topology().tp_group());
        head(e,30,argc==6 ? argv[2] : nullptr,argc==6 ? std::stoull(argv[3]) : 0);
        head(e,14,argc==6 ? argv[4] : nullptr,argc==6 ? std::stoull(argv[5]) : 0);
    }
    {
        auto cfg=config(1,n);
        for (int i=n-1; i>=0; --i) cfg.device_ids.push_back(i);
        ParallelismEngine e(cfg);
        ep(e,e.topology().ep_group(),false);
    }
    if (n==4) {
        ParallelismEngine grid(config(2,2));
        hybrid_race(grid);
        collectives(grid,grid.topology().tp_group(2));
        ep(grid,grid.topology().ep_group(1),true);
        ParallelismEngine overlay(config(4,4));
        ep(overlay,overlay.topology().ep_group(),true);
    }
    std::printf("PASS parallel_engine_test ranks=%d\n",n);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL parallel_engine_test: %s\n",e.what());
    return 1;
}
