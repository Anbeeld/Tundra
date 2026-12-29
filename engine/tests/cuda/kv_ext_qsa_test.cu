// SPDX-License-Identifier: MIT
#include "strata/core/kv_ext_snapshot.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/kv_ext_rollback.hpp"
#include "strata/core/kv_kvarn.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/layout.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"%d: %s (%s)\n",__LINE__,#x, \
    cudaGetErrorString(cudaGetLastError())); std::exit(1); } } while (false)

namespace {
constexpr int N=257, H=kCompiledGeometry.n_head, W=H*256, batch=8, cap=2048;
template<class T> struct Buffer {
    T* ptr=nullptr;
    explicit Buffer(size_t n) { CHECK(cudaMallocManaged(&ptr,n*sizeof(T))==cudaSuccess); }
    ~Buffer() { cudaFree(ptr); }
};

float rounded(float x) { return f32_from_f16(f16_from_f32(x)); }

void exercise(int kb, int vb, int tail, bool q4=false, bool mixed=false, bool fp8=false, bool ascending=false) {
    KvExtConfig cfg{kb ? KvExtCodec::KVarN : KvExtCodec::Standard,kb,vb,tail};
    auto state=kv_ext_create(cfg,N,batch);
    CHECK(state);
    auto& s=*state;
    Buffer<float> q(N*W), k(N*512), v(N*512), scratch(batch*32*H*258), out(N*W), single(W);
    Buffer<int> ids(N*cap), steps(N*kStepCount), table(5);
    Buffer<int8_t> codes(320*512);
    Buffer<uint16_t> scales(320*8);
    Buffer<uint8_t> blocks(320*2*144);
    QsaAttnPools p;
    p.ext=&s;
    for (int i=0;i<5;++i) table.ptr[i]=i;
    p.page_table=table.ptr;
    if (q4 && !mixed) p.k_q4=p.v_q4=blocks.ptr;
    else if (!kb) {
        if (mixed) p.v_q4=blocks.ptr;
#ifdef STRATA_KV_FP8
        p.fp8=fp8;
#endif
        p.k_q=p.v_q=codes.ptr;
        p.k_scale=p.v_scale=scales.ptr;
    }
    for (int i=0;i<320*8;++i) scales.ptr[i]=f16_from_f32(0.03125f);
    for (int i=0;i<320*512;++i) codes.ptr[i]=fp8 ? 32+i%40 : int(i%61)-30;
    for (int i=0;i<320*16;++i) {
        auto* b=blocks.ptr+i*18;
        const auto scale=f16_from_f32(0.125f);
        std::memcpy(b,&scale,2);
        for (int j=0;j<16;++j) b[2+j]=uint8_t(i*17+j*13);
    }
    unsigned seed=1;
    auto sample=[&]() { seed=1664525u*seed+1013904223u; return float(int(seed>>16)-32768)/32768; };
    for (int t=0;t<N;++t) {
        for (int i=0;i<W;++i) q.ptr[t*W+i]=sample();
        for (int i=0;i<512;++i) {
            k.ptr[t*512+i]=sample();
            v.ptr[t*512+i]=sample();
        }
        steps.ptr[t*kStepCount+kStepPos]=t;
        steps.ptr[t*kStepCount+kStepWidth]=t+1;
        for (int j=0;j<=t;++j) ids.ptr[t*cap+j]=mixed || fp8 || ascending ? j : t-j;
    }
    auto prompt=[&](int first,int n) {
        CHECK(qsa_ext_prompt(q.ptr+first*W,k.ptr+first*512,v.ptr+first*512,p,ids.ptr+first*cap,
                             steps.ptr+first*kStepCount,cap,64,scratch.ptr,out.ptr+first*W,first,n,batch,nullptr));
        CHECK(cudaDeviceSynchronize()==cudaSuccess);
    };
    auto decode=[&](int t) {
        CHECK(qsa_ext_decode(q.ptr+t*W,p,ids.ptr+t*cap,steps.ptr+t*kStepCount,cap,64,scratch.ptr,single.ptr,1,nullptr));
        CHECK(cudaDeviceSynchronize()==cudaSuccess);
    };
    int first=0;
    float worst=0;
    for (int t : {126,127,128,254,255,256}) {
        prompt(first,t+1-first);
        first=t+1;
        CHECK(s.end==first && s.committed_groups==(kb ? std::max(0,first-tail)/128 : 0));
        decode(t);
        CHECK(!std::memcmp(out.ptr+t*W,single.ptr,W*sizeof(float)));
        std::vector<uint8_t> image;
        std::string error;
        CHECK(kv_ext_save(s,first,image,error));
        auto restored=kv_ext_create(cfg,N,batch);
        CHECK(restored);
        image[0]^=1;
        CHECK(!kv_ext_restore(*restored,first,image,error));
        image[0]^=1;
        CHECK(kv_ext_restore(*restored,first,image,error));
        p.ext=restored.get();
        decode(t);
        CHECK(!std::memcmp(out.ptr+t*W,single.ptr,W*sizeof(float)));
        p.ext=&s;
        const int boundary=kb ? std::max(0,t-tail)/128*128 : std::max(0,t+1-tail);
        for (int h=0;h<2;++h) {
            std::vector<float> keys(N*256), values(N*256);
            for (int j=0;j<=t;++j) {
                if (kb && j<boundary) {
                    const auto offset=(j/128*2+h)*kvarn_tile_bytes(256,kb);
                    const auto voffset=(j/128*2+h)*kvarn_tile_bytes(256,vb);
                    const auto* data=image.data()+sizeof(KvExtHeader)+(t+1-boundary)*2048;
                    CHECK(kv_kvarn_decode_tile_cpu(data+offset,keys.data()+j*256,256,kb));
                    data+=s.committed_groups*2*kvarn_tile_bytes(256,kb);
                    CHECK(kv_kvarn_decode_tile_cpu(data+voffset,values.data()+j*256,256,vb));
                    j+=127;
                    continue;
                }
                for (int d=0;d<256;++d) {
                    const int i=j*512+h*256+d, r=(j/64*2+h)*64+j%64;
                    if (j>=boundary) {
                        keys[j*256+d]=rounded(k.ptr[i]);
                        values[j*256+d]=rounded(v.ptr[i]);
                    } else {
                        const int b=(r*8+d/32)*18;
                        const int packed=blocks.ptr[b+2+d%16];
                        const int nibble=d%32<16 ? packed%16 : packed/16;
                        const auto code=codes.ptr[r*256+d];
                        const float scaled=(fp8 ? kv_fp8_to_f32<true>(uint8_t(code)) : float(code))*0.03125f;
                        keys[j*256+d]=q4 && !mixed ? (nibble-8)*0.125f : scaled;
                        values[j*256+d]=q4 ? (nibble-8)*0.125f : scaled;
                    }
                }
            }
            for (int head=h*H/2;head<(h+1)*H/2;++head) {
                float scores[N], peak=-1e30f, sum=0, ref[256]={};
                for (int j=0;j<=t;++j) {
                    float dot=0;
                    for (int d=0;d<256;++d) dot+=keys[j*256+d]*q.ptr[t*W+head*256+d];
                    scores[j]=dot/16;
                    peak=std::max(peak,scores[j]);
                }
                for (int j=0;j<=t;++j) {
                    float weight=expf(scores[j]-peak);
                    sum+=weight;
                    for (int d=0;d<256;++d) ref[d]+=weight*values[j*256+d];
                }
                for (int d=0;d<256;++d) {
                    float diff=fabsf(single.ptr[head*256+d]-ref[d]/sum);
                    CHECK(diff<=0.00001f);
                    worst=std::max(worst,diff);
                }
            }
        }
        if (kb && t==126+tail) {
            // Group two crosses the seal boundary while group one is still provisional.
            const int start=t+1;
            CHECK(!s.committed_groups);
            CHECK(cudaMemset(s.keys,0xff,2*kvarn_tile_bytes(256,kb))==cudaSuccess);
            CHECK(cudaMemset(s.values,0xff,2*kvarn_tile_bytes(256,vb))==cudaSuccess);
            CHECK(kv_ext_append(s,k.ptr+start*512,v.ptr+start*512,2,nullptr));
            const int* window=steps.ptr+start*kStepCount;
            CHECK(qsa_ext_decode(q.ptr+start*W,p,ids.ptr+start*cap,window,cap,64,
                                 scratch.ptr,out.ptr+start*W,2,nullptr));
            CHECK(qsa_ext_decode(q.ptr+(start+1)*W,p,ids.ptr+(start+1)*cap,window+kStepCount,
                                 cap,64,scratch.ptr,single.ptr,1,nullptr,window));
            CHECK(cudaDeviceSynchronize()==cudaSuccess);
            CHECK(!std::memcmp(single.ptr,out.ptr+(start+1)*W,W*sizeof(float)));
            for (int i=0;i<W;++i) CHECK(std::isfinite(single.ptr[i]));
            CHECK(kv_ext_rollback(s,2));
        }
        if (t==126) {
            Buffer<float> poison(1024);
            std::fill_n(poison.ptr,1024,512.f);
            CHECK(kv_ext_append(s,poison.ptr,poison.ptr,2,nullptr));
            CHECK(s.end==129 && !s.committed_groups);
            CHECK(kv_ext_rollback(s,2) && s.ring_head==127 && s.end==127);
            CHECK(!kv_ext_rollback(s,1));
            CHECK(kv_ext_append(s,k.ptr+127*512,v.ptr+127*512,1,nullptr));
            CHECK(kv_ext_append(*restored,k.ptr+127*512,v.ptr+127*512,1,nullptr));
            decode(127);
            std::vector<float> actual(single.ptr,single.ptr+W);
            p.ext=restored.get();
            decode(127);
            CHECK(!std::memcmp(actual.data(),single.ptr,W*sizeof(float)));
            p.ext=&s;
            CHECK(kv_ext_rollback(s,1));
        }
    }
    std::printf("heads=%d K=%d V=%d q4=%d mixed=%d fp8=%d tail=%d max_abs=%g\n",H,kb,vb,int(q4),int(mixed),int(fp8),tail,worst);
}
}
void session_roundtrip(bool elastic) {
    const auto& g=kCompiledGeometry;
    qsa_ext_config={KvExtCodec::KVarN,6,4};
    qsa_set_kv_elastic(elastic,N);
    CHECK(qsa_kv_elastic()==elastic);
    QsaState st{};
    const auto size=qsa_state_bytes(g,N);
    void* arena=nullptr;
    CHECK(cudaMalloc(&arena,size)==cudaSuccess);
    const auto used=qsa_state_init(g,N,arena,st);
    CHECK(used && used<=size && st.is_kvarn_codec());
    CHECK(qsa_attn_pools(st).ext==st.ext.get());
    qsa_state_zero(st,g,nullptr);
    Buffer<float> data(129*512);
    for (int i=0;i<129*512;++i) data.ptr[i]=(i%47)*0.03125f;
    CHECK(kv_ext_append(*st.ext,data.ptr,data.ptr,129,nullptr));
    CHECK(kv_ext_commit(*st.ext,129,nullptr));
    CHECK(cudaDeviceSynchronize()==cudaSuccess);
    std::string error;
    ConversationKv a,b;
    CHECK(conversation_kv_save(a,st,g,129,true,error));
    CHECK((a.format & kv_type::kSnapshotFlagKvExt) && !a.kv_ext.empty());
    qsa_state_zero(st,g,nullptr);
    CHECK(cudaDeviceSynchronize()==cudaSuccess);
    a.kv_ext[0]^=1;
    CHECK(!conversation_kv_restore(a,st,g,129,true,error));
    a.kv_ext[0]^=1;
    CHECK(conversation_kv_restore(a,st,g,129,true,error));
    CHECK(cudaDeviceSynchronize()==cudaSuccess);
    CHECK(conversation_kv_save(b,st,g,129,true,error));
    CHECK(a.kv_ext==b.kv_ext);
    uint64_t fingerprint=0;
    CHECK(conversation_kv_verify(b,st,g,129,true,fingerprint,error));
    qsa_kv_host_release(st);
    if (elastic) qsa_state_elastic_release(st);
    qsa_set_kv_elastic(false,0);
    CHECK(cudaFree(arena)==cudaSuccess);
    qsa_ext_config={};
}

void slot_windows(int device) {
    const OnDevice on(device);
    qsa_ext_config={KvExtCodec::KVarN,4,4,128};
    struct Slot { int qsa_ord0=0, qsa_alloc=1; QsaState qsa_states[1]{}; };
    Slot a,b;
    Slot* slots[]={&a,&b};
    auto& x=a.qsa_states[0].ext;
    auto& y=b.qsa_states[0].ext;
    x=kv_ext_create(qsa_ext_config,N,batch);
    y=kv_ext_create(qsa_ext_config,N,batch);
    CHECK(x && y && x->device==device && y->device==device);
    CHECK(x->keys!=y->keys && x->values!=y->values && x->ring!=y->ring);
    const int rows[]={0,0,1};
    const int64_t pos[]={255,256,129};
    Buffer<float> q(3*W), data(N*512), out(3*W), ref(3*W), scratch(3*32*H*258);
    Buffer<int> steps(3*kStepCount), ids(3*cap);
    std::fill_n(q.ptr,3*W,0.f);
    QsaAttnSlotPools pools{};
    QsaAttnPoolsRows pr{};
    pr.n=3;
    for (int r=0;r<3;++r) {
        steps.ptr[r*kStepCount+kStepPos]=int(pos[r]);
        steps.ptr[r*kStepCount+kStepWidth]=int(pos[r])+1;
        for (int i=0;i<=pos[r];++i) ids.ptr[r*cap+i]=i;
        pr.p[r].ext=pools.p[r].ext=rows[r] ? y.get() : x.get();
    }
    for (int r : {0,2}) {
        auto& s=*pr.p[r].ext;
        std::fill_n(data.ptr,N*512,r ? -2.f : 1.f);
        CHECK(kv_ext_append(s,data.ptr,data.ptr,int(pos[r]),nullptr));
        CHECK(kv_ext_commit(s,pos[r],nullptr));
        CHECK(cudaMemset(s.values,0xff,2*kvarn_tile_bytes(256,4))==cudaSuccess);
        CHECK(kv_ext_append_steps(s,data.ptr,data.ptr,steps.ptr+r*kStepCount,r ? 1 : 2,nullptr));
        CHECK(cudaDeviceSynchronize()==cudaSuccess);
    }
    const auto shape=qsa_shapes(kCompiledGeometry);
    CHECK(qsa_decode_attn_slots(q.ptr,pools,ids.ptr,steps.ptr,cap,shape,scratch.ptr,out.ptr,3,nullptr));
    qsa_decode_attn_batch_rows(q.ptr,pr,ids.ptr,steps.ptr,cap,shape,scratch.ptr,ref.ptr,3,nullptr);
    CHECK(cudaDeviceSynchronize()==cudaSuccess);
    CHECK(!std::memcmp(out.ptr,ref.ptr,3*W*sizeof(float)));
    for (int i=0;i<3*W;++i) CHECK(fabsf(out.ptr[i]-(i<2*W ? 1.f : -2.f))<1e-5f);
    std::string err;
    const int keep[]={1,1};
    // Enter from GPU 0 even when GPU 1 owns the window. Sealing and
    // snapshot transfers must restore the caller's current device.
    const OnDevice caller(0);
    CHECK(kv_ext_accept_slots(slots,rows,pos,3,keep,nullptr,err));
    int current=-1;
    CHECK(cudaGetDevice(&current)==cudaSuccess && current==0);
    CHECK(x->committed_groups==1 && x->end==256 && y->end==130 && !y->committed_groups);
    std::vector<uint8_t> before,after;
    CHECK(kv_ext_save(*y,130,before,err));
    CHECK(kv_ext_save(*x,256,after,err));
    CHECK(cudaGetDevice(&current)==cudaSuccess && current==0);
    const int reject[]={0,0};
    CHECK(kv_ext_accept_slots(slots,rows+1,pos+1,1,reject,nullptr,err));
    CHECK(x->committed_tokens==256 && x->end==256);
    kv_ext_reset(*x);
    CHECK(!x->committed_groups && !x->committed_tokens && !x->end && !x->ring_head);
    CHECK(kv_ext_restore(*x,256,after,err));
    CHECK(cudaGetDevice(&current)==cudaSuccess && current==0);
    CHECK(kv_ext_save(*y,130,after,err) && before==after);
    qsa_ext_config={};
    std::printf("device=%d slot partial/zero acceptance and isolation passed\n",device);
}

int main() {
    int devices=0;
    CHECK(cudaGetDeviceCount(&devices)==cudaSuccess);
    for (int device=0;device<std::min(2,devices);++device) {
        slot_windows(device);
        if (device) {
            const OnDevice on(device);
            exercise(4,4,128);
        }
    }
    // Simulate a spill request arriving after the CLI capability check.
    qsa_ext_config={KvExtCodec::KVarN,4,4};
    qsa_set_kv_resident(qsa_kv_resident_min());
    QsaState streamed{};
    const auto cells=2*qsa_kv_resident_min();
    void* arena=nullptr;
    CHECK(cudaMalloc(&arena,qsa_state_bytes(kCompiledGeometry,cells))==cudaSuccess);
    CHECK(qsa_state_init(kCompiledGeometry,cells,arena,streamed)==0);
    CHECK(streamed.kv_mode==1 && !streamed.ext);
    CHECK(cudaFree(arena)==cudaSuccess);
    qsa_set_kv_resident(0);
    session_roundtrip(false);
    session_roundtrip(true);
    for (int tail : {0,128}) {
        exercise(4,4,tail);
        exercise(6,6,tail);
        exercise(6,4,tail);
    }
    // Ascending selections exercise shared prompt rows, including codes spanning words.
    for (int kb=2;kb<=8;++kb)
        for (int vb=2;vb<=8;++vb)
            if (kv_ext_kvarn_pair_compiled(kb,vb))
                for (int tail : {0,128}) exercise(kb,vb,tail,false,false,false,true);
    exercise(0,0,128);
    exercise(0,0,128,true);
    exercise(0,0,128,true,true);
#ifdef STRATA_KV_FP8
    exercise(0,0,128,false,false,true);
#endif
}
