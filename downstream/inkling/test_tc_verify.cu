// MIT License, Copyright (c) 2026 alesha-pro
// A non-linear tree must agree with committing and attending to each
// ancestor chain in isolation. Include tile, slice and long-context edges.
#include "ink_attn_tc.cuh"
#include <random>
#include <vector>
using namespace strata::ink;
namespace {
constexpr int N=12, Cap=65536, H=kInkHeads, C=kInkKVDim;
constexpr int Q=H*kInkHeadDim, R=H*(kInkRelExtent+1), S=H*tcattn::kSlots;
template<class T> T* alloc(size_t n) {
    T* p=nullptr;
    INK_CK(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}
struct Case {
    cudaStream_t st=nullptr;
    InkKvVisitDesc kv_desc[1]{};
    int tree_cap=N;
    float *d_stage_k=alloc<float>(N*C), *d_stage_v=alloc<float>(N*C);
    float *d_k=alloc<float>(N*C), *d_v=alloc<float>(N*C);
    float *d_q=alloc<float>(N*Q), *d_rel_table=alloc<float>(N*R), *d_sinks=alloc<float>(N*H);
    int *d_pos=alloc<int>(N);
    uint8_t *d_tree_anc=alloc<uint8_t>(N*8), *d_tree_anc32=nullptr, *d_tree_dep=alloc<uint8_t>(N);
    float *d_attn_pm=alloc<float>(N*S), *d_attn_pl=alloc<float>(N*S), *d_attn_po=alloc<float>(N*S*128);
    bool tc_rule_possible() const { return true; }
};
}
int main() {
    Case r;
    auto& kv=r.kv_desc[0];
    kv.cap_pos=kv.dev_cap=Cap;
    kv.kv_fmt=1;
    kv.k_f8=alloc<uint8_t>(Cap*C); kv.v_f8=alloc<uint8_t>(Cap*C);
    kv.k_sc=alloc<float>(Cap*kInkKVHeads); kv.v_sc=alloc<float>(Cap*kInkKVHeads);
    std::mt19937 rng(333);
    auto fill=[&](float* x,int n) {
        for(int i=0;i<n;i++) x[i]=(int(rng()%4097)-2048)/1024.f;
    };
    fill(r.d_q,N*Q); fill(r.d_rel_table,N*R); fill(r.d_sinks,N*H);
    fill(r.d_stage_k,N*C); fill(r.d_stage_v,N*C);
    for(int i=0;i<Cap*kInkKVHeads;i++) kv.k_sc[i]=kv.v_sc[i]=0.007f;
    for(int i=0;i<Cap*C;i++) {
        kv.k_f8[i]=(i*71u%120u) | ((i&2u)<<6);
        kv.v_f8[i]=(i*37u%120u) | ((i&4u)<<5);
    }
    const int parent[N]={-1,0,0,2,1,4,3,6,5,8,9,10};
    float* got=alloc<float>(N*Q);
    float* want=alloc<float>(N*Q);
    int count=0;
    for(int start:{1,29,31,32,125,127,128,1021,5247,65528}) {
        for(int i=0;i<N;i++) {
            int d=parent[i]<0?0:r.d_tree_dep[parent[i]]+1;
            r.d_tree_dep[i]=d;
            r.d_pos[i]=start+d;
            for(int p=i;p>=0;p=parent[p]) r.d_tree_anc[i*8+d--]=p;
        }
        if(!tcattn::try_tree_tc(r,0,N,0)) return 2;
        tcattn::merge(0,r.d_attn_pm,r.d_attn_pl,r.d_attn_po,nullptr,got,nullptr,r.d_pos,false,Cap,N);
        INK_CK(cudaDeviceSynchronize());
        for(int i=0;i<N;i++) {
            for(int d=0;d<=r.d_tree_dep[i];d++) {
                const int p=r.d_tree_anc[i*8+d];
                k_ink_kv_write<<<kInkKVHeads,128>>>(r.d_stage_k+p*C,r.d_stage_v+p*C,nullptr,0,r.d_pos+p,kv,1);
            }
            if(!tcattn::launch(0,r.d_q+i*Q,r.d_rel_table+i*R,r.d_sinks+i*H,kv,nullptr,0,
                               r.d_pos+i,nullptr,nullptr,nullptr,nullptr,0,
                               r.d_attn_pm,r.d_attn_pl,r.d_attn_po,1,0,0,2,2,true)) return 3;
            tcattn::merge(0,r.d_attn_pm,r.d_attn_pl,r.d_attn_po,nullptr,want+i*Q,nullptr,r.d_pos+i,false,Cap,1);
            INK_CK(cudaDeviceSynchronize());
            for(int j=0;j<Q;j++) if(got[i*Q+j]!=want[i*Q+j]) {
                std::fprintf(stderr,"tree start=%d row=%d dim=%d got=%g want=%g\n",start,i,j,got[i*Q+j],want[i*Q+j]);
                return 4;
            }
            ++count;
        }
    }
    std::printf("PASS %d FP8 target rows, %d channels per row\n",count,Q);
}
