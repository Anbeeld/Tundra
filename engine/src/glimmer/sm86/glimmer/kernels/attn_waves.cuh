#pragma once
// Attention over more KV splits than the partial-softmax workspace holds.
// A 256K context has up to a thousand splits per row and head, 8 GiB of
// records for a wide prefill. Take the splits in waves instead and fold
// each wave into record zero, a running (max, mass, numerator) triple.
#include "attn_prep.cuh"
#include <math_constants.h>
#include <stdexcept>

namespace glimmer::target {
struct Waves {
    int splits,room; // total, and per wave
    int merged,stride; // records left for combine() per row and head
};
// Keep split width invariant across M and bucket transitions; fold splits in
// ordered waves whenever the split count exceeds workspace room or combine()'s
// 1024-split shared table.
inline Waves waves(Cache c,int rows,int& chunk){
    int room=c.cells/(rows*c.heads);
    if(room<2)throw std::invalid_argument("attention workspace");
    int n=splits(c,chunk);
    if(n<=room&&n<=1024)return {n,n,n,n};
    int per_wave=room-1;
    if(per_wave>1024)per_wave=1024;
    return {n,per_wave,1,room};
}
// Ordered FP32 prefix-max recurrence matching combine() bit-for-bit, so multi-wave
// folding (e.g. M=16 at 96K-256K) produces identical outputs to single-wave combine()
// (e.g. M=1) across every bucket boundary.
static __global__ void fold(int n,bool first,int stride,Partial* p){
    int d=threadIdx.x;
    p+=size_t(blockIdx.x)*stride;
    float peak=first?-CUDART_INF_F:p[0].peak;
    float y=first?0.f:p[0].y[d];
    float mass=first?0.f:p[0].mass;
    for(int i=1;i<=n;i++){
        float dm=p[i].mass;
        float pk=dm?p[i].peak:-CUDART_INF_F;
        float top=fmaxf(peak,pk);
        float a=dm?expf(peak-top):1.f;
        float w=dm?expf(pk-top):0.f;
        float v=dm?p[i].y[d]:0.f;
        y=__fmaf_rn(y,a,__fmul_rn(v,w));
        mass=__fmaf_rn(mass,a,__fmul_rn(dm,w));
        peak=top;
    }
    __syncthreads();
    p[0].y[d]=y;
    if(!d){p[0].peak=peak;p[0].mass=mass;}
}
template<class Launch>
void fold_waves(Cache c,int rows,int,const Waves& w,Partial* p,cudaStream_t st,Launch launch){
    if(w.merged>1||w.splits==1){launch(c,w.splits,p);return;}
    c.stride=w.stride;
    for(int i=0;i<w.splits;i+=w.room){
        int n=w.splits-i<w.room?w.splits-i:w.room;
        c.first=i;
        launch(c,n,p+1);
        fold<<<rows*c.heads,128,0,st>>>(n,!i,w.stride,p);
    }
}
}
