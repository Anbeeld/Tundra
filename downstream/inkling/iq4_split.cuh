// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// Split the 36 IQ4_NL blocks over four warps. Each warp owns two
// accumulators four blocks apart; combine them in target warp_sum order.
__global__ void __launch_bounds__(128) ink_iq4_split(
    const uint8_t* base, const InkExpertDev* ex, InkMoeTables tb,
    const InkQ8_1_G32* h, const float* wt, float* y) {
    if (blockIdx.y >= *tb.nact) return;
    const int e=tb.active[blockIdx.y], beg=tb.off[e], count=tb.cnt[e];
    constexpr int NB=kInkInter/32;
    constexpr int stride=NB*18;
    const int lane=threadIdx.x%32, split=threadIdx.x/32, g=lane/4, t=lane%4;
    const int row=blockIdx.x*16+g;
    const uint8_t* body=base+ex[e].body_off;
    const uint8_t* a=body+ex[e].dn_off+row*stride;
    const auto* xb=h+(beg+(g<count?g:0))*NB;
    const auto* x0=h+(beg+(2*t<count?2*t:0))*NB;
    const auto* x1=h+(beg+(2*t+1<count?2*t+1:0))*NB;
    float v[2][4]={};
#pragma unroll 1
    for(int b=split;b<NB;b+=8) {
#pragma unroll
        for(int i=0;i<2;i++) {
            const int k=b+4*i;
            if(k>=NB) break;
            const auto* p=a+18*k;
            unsigned qa=ld4_a2(p+2+t*4), qb=ld4_a2(p+8*stride+2+t*4);
            const unsigned* x=reinterpret_cast<const unsigned*>(xb[k].qs)+t;
            int c[4]={};
            mma_m16n8k32_s8(c,iq4nl_lut4(qa,false),iq4nl_lut4(qb,false),
                            iq4nl_lut4(qa,true),iq4nl_lut4(qb,true),x[0],x[4]);
            float sa=f16_to_f32(ld16_u(p)), sb=f16_to_f32(ld16_u(p+8*stride));
            v[i][0]=fmaf(sa*x0[k].d,float(c[0]),v[i][0]);
            v[i][1]=fmaf(sa*x1[k].d,float(c[1]),v[i][1]);
            v[i][2]=fmaf(sb*x0[k].d,float(c[2]),v[i][2]);
            v[i][3]=fmaf(sb*x1[k].d,float(c[3]),v[i][3]);
        }
    }
    __shared__ float sm[4][4][32];
#pragma unroll
    for(int i=0;i<4;i++) sm[split][i][lane]=v[0][i]+v[1][i];
    __syncthreads();
    const int m=2*t+(split&1);
    if(m<count) {
        const float sum=(sm[0][split][lane]+sm[2][split][lane])+(sm[1][split][lane]+sm[3][split][lane]);
        const int slot=tb.pairs[beg+m];
        y[slot*kInkHidden+row+8*(split/2)]=sum*reinterpret_cast<const InkGgufExpertHeader*>(body)->dn_scale*wt[slot];
    }
}
