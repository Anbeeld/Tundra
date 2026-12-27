// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
inline Q8pWindow q8p_wo_input(void* scratch) {
    auto* q = reinterpret_cast<uint4*>(scratch);
    return {q,reinterpret_cast<float*>(q+3072/8)};
}

// Assign one 32-channel slice to a warp. Load split metadata once and
// distribute it by shuffle. Preserve the serial order of the FP32 sums.
template<int S>
__global__ void __launch_bounds__(32) k_q8p_merge(
        const float* __restrict__ pm, const float* __restrict__ pl,
        const float* __restrict__ po, const float* __restrict__ gate,
        float* __restrict__ out, Q8pWindow packed) {
    const int lane = threadIdx.x;
    const int head = blockIdx.y*24 + blockIdx.x/4;
    const int dim = (blockIdx.x%4)*32 + lane;
    const int i = head*S+lane;
    const float l = lane<S ? pl[i] : 0.f;
    const float a = l>0 ? pm[i] : -1.e30f;
    float mx = a;
#pragma unroll
    for (int j=16;j;j>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,j));
    const float w = l>0 ? __expf(a-mx) : 0.f;
    float sum=0, acc=0;
#pragma unroll
    for (int j=0;j<S;j++) {
        const float s=__shfl_sync(0xffffffff,w,j);
        const float len=__shfl_sync(0xffffffff,l,j);
        const float v=po[(head*S+j)*128+dim];
        if (len>0) { sum+=len*s; acc=fmaf(v,s,acc); }
    }
    const int idx = head*128+dim;
    const float result=(acc/sum)*(1.f/(1.f+__expf(-gate[idx])));
    out[idx]=result;
    if (packed.digits) q8p_pack(packed,idx/32,result);
}
template<class Runner>
inline bool ink_q8p_merge(Runner& r, int cc, int fmt, int mode, int M, int splits, dim3 grid) {
    if ((cc!=80 && cc!=86 && cc!=89) || fmt!=kFmtQ8_0P || (splits!=16 && splits!=32) || M>8 || !r.d_gate_attn) {
        k_ink_flash_gqa_merge<<<grid,128,0,r.st>>>(r.d_attn_pm,r.d_attn_pl,r.d_attn_po,
                                                 r.d_gate_attn,r.d_attn_out,M,splits);
        return false;
    }
    Q8pWindow target{};
    if (mode==0 && M==1 && !ink_q8p_scalar() && q8p_digits_mode() && r.d_w_scratch)
        target=q8p_wo_input(r.d_w_scratch);
    const dim3 g(96,M);
    if (splits==16) k_q8p_merge<16><<<g,32,0,r.st>>>(r.d_attn_pm,r.d_attn_pl,r.d_attn_po,r.d_gate_attn,r.d_attn_out,target);
    else k_q8p_merge<32><<<g,32,0,r.st>>>(r.d_attn_pm,r.d_attn_pl,r.d_attn_po,r.d_gate_attn,r.d_attn_out,target);
    return target.digits!=nullptr;
}
