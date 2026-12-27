// MIT License, Copyright (c) 2026 alesha-pro
// Residual mixing and pending ControlBank addition from the MIT Inkling
// kernels (Copyright (c) 2026 Niko1221 and the Strata contributors).
#pragma once
// One warp, four groups of eight states. Sum the same eight warp
// partials in exactly the original order; parallelize only across scores.
// The two CTA barriers in the calling kernel bracket the shared data.
template<int Columns>
__device__ __forceinline__ bool ink_mix_weights(const float (*part)[Columns][8],
        float (*prob)[8], int queries, int states, int D, float inv_width) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    if (threadIdx.x < 32) {
        const int q=threadIdx.x/8, state=threadIdx.x%8;
        const bool valid=q<queries && state<states;
        float ss=0, dot=0;
        if (valid) {
#pragma unroll
            for (int j=0; j<8; ++j) {
                ss+=part[state][0][j];
                dot+=part[state][Columns==2 ? 1 : q+1][j];
            }
        }
        const float inv=rsqrtf(ss/float(D)+kInkRmsEps);
        const float score=valid ? dot*inv*inv_width : -1.e30f;
        float mx=score;
#pragma unroll
        for (int j=4; j; j/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,j,8));
        const float p=valid ? expf(score-mx) : 0.f;
        float sum=0;
#pragma unroll
        for (int j=0; j<8; ++j) sum+=__shfl_sync(0xffffffff,p,j,8);
        if (valid) prob[q][state]=p*(1.f/sum)*inv;
    }
    return true;
#else
    return false;
#endif
}

// Disabled rows already received their fused residual. Never read their scratch.
__global__ void __launch_bounds__(256) k_ink_add_pending(
    float* dst, const float* pending, const int32_t* slots, const int* enabled) {
    const int b=blockIdx.y, c=blockIdx.x*256+threadIdx.x;
    if (c>=kInkHidden || !enabled[slots[b]]) return;
    const size_t i=size_t(b)*kInkHidden+c;
    dst[i]+=pending[i];
}
