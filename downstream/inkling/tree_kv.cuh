// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// A speculative key or value is visible before it is committed. Match
// ink_kv_store_128 + ink_kv_load4, including the per-head maximum. Keep
// the original value for commit; do not quantize it a second time.
__device__ __forceinline__ float ink_tree_kv(float v, int fmt, bool key, int tid, float* sh) {
    if (fmt == 0) return __half2float(__float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f)));
    const float mx = warp_max(fabsf(v));
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    const float am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    if (fmt == 1) {
        const float sc = am > 0.f ? am * (1.f / 448.f) : 1.f;
        const __nv_fp8_e4m3 q(fminf(fmaxf(v / sc, -448.f), 448.f));
        return e4m3x2_to_f32x2(q.__x).x * sc;
    }
    const int cap = fmt == 2 || key ? 127 : 7;
    const float sc = am > 0.f ? am * (1.f / cap) : 1.f;
    const float inv = am > 0.f ? cap / am : 0.f;
    return float(max(-cap, min(cap, __float2int_rn(v * inv)))) * sc;
}
