// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// A speculative key or value is visible before it is committed. Match
// ink_kv_store_128 + ink_kv_load4, including the per-head/per-group scales. Keep
// the original value for commit; do not quantize it a second time.
// Verbatim b93c07edc legacy path for fmt <= 3 (FP16 / FP8 / K8V8 / K8V4).
__device__ __forceinline__ float ink_tree_kv_legacy(float v, int fmt, bool key, int tid, float* sh) {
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

template <int FMT>
__device__ __forceinline__ float ink_tree_kv_fmt(float v, int fmt, bool key, int tid, float* sh) {
    const int ef = (FMT >= 0) ? FMT : fmt;
    if (ef == 0) return __half2float(__float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f)));
    if (ef == 4) return ink_bf16_bits_to_f32(ink_f32_to_bf16_bits(v));
    if (ef == 5) {
        // Group-32 symmetric INT8 (1 warp = 1 group of 32 dims -> zero __syncthreads())
        const float am = warp_max(fabsf(v));
        const __half hsc = __float2half_rn(am > 0.f ? fminf(am * (1.f / 127.f), 65504.f) : 0.f);
        const float sc = __half2float(hsc);
        const float inv = sc > 0.f ? (1.f / sc) : 0.f;
        return float(max(-127, min(127, __float2int_rn(v * inv)))) * sc;
    }
    if (ef == 6) {
        // Group-64 asymmetric 4-bit [0..15] with FP16 (scale, min)
        const float wmx = warp_max(v);
        const float wmn = ink_warp_min(v);
        if ((tid & 31) == 0) sh[tid >> 5] = wmx;
        __syncthreads();
        const int grp = tid >> 6;
        const float gmax = fmaxf(sh[grp * 2], sh[grp * 2 + 1]);
        __syncthreads();
        if ((tid & 31) == 0) sh[tid >> 5] = wmn;
        __syncthreads();
        const float gmin = fminf(sh[grp * 2], sh[grp * 2 + 1]);
        const __half hmin = __float2half_rn(fminf(fmaxf(gmin, -65504.f), 65504.f));
        const float fmin_q = __half2float(hmin);
        const float span = fmaxf(gmax - fmin_q, 0.f);
        const __half hsc = __float2half_rn(span > 0.f ? fminf(span * (1.f / 15.f), 65504.f) : 0.f);
        const float fsc = __half2float(hsc);
        const float inv = fsc > 0.f ? (1.f / fsc) : 0.f;
        const int q = max(0, min(15, __float2int_rn((v - fmin_q) * inv)));
        return fmaf(float(q), fsc, fmin_q);
    }
    const float mx = warp_max(fabsf(v));
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    const float am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    if (ef == 1) {
        const float sc = am > 0.f ? am * (1.f / 448.f) : 1.f;
        const __nv_fp8_e4m3 q(fminf(fmaxf(v / sc, -448.f), 448.f));
        return e4m3x2_to_f32x2(q.__x).x * sc;
    }
    const int cap = ef == 2 || key ? 127 : 7;
    const float sc = am > 0.f ? am * (1.f / cap) : 1.f;
    const float inv = am > 0.f ? cap / am : 0.f;
    return float(max(-cap, min(cap, __float2int_rn(v * inv)))) * sc;
}

__device__ __forceinline__ float ink_tree_kv(float v, int fmt, bool key, int tid, float* sh) {
    return ink_tree_kv_fmt<-1>(v, fmt, key, tid, sh);
}
