// MIT License
// Copyright (c) 2026 alesha-pro
// Batched vectorized uint4 FP16 weight decode + FP16 Tensor Core prefill and M=1 IQ/Q2_0/IQ4_NL MMA decode.
// Zero extra VRAM: reuses runner d_w_scratch, d_x_bf16, ws.h_f32, and ws.y_pair.
// Based on the MIT IQ/Q2_0 FP16 prefill & MMA kernels in maya-inkling-mini (262540e4).
#pragma once

#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

struct InkPfTcCtx {
    void*   cublas    = nullptr;
    __half* w16       = nullptr;
    size_t  w16_elems = 0;
    __half* x16       = nullptr;
    size_t  x16_elems = 0;
    bool (*gemm_tn_ldc)(void* cb, cudaStream_t st, int N, int M, int K,
                        const __half* A, const __half* B, float* C, int ldc) = nullptr;
};

inline InkPfTcCtx& ink_pf_tc_ctx() {
    thread_local InkPfTcCtx ctx{};
    return ctx;
}

inline int32_t* ink_pf_host_cnt_off() {
    thread_local int32_t* buf = nullptr;
    if (!buf) {
        if (cudaMallocHost(&buf, 257 * sizeof(int32_t)) != cudaSuccess) buf = nullptr;
    }
    return buf;
}

__device__ __forceinline__ uint32_t pf_ld2_a2(const uint8_t* p) {
    return (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p));
}
__device__ __forceinline__ uint32_t pf_ld4_a2(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(q) | ((uint32_t)__ldg(q + 1) << 16);
}
__device__ __forceinline__ uint32_t pf_f2_u32(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pf_h2_add(uint32_t a, uint32_t b) {
    const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pf_h2_sub(uint32_t a, uint32_t b) {
    const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pf_h2_mul(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pf_iq_signs8(uint32_t s7) {
    return s7 | ((uint32_t)(__popc(s7) & 1) << 7);
}
__device__ __forceinline__ uint32_t pf_qshfl(uint32_t v, int src_t) {
    return __shfl_sync(0xFFFFFFFFu, v, (threadIdx.x & 28) | src_t);
}
__device__ __forceinline__ uint32_t pf_u8_to_h2(uint32_t u) {
    return pf_h2_sub(__byte_perm(u, 0x64646464u, 0x4040u), 0x64006400u);
}
__device__ __forceinline__ uint32_t pf_i8_pair_lo(uint32_t w) {
    return pf_h2_sub(__byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4140u), 0x64806480u);
}
__device__ __forceinline__ uint32_t pf_i8_pair_hi(uint32_t w) {
    return pf_h2_sub(__byte_perm(w ^ 0x80808080u, 0x64646464u, 0x4342u), 0x64806480u);
}
__device__ __forceinline__ void pf_u8x8_sg_h2(
    uint32_t g_lo, uint32_t g_hi, uint32_t sg,
    uint32_t& h01, uint32_t& h23, uint32_t& h45, uint32_t& h67) {
    h01 = pf_h2_sub(__byte_perm(g_lo, 0x64646464u, 0x4140u), 0x64006400u) ^ ((sg * 0x40008000u) & 0x80008000u);
    h23 = pf_h2_sub(__byte_perm(g_lo, 0x64646464u, 0x4342u), 0x64006400u) ^ ((sg * 0x10002000u) & 0x80008000u);
    h45 = pf_h2_sub(__byte_perm(g_hi, 0x64646464u, 0x4140u), 0x64006400u) ^ ((sg * 0x04000800u) & 0x80008000u);
    h67 = pf_h2_sub(__byte_perm(g_hi, 0x64646464u, 0x4342u), 0x64006400u) ^ ((sg * 0x01000200u) & 0x80008000u);
}
__device__ __forceinline__ uint32_t pf_q2_pair_h2(uint32_t w) {
    const uint32_t sel = 0x0404u | ((w & 3u) << 4) | ((w & 12u) << 10);
    return __byte_perm(0x403C00BCu, 0u, sel);
}
__device__ __forceinline__ uint32_t pf_iq4nl_lut4(uint32_t w, bool hi) {
    const uint32_t t = (hi ? (w >> 4) : w) & 0x0F0F0F0Fu;
    const uint32_t x = t | (t >> 4);
    const uint32_t sel = (x & 0xFFu) | ((x >> 8) & 0xFF00u);
    const uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
    const uint32_t lo = __byte_perm(T0, T1, sel & 0x7777u), hv = __byte_perm(T2, T3, sel & 0x7777u);
    const uint32_t m = ((t >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~m) | (hv & m);
}
__device__ __forceinline__ float pf_iq1m_d_u2(uint32_t sc01, uint32_t sc23) {
    const uint16_t db = (uint16_t)(((sc01 >> 12) & 0xFu) | ((sc01 >> 24) & 0xF0u) |
                                   ((sc23 >> 4) & 0xF00u) | ((sc23 >> 16) & 0xF000u));
    return f16_to_f32(db);
}
__device__ __forceinline__ void pf_mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

// Fast uint4 FP16 store helpers (no stack arrays)
// Apply the original half scale last. All IQ2/IQ3 grid magnitudes are
// <=62 and the odd multiplier is <=31. Their product (<=1922) and the
// binary divisor are exact in half, unlike a prematurely rounded scale.
__device__ __forceinline__ uint4 pf_u8x8_sg_f16(uint32_t g0, uint32_t g1, uint32_t sg,
                                                 float d, float factor) {
    uint4 v;
    pf_u8x8_sg_h2(g0, g1, sg, v.x, v.y, v.z, v.w);
    const uint32_t scale = pf_f2_u32(d, d);
    const uint32_t f = pf_f2_u32(factor, factor);
    auto apply = [&](uint32_t a) { return pf_h2_mul(pf_h2_mul(a, f), scale); };
    return make_uint4(apply(v.x), apply(v.y), apply(v.z), apply(v.w));
}
__device__ __forceinline__ uint4 pf_bytes_f16(uint32_t a, uint32_t b, uint32_t d) {
    const uint32_t s = d | (d << 16);
    return make_uint4(pf_h2_mul(pf_i8_pair_lo(a),s), pf_h2_mul(pf_i8_pair_hi(a),s),
                      pf_h2_mul(pf_i8_pair_lo(b),s), pf_h2_mul(pf_i8_pair_hi(b),s));
}
__device__ __forceinline__ uint4 pf_iq1_f16(uint64_t g, float d, float factor, float delta) {
    const uint32_t a=uint32_t(g), b=uint32_t(g>>32);
    const uint32_t bias=pf_f2_u32(delta,delta), f=pf_f2_u32(factor,factor), s=pf_f2_u32(d,d);
    auto scale=[&](uint32_t v){ return pf_h2_mul(pf_h2_mul(pf_h2_add(v,bias),f),s); };
    return make_uint4(scale(pf_i8_pair_lo(a)),scale(pf_i8_pair_hi(a)),
                      scale(pf_i8_pair_lo(b)),scale(pf_i8_pair_hi(b)));
}
__device__ __forceinline__ uint4 pf_i8x8_f16(uint32_t w0, uint32_t w1, float dl, float bias = 0.0f) {
    const float b = dl * bias;
    auto f = [&](uint32_t w, int sh) { return fmaf((float)(int8_t)((w >> sh) & 0xFFu), dl, b); };
    return make_uint4(
        pf_f2_u32(f(w0, 0), f(w0, 8)),  pf_f2_u32(f(w0, 16), f(w0, 24)),
        pf_f2_u32(f(w1, 0), f(w1, 8)),  pf_f2_u32(f(w1, 16), f(w1, 24)));
}

// ============================================================================
// Part A: Prefill FP16 weight decode kernels (1 thread = 8 FP16 = 1 uint4 store)
// ============================================================================
template <int GT, bool IS_DOWN>
__global__ void __launch_bounds__(256) k_pf_decode_f16_q256(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    int e,
    size_t blk_off,
    size_t n_blocks,
    __half* __restrict__ out) {
    const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t local_blk = tid >> 5;
    if (local_blk >= n_blocks) return;
    const size_t blk_idx = blk_off + local_blk;
    const InkExpertDev ex = experts[e];
    const uint8_t* base = sec4_base + ex.body_off + (IS_DOWN ? (size_t)ex.dn_off : sizeof(InkGgufExpertHeader));
    const int lane = (int)(tid & 31u);
    const int sub  = lane >> 2;
    const int l4   = lane & 3;
    uint4 res;

    if constexpr (GT == 16) {
        const uint8_t* b = base + blk_idx * 66u;
        const float d = f16_to_f32((uint16_t)pf_ld2_a2(b));
        const uint32_t aux = pf_ld4_a2(b + 6 + 8 * sub);
        const float db = (0.5f + (float)(aux >> 28)) * 0.25f;
        const uint64_t g = __ldg(kInkIq2XxsGrid + __ldg(b + 2 + 8 * sub + l4));
        const uint32_t sg = pf_iq_signs8((aux >> (7 * l4)) & 127u);
        res = pf_u8x8_sg_f16((uint32_t)g, (uint32_t)(g >> 32), sg, d, db);
    } else if constexpr (GT == 17) {
        const uint8_t* b = base + blk_idx * 74u;
        const float d = f16_to_f32((uint16_t)pf_ld2_a2(b));
        const uint32_t sc = __ldg(b + 66 + sub);
        const float db = (0.5f + (float)((sc >> (l4 < 2 ? 0 : 4)) & 0xFu)) * 0.25f;
        const uint32_t q16 = pf_ld2_a2(b + 2 + 8 * sub + 2 * l4);
        const uint64_t g = __ldg(kInkIq2XsGrid + (q16 & 511u));
        const uint32_t sg = pf_iq_signs8(q16 >> 9);
        res = pf_u8x8_sg_f16((uint32_t)g, (uint32_t)(g >> 32), sg, d, db);
    } else if constexpr (GT == 18) {
        const uint8_t* b = base + blk_idx * 98u;
        const float d = f16_to_f32((uint16_t)pf_ld2_a2(b));
        const uint32_t aux = pf_ld4_a2(b + 66 + 4 * sub);
        const float db = (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t q16 = pf_ld2_a2(b + 2 + 8 * sub + 2 * l4);
        const uint32_t g0 = __ldg(kInkIq3XxsGrid + (q16 & 0xFFu));
        const uint32_t g1 = __ldg(kInkIq3XxsGrid + (q16 >> 8));
        const uint32_t sg = pf_iq_signs8((aux >> (7 * l4)) & 127u);
        res = pf_u8x8_sg_f16(g0, g1, sg, d, db);
    } else if constexpr (GT == 19) {
        const uint8_t* b = base + blk_idx * 50u;
        const float d = f16_to_f32((uint16_t)pf_ld2_a2(b));
        const uint32_t h = pf_ld2_a2(b + 34 + 2 * sub);
        const float dl = (float)(2 * (int)((h >> 12) & 7u) + 1);
        const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t q = __ldg(b + 2 + 4 * sub + l4);
        const uint64_t g = __ldg(kInkIq1SGrid + (q | (((h >> (3 * l4)) & 7u) << 8)));
        res = pf_iq1_f16(g,d,dl,delta);
    } else if constexpr (GT == 21) {
        const uint8_t* b = base + blk_idx * 110u;
        const float d = f16_to_f32((uint16_t)pf_ld2_a2(b));
        const uint32_t sc = (__ldg(b + 106 + (sub >> 1)) >> (4 * (sub & 1))) & 0xFu;
        const float dl = (float)(1 + 2 * (int)sc);
        const uint32_t qh = __ldg(b + 66 + sub);
        const uint32_t q16 = pf_ld2_a2(b + 2 + 8 * sub + 2 * l4);
        const uint32_t sg = __ldg(b + 74 + 4 * sub + l4);
        const uint32_t g0 = __ldg(kInkIq3SGrid + ((q16 & 0xFFu) | ((qh << (8 - 2 * l4)) & 256u)));
        const uint32_t g1 = __ldg(kInkIq3SGrid + ((q16 >> 8)    | ((qh << (7 - 2 * l4)) & 256u)));
        res = pf_u8x8_sg_f16(g0, g1, sg, d, dl);
    } else if constexpr (GT == 22) {
        const uint8_t* b = base + blk_idx * 82u;
        const float d = f16_to_f32((uint16_t)pf_ld2_a2(b));
        const uint32_t sc = __ldg(b + 74 + sub);
        const float db = (0.5f + (float)((sc >> (l4 < 2 ? 0 : 4)) & 0xFu)) * 0.25f;
        const uint32_t qh = __ldg(b + 66 + sub);
        const uint32_t q  = __ldg(b + 2 + 4 * sub + l4);
        const uint32_t sg = __ldg(b + 34 + 4 * sub + l4);
        const uint64_t g  = __ldg(kInkIq2SGrid + (q | ((qh << (8 - 2 * l4)) & 0x300u)));
        res = pf_u8x8_sg_f16((uint32_t)g, (uint32_t)(g >> 32), sg, d, db);
    } else if constexpr (GT == 23) {
        const uint8_t* b = base + blk_idx * 136u;
        const uint32_t h = pf_ld4_a2(b), sl = pf_ld4_a2(b + 4);
        const float d = f16_to_f32((uint16_t)(h & 0xFFFFu));
        const int ls = (int)((sl >> (4 * sub)) & 0xFu) | (int)(((h >> (16 + 2 * sub)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const bool hi = (l4 >= 2);
        const int qoff = 8 + 16 * sub + 8 * (l4 & 1);
        const uint32_t v0 = pf_iq4nl_lut4(pf_ld4_a2(b + qoff), hi);
        const uint32_t v1 = pf_iq4nl_lut4(pf_ld4_a2(b + qoff + 4), hi);
        res = pf_i8x8_f16(v0, v1, dl);
    } else if constexpr (GT == 29) {
        const uint8_t* b = base + blk_idx * 56u;
        const uint32_t sc01 = pf_ld4_a2(b + 48), sc23 = pf_ld4_a2(b + 52);
        const float d = pf_iq1m_d_u2(sc01, sc23);
        const int sh = 16 * ((sub >> 1) & 1) + 6 * (sub & 1) + (l4 < 2 ? 0 : 3);
        const float dl = (float)(2 * (int)((((sub & 4) ? sc23 : sc01) >> sh) & 7u) + 1);
        const uint32_t hn = (pf_ld2_a2(b + 32 + 2 * sub) >> (4 * l4)) & 0xFu;
        const float delta = (hn & 8u) ? -0.125f : 0.125f;
        const uint32_t q = __ldg(b + 4 * sub + l4);
        const uint64_t g = __ldg(kInkIq1SGrid + (q | ((hn & 7u) << 8)));
        res = pf_iq1_f16(g,d,dl,delta);
    }
    reinterpret_cast<uint4*>(out)[tid] = res;
}

template <bool IS_DOWN>
__global__ void __launch_bounds__(256) k_pf_decode_f16_iq4nl(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    int e,
    size_t blk_off,
    size_t n_blocks,
    __half* __restrict__ out) {
    const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t local_blk = tid >> 2;
    if (local_blk >= n_blocks) return;
    const size_t blk_idx = blk_off + local_blk;
    const InkExpertDev ex = experts[e];
    const uint8_t* base = sec4_base + ex.body_off + (IS_DOWN ? (size_t)ex.dn_off : sizeof(InkGgufExpertHeader));
    const int l4 = (int)(tid & 3u);
    const uint8_t* b = base + blk_idx * 18u;
    const uint32_t d = pf_ld2_a2(b);
    const bool hi = (l4 >= 2);
    const int qoff = 2 + 8 * (l4 & 1);
    const uint32_t v0 = pf_iq4nl_lut4(pf_ld4_a2(b + qoff), hi);
    const uint32_t v1 = pf_iq4nl_lut4(pf_ld4_a2(b + qoff + 4), hi);
    reinterpret_cast<uint4*>(out)[tid] = pf_bytes_f16(v0, v1, d);
}

template <bool IS_DOWN>
__global__ void __launch_bounds__(256) k_pf_decode_f16_q2_0(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    int e,
    size_t blk_off,
    size_t n_blocks,
    __half* __restrict__ out) {
    const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t local_blk = tid >> 3;
    if (local_blk >= n_blocks) return;
    const size_t blk_idx = blk_off + local_blk;
    const InkExpertDev ex = experts[e];
    const uint8_t* base = sec4_base + ex.body_off + (IS_DOWN ? (size_t)ex.dn_off : sizeof(InkGgufExpertHeader));
    const int sub8 = (int)(tid & 7u);
    const uint8_t* b = base + blk_idx * 18u;
    const uint32_t d = pf_ld2_a2(b);
    const uint32_t qv = pf_ld2_a2(b + 2 + sub8 * 2);
    const uint32_t s = d | (d << 16);
    reinterpret_cast<uint4*>(out)[tid] = make_uint4(
        pf_h2_mul(pf_q2_pair_h2(qv), s), pf_h2_mul(pf_q2_pair_h2(qv >> 4), s),
        pf_h2_mul(pf_q2_pair_h2(qv >> 8), s), pf_h2_mul(pf_q2_pair_h2(qv >> 12), s));
}

template <bool IS_DOWN>
__global__ void __launch_bounds__(256) k_pf_decode_f16_q8_0(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    int e,
    size_t blk_off,
    size_t n_blocks,
    __half* __restrict__ out) {
    const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t local_blk = tid >> 2;
    if (local_blk >= n_blocks) return;
    const size_t blk_idx = blk_off + local_blk;
    const InkExpertDev ex = experts[e];
    const uint8_t* base = sec4_base + ex.body_off + (IS_DOWN ? (size_t)ex.dn_off : sizeof(InkGgufExpertHeader));
    const int l4 = (int)(tid & 3u);
    const uint8_t* b = base + blk_idx * 34u;
    const uint32_t d = pf_ld2_a2(b);
    const uint8_t* qp = b + 2 + l4 * 8;
    reinterpret_cast<uint4*>(out)[tid] = pf_bytes_f16(pf_ld4_a2(qp), pf_ld4_a2(qp + 4), d);
}

// ============================================================================
// Part B: Batched prefill helper kernels (1 launch/layer for gather & situ, ~4 for scatter)
// ============================================================================
__global__ void __launch_bounds__(256) k_pf_f32_to_f16_vec4(
    const float* __restrict__ src, __half* __restrict__ dst, size_t n4) {
    const size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h0);
    u.y = *reinterpret_cast<const uint32_t*>(&h1);
    reinterpret_cast<uint2*>(dst)[i] = u;
}

__global__ void __launch_bounds__(256) k_pf_gather_all_x16(
    const __half* __restrict__ x16,
    const int32_t* __restrict__ tok_idx,
    int total_s,
    __half* __restrict__ out) {
    constexpr int D8 = kInkHidden / 8;
    const int s = blockIdx.x;
    if (s >= total_s) return;
    const int tok = tok_idx[s];
    const uint4* src = reinterpret_cast<const uint4*>(x16) + (size_t)tok * D8;
    uint4* dst = reinterpret_cast<uint4*>(out) + (size_t)s * D8;
    for (int i = threadIdx.x; i < D8; i += 256) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) k_pf_situ_all_to_f16(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ pairs,
    const float* __restrict__ gu32,
    int total_s,
    __half* __restrict__ h16) {
    constexpr int I4 = kInkInter / 4;
    const int s = blockIdx.x;
    if (s >= total_s) return;
    const int pair = pairs[s];
    const int e = topk_idx[pair];
    const InkGgufExpertHeader* hdr =
        reinterpret_cast<const InkGgufExpertHeader*>(sec4_base + experts[e].body_off);
    const float gs = hdr->gate_scale;
    const float us = hdr->up_scale;
    const float4* g4 = reinterpret_cast<const float4*>(gu32 + (size_t)s * (2 * kInkInter));
    const float4* u4 = reinterpret_cast<const float4*>(gu32 + (size_t)s * (2 * kInkInter) + kInkInter);
    uint2* dst = reinterpret_cast<uint2*>(h16) + (size_t)s * I4;
    for (int i = threadIdx.x; i < I4; i += 256) {
        const float4 gv = g4[i];
        const float4 uv = u4[i];
        const __half2 h0 = __floats2half2_rn(situ_f32(gv.x * gs, uv.x * us),
                                             situ_f32(gv.y * gs, uv.y * us));
        const __half2 h1 = __floats2half2_rn(situ_f32(gv.z * gs, uv.z * us),
                                             situ_f32(gv.w * gs, uv.w * us));
        uint2 o;
        o.x = *reinterpret_cast<const uint32_t*>(&h0);
        o.y = *reinterpret_cast<const uint32_t*>(&h1);
        dst[i] = o;
    }
}

__global__ void __launch_bounds__(256) k_pf_scatter_batch_y_pair(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ y32,
    const int32_t* __restrict__ pairs,
    const float* __restrict__ topk_w,
    int beg, int cnt,
    float* __restrict__ y_pair) {
    constexpr int D4 = kInkHidden / 4;
    const int t = blockIdx.x;
    if (t >= cnt) return;
    const int pair = pairs[beg + t];
    const int e = topk_idx[pair];
    const InkGgufExpertHeader* hdr =
        reinterpret_cast<const InkGgufExpertHeader*>(sec4_base + experts[e].body_off);
    const float sc = hdr->dn_scale * topk_w[pair];
    const float4* src = reinterpret_cast<const float4*>(y32) + (size_t)t * D4;
    float4* dst = reinterpret_cast<float4*>(y_pair) + (size_t)pair * D4;
    for (int c4 = threadIdx.x; c4 < D4; c4 += 256) {
        const float4 v = src[c4];
        dst[c4] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
    }
}

// ============================================================================
// Part C: M=1 IQ / Q2_0 / IQ4_NL Tensor Core MMA decode kernels (0 extra VRAM, CUDA-graph safe)
// ============================================================================
__global__ void __launch_bounds__(256) k_m1_f32_to_2limb(
    const float* __restrict__ x, uint16_t* __restrict__ y, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const float v = x[i];
        const __half hi_h = __float2half_rn(v);
        const uint16_t hi = *reinterpret_cast<const uint16_t*>(&hi_h);
        const __half lo_h = __float2half_rn(v - __half2float(hi_h));
        y[i] = hi;
        y[n + i] = *reinterpret_cast<const uint16_t*>(&lo_h);
    }
}

template <int GT>
__host__ __device__ constexpr size_t pf_iq_gu_block_bytes() {
    if constexpr (GT == 19) return 50;
    else if constexpr (GT == 29) return 56;
    else if constexpr (GT == 16) return 66;
    else if constexpr (GT == 17) return 74;
    else if constexpr (GT == 22) return 82;
    else if constexpr (GT == 18) return 98;
    else return 110;
}

template <int GT>
__device__ __forceinline__ void pf_iq_superblock_mma_m1(
    const uint8_t* pa, const uint8_t* pb, const uint4* xp, int blk, int t, float (&v)[4]) {
    float bs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float da, db;
    if constexpr (GT == 19) {
        da = f16_to_f32((uint16_t)pf_ld2_a2(pa));
        db = f16_to_f32((uint16_t)pf_ld2_a2(pb));
        const uint32_t qa0 = pf_ld4_a2(pa + 2 + 8 * t), qa1 = pf_ld4_a2(pa + 6 + 8 * t);
        const uint32_t qb0 = pf_ld4_a2(pb + 2 + 8 * t), qb1 = pf_ld4_a2(pb + 6 + 8 * t);
        const uint32_t qha = pf_ld4_a2(pa + 34 + 4 * t), qhb = pf_ld4_a2(pb + 34 + 4 * t);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qa = (pf_qshfl((ib & 1) ? qa1 : qa0, ib >> 1) >> (8 * t)) & 0xFFu;
            const uint32_t qb = (pf_qshfl((ib & 1) ? qb1 : qb0, ib >> 1) >> (8 * t)) & 0xFFu;
            const uint32_t ha = (pf_qshfl(qha, ib >> 1) >> (16 * (ib & 1))) & 0xFFFFu;
            const uint32_t hb = (pf_qshfl(qhb, ib >> 1) >> (16 * (ib & 1))) & 0xFFFFu;
            const uint64_t ga = __ldg(kInkIq1SGrid + (qa | (((ha >> (3 * t)) & 7u) << 8)));
            const uint64_t gb = __ldg(kInkIq1SGrid + (qb | (((hb >> (3 * t)) & 7u) << 8)));
            const uint32_t dta = (ha & 0x8000u) ? 0xB000B000u : 0x30003000u;
            const uint32_t dtb = (hb & 0x8000u) ? 0xB000B000u : 0x30003000u;
            const uint32_t sca = pf_u8_to_h2(2 * ((ha >> 12) & 7u) + 1);
            const uint32_t scb = pf_u8_to_h2(2 * ((hb >> 12) & 7u) + 1);
            uint32_t af0[4] = {
                pf_h2_mul(pf_h2_add(pf_i8_pair_lo((uint32_t)ga), dta), sca),
                pf_h2_mul(pf_h2_add(pf_i8_pair_lo((uint32_t)gb), dtb), scb),
                pf_h2_mul(pf_h2_add(pf_i8_pair_hi((uint32_t)ga), dta), sca),
                pf_h2_mul(pf_h2_add(pf_i8_pair_hi((uint32_t)gb), dtb), scb)};
            uint32_t af1[4] = {
                pf_h2_mul(pf_h2_add(pf_i8_pair_lo((uint32_t)(ga >> 32)), dta), sca),
                pf_h2_mul(pf_h2_add(pf_i8_pair_lo((uint32_t)(gb >> 32)), dtb), scb),
                pf_h2_mul(pf_h2_add(pf_i8_pair_hi((uint32_t)(ga >> 32)), dta), sca),
                pf_h2_mul(pf_h2_add(pf_i8_pair_hi((uint32_t)(gb >> 32)), dtb), scb)};
            const uint4 x = __ldg(xp + blk * 32 + ib * 4);
            pf_mma16816(bs, af0, x.x, x.y);
            pf_mma16816(bs, af1, x.z, x.w);
        }
    } else if constexpr (GT == 29) {
        const uint32_t qa0 = pf_ld4_a2(pa + 8 * t),     qa1 = pf_ld4_a2(pa + 8 * t + 4);
        const uint32_t qb0 = pf_ld4_a2(pb + 8 * t),     qb1 = pf_ld4_a2(pb + 8 * t + 4);
        const uint32_t qha = pf_ld4_a2(pa + 32 + 4 * t), qhb = pf_ld4_a2(pb + 32 + 4 * t);
        const uint32_t sca0 = pf_ld4_a2(pa + 48), sca1 = pf_ld4_a2(pa + 52);
        const uint32_t scb0 = pf_ld4_a2(pb + 48), scb1 = pf_ld4_a2(pb + 52);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t qa = (pf_qshfl((ib & 1) ? qa1 : qa0, ib >> 1) >> (8 * t)) & 0xFFu;
            const uint32_t qb = (pf_qshfl((ib & 1) ? qb1 : qb0, ib >> 1) >> (8 * t)) & 0xFFu;
            const int hsh = 16 * (ib & 1) + 4 * t;
            const uint32_t hna = (pf_qshfl(qha, ib >> 1) >> hsh) & 0xFu;
            const uint32_t hnb = (pf_qshfl(qhb, ib >> 1) >> hsh) & 0xFu;
            const uint64_t ga = __ldg(kInkIq1SGrid + (qa | ((hna & 7u) << 8)));
            const uint64_t gb = __ldg(kInkIq1SGrid + (qb | ((hnb & 7u) << 8)));
            const uint32_t dta = (hna & 8u) ? 0xB000B000u : 0x30003000u;
            const uint32_t dtb = (hnb & 8u) ? 0xB000B000u : 0x30003000u;
            const int sh = 16 * ((ib >> 1) & 1) + 6 * (ib & 1) + (t < 2 ? 0 : 3);
            const uint32_t sca = pf_u8_to_h2(2 * ((((ib & 4) ? sca1 : sca0) >> sh) & 7u) + 1);
            const uint32_t scb = pf_u8_to_h2(2 * ((((ib & 4) ? scb1 : scb0) >> sh) & 7u) + 1);
            uint32_t af0[4] = {
                pf_h2_mul(pf_h2_add(pf_i8_pair_lo((uint32_t)ga), dta), sca),
                pf_h2_mul(pf_h2_add(pf_i8_pair_lo((uint32_t)gb), dtb), scb),
                pf_h2_mul(pf_h2_add(pf_i8_pair_hi((uint32_t)ga), dta), sca),
                pf_h2_mul(pf_h2_add(pf_i8_pair_hi((uint32_t)gb), dtb), scb)};
            uint32_t af1[4] = {
                pf_h2_mul(pf_h2_add(pf_i8_pair_lo((uint32_t)(ga >> 32)), dta), sca),
                pf_h2_mul(pf_h2_add(pf_i8_pair_lo((uint32_t)(gb >> 32)), dtb), scb),
                pf_h2_mul(pf_h2_add(pf_i8_pair_hi((uint32_t)(ga >> 32)), dta), sca),
                pf_h2_mul(pf_h2_add(pf_i8_pair_hi((uint32_t)(gb >> 32)), dtb), scb)};
            const uint4 x = __ldg(xp + blk * 32 + ib * 4);
            pf_mma16816(bs, af0, x.x, x.y);
            pf_mma16816(bs, af1, x.z, x.w);
        }
        da = pf_iq1m_d_u2(sca0, sca1);
        db = pf_iq1m_d_u2(scb0, scb1);
    } else if constexpr (GT == 16) {
        da = f16_to_f32((uint16_t)pf_ld2_a2(pa)) * 0.125f;
        db = f16_to_f32((uint16_t)pf_ld2_a2(pb)) * 0.125f;
        uint32_t wa = pf_ld2_a2(pa + 2 + 2 * t), wb = pf_ld2_a2(pb + 2 + 2 * t);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nwa = wa, nwb = wb;
            if (ib + 1 < 8) { nwa = pf_ld2_a2(pa + 2 + 8 * (ib + 1) + 2 * t); nwb = pf_ld2_a2(pb + 2 + 8 * (ib + 1) + 2 * t); }
            const int sh_b = 8 * (t & 1);
            const uint32_t qa = (pf_qshfl(wa, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t qb = (pf_qshfl(wb, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t auxa = pf_qshfl(wa, 2) | (pf_qshfl(wa, 3) << 16);
            const uint32_t auxb = pf_qshfl(wb, 2) | (pf_qshfl(wb, 3) << 16);
            const uint64_t ga = __ldg(kInkIq2XxsGrid + qa);
            const uint64_t gb = __ldg(kInkIq2XxsGrid + qb);
            const uint32_t sga = pf_iq_signs8((auxa >> (7 * t)) & 127u);
            const uint32_t sgb = pf_iq_signs8((auxb >> (7 * t)) & 127u);
            const uint32_t sca = pf_u8_to_h2(2 * (auxa >> 28) + 1);
            const uint32_t scb = pf_u8_to_h2(2 * (auxb >> 28) + 1);
            uint32_t af0[4], af1[4];
            pf_u8x8_sg_h2((uint32_t)ga, (uint32_t)(ga >> 32), sga, af0[0], af0[2], af1[0], af1[2]);
            pf_u8x8_sg_h2((uint32_t)gb, (uint32_t)(gb >> 32), sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = pf_h2_mul(af0[0], sca); af0[2] = pf_h2_mul(af0[2], sca);
            af1[0] = pf_h2_mul(af1[0], sca); af1[2] = pf_h2_mul(af1[2], sca);
            af0[1] = pf_h2_mul(af0[1], scb); af0[3] = pf_h2_mul(af0[3], scb);
            af1[1] = pf_h2_mul(af1[1], scb); af1[3] = pf_h2_mul(af1[3], scb);
            const uint4 x = __ldg(xp + blk * 32 + ib * 4);
            pf_mma16816(bs, af0, x.x, x.y);
            pf_mma16816(bs, af1, x.z, x.w);
            wa = nwa; wb = nwb;
        }
    } else if constexpr (GT == 17) {
        da = f16_to_f32((uint16_t)pf_ld2_a2(pa)) * 0.125f;
        db = f16_to_f32((uint16_t)pf_ld2_a2(pb)) * 0.125f;
        const uint32_t sca_p = pf_ld2_a2(pa + 66 + 2 * t), scb_p = pf_ld2_a2(pb + 66 + 2 * t);
        uint32_t qa = pf_ld2_a2(pa + 2 + 2 * t), qb = pf_ld2_a2(pb + 2 + 2 * t);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nqa = qa, nqb = qb;
            if (ib + 1 < 8) { nqa = pf_ld2_a2(pa + 2 + 8 * (ib + 1) + 2 * t); nqb = pf_ld2_a2(pb + 2 + 8 * (ib + 1) + 2 * t); }
            const uint64_t ga = __ldg(kInkIq2XsGrid + (qa & 511u));
            const uint64_t gb = __ldg(kInkIq2XsGrid + (qb & 511u));
            const uint32_t sga = pf_iq_signs8(qa >> 9), sgb = pf_iq_signs8(qb >> 9);
            const int sh = 8 * (ib & 1) + (t < 2 ? 0 : 4);
            const uint32_t sca = pf_u8_to_h2(2 * ((pf_qshfl(sca_p, ib >> 1) >> sh) & 0xFu) + 1);
            const uint32_t scb = pf_u8_to_h2(2 * ((pf_qshfl(scb_p, ib >> 1) >> sh) & 0xFu) + 1);
            uint32_t af0[4], af1[4];
            pf_u8x8_sg_h2((uint32_t)ga, (uint32_t)(ga >> 32), sga, af0[0], af0[2], af1[0], af1[2]);
            pf_u8x8_sg_h2((uint32_t)gb, (uint32_t)(gb >> 32), sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = pf_h2_mul(af0[0], sca); af0[2] = pf_h2_mul(af0[2], sca);
            af1[0] = pf_h2_mul(af1[0], sca); af1[2] = pf_h2_mul(af1[2], sca);
            af0[1] = pf_h2_mul(af0[1], scb); af0[3] = pf_h2_mul(af0[3], scb);
            af1[1] = pf_h2_mul(af1[1], scb); af1[3] = pf_h2_mul(af1[3], scb);
            const uint4 x = __ldg(xp + blk * 32 + ib * 4);
            pf_mma16816(bs, af0, x.x, x.y);
            pf_mma16816(bs, af1, x.z, x.w);
            qa = nqa; qb = nqb;
        }
    } else if constexpr (GT == 22) {
        da = f16_to_f32((uint16_t)pf_ld2_a2(pa)) * 0.125f;
        db = f16_to_f32((uint16_t)pf_ld2_a2(pb)) * 0.125f;
        const uint32_t qsa = pf_ld2_a2(pa + 66 + 2 * t) | (pf_ld2_a2(pa + 74 + 2 * t) << 16);
        const uint32_t qsb = pf_ld2_a2(pb + 66 + 2 * t) | (pf_ld2_a2(pb + 74 + 2 * t) << 16);
        const int off0 = (t < 2 ? 2 : 34) + 2 * (t & 1);
        uint32_t wa = pf_ld2_a2(pa + off0), wb = pf_ld2_a2(pb + off0);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nwa = wa, nwb = wb;
            if (ib + 1 < 8) { nwa = pf_ld2_a2(pa + off0 + 4 * (ib + 1)); nwb = pf_ld2_a2(pb + off0 + 4 * (ib + 1)); }
            const int sh_b = 8 * (t & 1), ib_sh = 8 * (ib & 1);
            const uint32_t qa  = (pf_qshfl(wa, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t qb  = (pf_qshfl(wb, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t sga = (pf_qshfl(wa, 2 + (t >> 1)) >> sh_b) & 0xFFu;
            const uint32_t sgb = (pf_qshfl(wb, 2 + (t >> 1)) >> sh_b) & 0xFFu;
            const uint32_t qa_sc = pf_qshfl(qsa, ib >> 1);
            const uint32_t qb_sc = pf_qshfl(qsb, ib >> 1);
            const uint32_t qha = (qa_sc >> ib_sh) & 0xFFu;
            const uint32_t qhb = (qb_sc >> ib_sh) & 0xFFu;
            const int sc_sh = 16 + ib_sh + (t < 2 ? 0 : 4);
            const uint32_t sca = pf_u8_to_h2(2 * ((qa_sc >> sc_sh) & 0xFu) + 1);
            const uint32_t scb = pf_u8_to_h2(2 * ((qb_sc >> sc_sh) & 0xFu) + 1);
            const uint64_t ga = __ldg(kInkIq2SGrid + (qa | ((qha << (8 - 2 * t)) & 0x300u)));
            const uint64_t gb = __ldg(kInkIq2SGrid + (qb | ((qhb << (8 - 2 * t)) & 0x300u)));
            uint32_t af0[4], af1[4];
            pf_u8x8_sg_h2((uint32_t)ga, (uint32_t)(ga >> 32), sga, af0[0], af0[2], af1[0], af1[2]);
            pf_u8x8_sg_h2((uint32_t)gb, (uint32_t)(gb >> 32), sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = pf_h2_mul(af0[0], sca); af0[2] = pf_h2_mul(af0[2], sca);
            af1[0] = pf_h2_mul(af1[0], sca); af1[2] = pf_h2_mul(af1[2], sca);
            af0[1] = pf_h2_mul(af0[1], scb); af0[3] = pf_h2_mul(af0[3], scb);
            af1[1] = pf_h2_mul(af1[1], scb); af1[3] = pf_h2_mul(af1[3], scb);
            const uint4 x = __ldg(xp + blk * 32 + ib * 4);
            pf_mma16816(bs, af0, x.x, x.y);
            pf_mma16816(bs, af1, x.z, x.w);
            wa = nwa; wb = nwb;
        }
    } else if constexpr (GT == 18) {
        da = f16_to_f32((uint16_t)pf_ld2_a2(pa)) * 0.25f;
        db = f16_to_f32((uint16_t)pf_ld2_a2(pb)) * 0.25f;
        const uint8_t* paux0 = ((t < 2) ? pa : pb) + 66 + 2 * (t & 1);
        uint32_t qa = pf_ld2_a2(pa + 2 + 2 * t), qb = pf_ld2_a2(pb + 2 + 2 * t), aux = pf_ld2_a2(paux0);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nqa = qa, nqb = qb, naux = aux;
            if (ib + 1 < 8) {
                nqa = pf_ld2_a2(pa + 2 + 8 * (ib + 1) + 2 * t);
                nqb = pf_ld2_a2(pb + 2 + 8 * (ib + 1) + 2 * t);
                naux = pf_ld2_a2(paux0 + 4 * (ib + 1));
            }
            const uint32_t ga0 = __ldg(kInkIq3XxsGrid + (qa & 0xFFu));
            const uint32_t ga1 = __ldg(kInkIq3XxsGrid + (qa >> 8));
            const uint32_t gb0 = __ldg(kInkIq3XxsGrid + (qb & 0xFFu));
            const uint32_t gb1 = __ldg(kInkIq3XxsGrid + (qb >> 8));
            const uint32_t auxa = pf_qshfl(aux, 0) | (pf_qshfl(aux, 1) << 16);
            const uint32_t auxb = pf_qshfl(aux, 2) | (pf_qshfl(aux, 3) << 16);
            const uint32_t sga = pf_iq_signs8((auxa >> (7 * t)) & 127u);
            const uint32_t sgb = pf_iq_signs8((auxb >> (7 * t)) & 127u);
            const uint32_t sca = pf_u8_to_h2(2 * (auxa >> 28) + 1);
            const uint32_t scb = pf_u8_to_h2(2 * (auxb >> 28) + 1);
            uint32_t af0[4], af1[4];
            pf_u8x8_sg_h2(ga0, ga1, sga, af0[0], af0[2], af1[0], af1[2]);
            pf_u8x8_sg_h2(gb0, gb1, sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = pf_h2_mul(af0[0], sca); af0[2] = pf_h2_mul(af0[2], sca);
            af1[0] = pf_h2_mul(af1[0], sca); af1[2] = pf_h2_mul(af1[2], sca);
            af0[1] = pf_h2_mul(af0[1], scb); af0[3] = pf_h2_mul(af0[3], scb);
            af1[1] = pf_h2_mul(af1[1], scb); af1[3] = pf_h2_mul(af1[3], scb);
            const uint4 x = __ldg(xp + blk * 32 + ib * 4);
            pf_mma16816(bs, af0, x.x, x.y);
            pf_mma16816(bs, af1, x.z, x.w);
            qa = nqa; qb = nqb; aux = naux;
        }
    } else {
        da = f16_to_f32((uint16_t)pf_ld2_a2(pa));
        db = f16_to_f32((uint16_t)pf_ld2_a2(pb));
        const uint32_t qh_ab = pf_ld2_a2(pa + 66 + 2 * t) | (pf_ld2_a2(pb + 66 + 2 * t) << 16);
        const uint32_t sc_p  = pf_ld2_a2(((t < 2) ? pa : pb) + 106 + 2 * (t & 1));
        const uint8_t* psg0  = ((t < 2) ? pa : pb) + 74 + 2 * (t & 1);
        uint32_t qab = pf_ld2_a2(pa + 2 + 2 * t) | (pf_ld2_a2(pb + 2 + 2 * t) << 16);
        uint32_t sg = pf_ld2_a2(psg0);
#pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t nqab = qab, nsg = sg;
            if (ib + 1 < 8) {
                nqab = pf_ld2_a2(pa + 2 + 8 * (ib + 1) + 2 * t) | (pf_ld2_a2(pb + 2 + 8 * (ib + 1) + 2 * t) << 16);
                nsg  = pf_ld2_a2(psg0 + 4 * (ib + 1));
            }
            const int sh_b = 8 * (t & 1), ib_sh = 8 * (ib & 1);
            const uint32_t sga = (pf_qshfl(sg, t >> 1) >> sh_b) & 0xFFu;
            const uint32_t sgb = (pf_qshfl(sg, 2 + (t >> 1)) >> sh_b) & 0xFFu;
            const uint32_t qh_w = pf_qshfl(qh_ab, ib >> 1);
            const uint32_t qha = (qh_w >> ib_sh) & 0xFFu;
            const uint32_t qhb = (qh_w >> (16 + ib_sh)) & 0xFFu;
            const uint32_t ga0 = __ldg(kInkIq3SGrid + ((qab & 0xFFu)          | ((qha << (8 - 2 * t)) & 256u)));
            const uint32_t ga1 = __ldg(kInkIq3SGrid + (((qab >> 8) & 0xFFu)   | ((qha << (7 - 2 * t)) & 256u)));
            const uint32_t gb0 = __ldg(kInkIq3SGrid + (((qab >> 16) & 0xFFu)  | ((qhb << (8 - 2 * t)) & 256u)));
            const uint32_t gb1 = __ldg(kInkIq3SGrid + ((qab >> 24)            | ((qhb << (7 - 2 * t)) & 256u)));
            const int sc_sh = 4 * (ib & 3);
            const uint32_t sca = pf_u8_to_h2(2 * ((pf_qshfl(sc_p, ib >> 2) >> sc_sh) & 0xFu) + 1);
            const uint32_t scb = pf_u8_to_h2(2 * ((pf_qshfl(sc_p, 2 + (ib >> 2)) >> sc_sh) & 0xFu) + 1);
            uint32_t af0[4], af1[4];
            pf_u8x8_sg_h2(ga0, ga1, sga, af0[0], af0[2], af1[0], af1[2]);
            pf_u8x8_sg_h2(gb0, gb1, sgb, af0[1], af0[3], af1[1], af1[3]);
            af0[0] = pf_h2_mul(af0[0], sca); af0[2] = pf_h2_mul(af0[2], sca);
            af1[0] = pf_h2_mul(af1[0], sca); af1[2] = pf_h2_mul(af1[2], sca);
            af0[1] = pf_h2_mul(af0[1], scb); af0[3] = pf_h2_mul(af0[3], scb);
            af1[1] = pf_h2_mul(af1[1], scb); af1[3] = pf_h2_mul(af1[3], scb);
            const uint4 x = __ldg(xp + blk * 32 + ib * 4);
            pf_mma16816(bs, af0, x.x, x.y);
            pf_mma16816(bs, af1, x.z, x.w);
            qab = nqab; sg = nsg;
        }
    }
    v[0] += da * bs[0]; v[1] += da * bs[1];
    v[2] += db * bs[2]; v[3] += db * bs[3];
}

template <int GT, int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32, SPLIT == 9 ? 4 : 6) k_m1_gu_iq_mma(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    const int32_t* __restrict__ topk_idx,
    const uint16_t* __restrict__ x16_limbs,
    uint16_t* __restrict__ h16) {
    __shared__ float2 part[SPLIT][8];
    const int slot = blockIdx.y;
    const int e = topk_idx[slot];
    if (e < 0) return;
    const InkExpertDev ex = experts[e];
    if (ex.tier > 1) return;
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 8 + gr;
    constexpr int nk = kInkHidden >> 8;
    constexpr size_t kBytes = pf_iq_gu_block_bytes<GT>();
    constexpr size_t rb = (size_t)nk * kBytes;
    const uint8_t* a = body + sizeof(InkGgufExpertHeader) + (size_t)r * rb;
    const uint8_t* b = a + (size_t)kInkInter * rb;
    const uint4* xp = reinterpret_cast<const uint4*>(x16_limbs + (gr == 1 ? (size_t)kInkHidden : 0u)) + t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = split; blk < nk; blk += SPLIT) {
        pf_iq_superblock_mma_m1<GT>(a + (size_t)blk * kBytes, b + (size_t)blk * kBytes, xp, blk, t, v);
    }
    if (t == 0) part[split][gr] = make_float2(v[0] + v[1], v[2] + v[3]);
    __syncthreads();
    if (split || t) return;
    float2 tot = part[0][gr];
#pragma unroll
    for (int i = 1; i < SPLIT; ++i) { tot.x += part[i][gr].x; tot.y += part[i][gr].y; }
    const __half oh = __float2half_rn(situ_f32(tot.x * hdr->gate_scale, tot.y * hdr->up_scale));
    h16[(size_t)slot * kInkInter + r] = *reinterpret_cast<const uint16_t*>(&oh);
}

struct PfIqDnStep { uint32_t da, db, qa, qb; };
__device__ __forceinline__ PfIqDnStep pf_dn_step_load(const uint8_t* a, const uint8_t* b, int k, int t) {
    const uint8_t* ap = a + (size_t)k * 18u;
    const uint8_t* bp = b + (size_t)k * 18u;
    return {pf_ld2_a2(ap), pf_ld2_a2(bp), pf_ld4_a2(ap + 2 + 4 * t), pf_ld4_a2(bp + 2 + 4 * t)};
}

template <int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32) k_m1_dn_iq4nl_mma(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const uint16_t* __restrict__ h16,
    float* __restrict__ y_pair) {
    __shared__ float2 part[SPLIT][8];
    const int slot = blockIdx.y;
    const int e = topk_idx[slot];
    if (e < 0) return;
    const InkExpertDev ex = experts[e];
    if (ex.tier > 1) return;
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 16 + gr;
    constexpr int nk = kInkInter >> 5;
    constexpr size_t rb = (size_t)nk * 18u;
    const uint8_t* a = body + (size_t)ex.dn_off + (size_t)r * rb;
    const uint8_t* b = a + 8u * rb;
    const uint2* xp = reinterpret_cast<const uint2*>(h16 + (size_t)slot * kInkInter) + t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (split < nk) {
        PfIqDnStep cur = pf_dn_step_load(a, b, split, t);
        for (int k = split; k < nk; k += SPLIT) {
            PfIqDnStep nxt = cur;
            if (k + SPLIT < nk) nxt = pf_dn_step_load(a, b, k + SPLIT, t);
            const uint32_t la = pf_iq4nl_lut4(cur.qa, false), lb = pf_iq4nl_lut4(cur.qb, false);
            const uint32_t ha = pf_iq4nl_lut4(cur.qa, true),  hb = pf_iq4nl_lut4(cur.qb, true);
            const uint32_t af0[4] = {pf_i8_pair_lo(la), pf_i8_pair_lo(lb), pf_i8_pair_hi(la), pf_i8_pair_hi(lb)};
            const uint32_t af1[4] = {pf_i8_pair_lo(ha), pf_i8_pair_lo(hb), pf_i8_pair_hi(ha), pf_i8_pair_hi(hb)};
            const uint2 xl = __ldg(xp + k * 8), xh = __ldg(xp + k * 8 + 4);
            float bs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            pf_mma16816(bs, af0, xl.x, xl.y);
            pf_mma16816(bs, af1, xh.x, xh.y);
            const float da = f16_to_f32((uint16_t)cur.da), db = f16_to_f32((uint16_t)cur.db);
            v[0] += da * bs[0]; v[2] += db * bs[2];
            cur = nxt;
        }
    }
    if (t == 0) part[split][gr] = make_float2(v[0], v[2]);
    __syncthreads();
    if (split || t) return;
    float2 tot = part[0][gr];
#pragma unroll
    for (int i = 1; i < SPLIT; ++i) { tot.x += part[i][gr].x; tot.y += part[i][gr].y; }
    y_pair[(size_t)slot * kInkHidden + r]     = tot.x * hdr->dn_scale * topk_w[slot];
    y_pair[(size_t)slot * kInkHidden + r + 8] = tot.y * hdr->dn_scale * topk_w[slot];
}

template <int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32) k_m1_dn_q2_0_mma(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const uint16_t* __restrict__ h16,
    float* __restrict__ y_pair) {
    __shared__ float2 part[SPLIT][8];
    const int slot = blockIdx.y;
    const int e = topk_idx[slot];
    if (e < 0) return;
    const InkExpertDev ex = experts[e];
    if (ex.tier > 1) return;
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, gr = lane >> 2, t = lane & 3;
    const int r = blockIdx.x * 16 + gr;
    constexpr int nk = kInkInter >> 6;
    constexpr size_t rb = (size_t)nk * 18u;
    const uint8_t* a = body + (size_t)ex.dn_off + (size_t)r * rb;
    const uint8_t* b = a + 8u * rb;
    const uint4* xp = reinterpret_cast<const uint4*>(h16 + (size_t)slot * kInkInter) + 2 * t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (split < nk) {
        PfIqDnStep cur = pf_dn_step_load(a, b, split, t);
        for (int k = split; k < nk; k += SPLIT) {
            PfIqDnStep nxt = cur;
            if (k + SPLIT < nk) nxt = pf_dn_step_load(a, b, k + SPLIT, t);
            const uint4 x0 = __ldg(xp + k * 8), x1 = __ldg(xp + k * 8 + 1);
            const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            float bs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t qa = cur.qa >> (8 * m), qb = cur.qb >> (8 * m);
                const uint32_t af[4] = {pf_q2_pair_h2(qa), pf_q2_pair_h2(qb), pf_q2_pair_h2(qa >> 4), pf_q2_pair_h2(qb >> 4)};
                pf_mma16816(bs, af, xb[2 * m], xb[2 * m + 1]);
            }
            const float da = f16_to_f32((uint16_t)cur.da), db = f16_to_f32((uint16_t)cur.db);
            v[0] += da * bs[0]; v[2] += db * bs[2];
            cur = nxt;
        }
    }
    if (t == 0) part[split][gr] = make_float2(v[0], v[2]);
    __syncthreads();
    if (split || t) return;
    float2 tot = part[0][gr];
#pragma unroll
    for (int i = 1; i < SPLIT; ++i) { tot.x += part[i][gr].x; tot.y += part[i][gr].y; }
    y_pair[(size_t)slot * kInkHidden + r]     = tot.x * hdr->dn_scale * topk_w[slot];
    y_pair[(size_t)slot * kInkHidden + r + 8] = tot.y * hdr->dn_scale * topk_w[slot];
}

inline bool pf_m1_gu_supported(uint32_t t) {
    return t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 29;
}
inline bool pf_m1_dn_supported(uint32_t t) {
    return t == 20 || t == 42;
}

inline bool gsq_m1_iq_tc(
    cudaStream_t st,
    const InkLayerMoeInfo& info,
    const uint8_t* sec4_base,
    const InkExpertDev* experts,
    InkMoeWorkspace& ws,
    const float* x_f32) {
    static const int m1_on = [] {
        const char* e = std::getenv("SHUNTMOD_INK_M1_IQ_TC");
        if (e && *e) return (e[0] != '0') ? 1 : 0;
        const char* pd = std::getenv("SHUNTMOD_INK_PLANAR_DENSE");
        return (pd && *pd && pd[0] != '0') ? 1 : 0;
    }();
    if (!m1_on && !info.tc_iq) return false;
    if (info.has_sf4 || info.has_mx8 || info.has_sk || info.mixed_gu_dn) return false;
    if (!pf_m1_gu_supported(info.gguf_gu_t) || !pf_m1_dn_supported(info.gguf_dn_t)) return false;

    uint16_t* h16 = reinterpret_cast<uint16_t*>(ws.h_f32);
    uint16_t* x16_limbs = h16 + (size_t)kInkTopK * kInkInter;
    k_m1_f32_to_2limb<<<(kInkHidden + 255) / 256, 256, 0, st>>>(x_f32, x16_limbs, kInkHidden);

    const dim3 g_gu(kInkInter / 8, kInkTopK);
    switch (info.gguf_gu_t) {
        case 16: k_m1_gu_iq_mma<16, 9><<<g_gu, 9 * 32, 0, st>>>(sec4_base, experts, ws.topk_idx, x16_limbs, h16); break;
        case 17: k_m1_gu_iq_mma<17, 9><<<g_gu, 9 * 32, 0, st>>>(sec4_base, experts, ws.topk_idx, x16_limbs, h16); break;
        case 18: k_m1_gu_iq_mma<18, 9><<<g_gu, 9 * 32, 0, st>>>(sec4_base, experts, ws.topk_idx, x16_limbs, h16); break;
        case 19: k_m1_gu_iq_mma<19, 9><<<g_gu, 9 * 32, 0, st>>>(sec4_base, experts, ws.topk_idx, x16_limbs, h16); break;
        case 21: k_m1_gu_iq_mma<21, 9><<<g_gu, 9 * 32, 0, st>>>(sec4_base, experts, ws.topk_idx, x16_limbs, h16); break;
        case 22: k_m1_gu_iq_mma<22, 9><<<g_gu, 9 * 32, 0, st>>>(sec4_base, experts, ws.topk_idx, x16_limbs, h16); break;
        case 29: k_m1_gu_iq_mma<29, 9><<<g_gu, 9 * 32, 0, st>>>(sec4_base, experts, ws.topk_idx, x16_limbs, h16); break;
        default: return false;
    }
    ink_moe_mark(4);
    const dim3 g_dn(kInkHidden / 16, kInkTopK);
    if (info.gguf_dn_t == 20) {
        k_m1_dn_iq4nl_mma<8><<<g_dn, 8 * 32, 0, st>>>(sec4_base, experts, ws.topk_idx, ws.topk_w, h16, ws.y_pair);
    } else {
        k_m1_dn_q2_0_mma<4><<<g_dn, 4 * 32, 0, st>>>(sec4_base, experts, ws.topk_idx, ws.topk_w, h16, ws.y_pair);
    }
    ink_moe_mark(5);
    return true;
}

inline bool pf_supports_type(uint32_t t, int K) {
    switch (t) {
        case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29:
            return (K % 256) == 0;
        case 8: case 20:
            return (K % 32) == 0;
        case 42:
            return (K % 64) == 0;
        default:
            return false;
    }
}

template <bool IS_DOWN>
inline bool pf_launch_decode_f16(
    cudaStream_t st, uint32_t t,
    const uint8_t* sec4_base, const InkExpertDev* experts, int e,
    int row_off, int N, int K, __half* w16) {
    const size_t n8 = ((size_t)N * (size_t)K) >> 3;
    const unsigned gr = (unsigned)((n8 + 255u) / 256u);
    switch (t) {
        case 16: k_pf_decode_f16_q256<16, IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 8), (size_t)N * (K >> 8), w16); return true;
        case 17: k_pf_decode_f16_q256<17, IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 8), (size_t)N * (K >> 8), w16); return true;
        case 18: k_pf_decode_f16_q256<18, IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 8), (size_t)N * (K >> 8), w16); return true;
        case 19: k_pf_decode_f16_q256<19, IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 8), (size_t)N * (K >> 8), w16); return true;
        case 21: k_pf_decode_f16_q256<21, IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 8), (size_t)N * (K >> 8), w16); return true;
        case 22: k_pf_decode_f16_q256<22, IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 8), (size_t)N * (K >> 8), w16); return true;
        case 23: k_pf_decode_f16_q256<23, IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 8), (size_t)N * (K >> 8), w16); return true;
        case 29: k_pf_decode_f16_q256<29, IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 8), (size_t)N * (K >> 8), w16); return true;
        case 20: k_pf_decode_f16_iq4nl<IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 5), (size_t)N * (K >> 5), w16); return true;
        case 42: k_pf_decode_f16_q2_0<IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 6), (size_t)N * (K >> 6), w16); return true;
        case 8:  k_pf_decode_f16_q8_0<IS_DOWN><<<gr, 256, 0, st>>>(sec4_base, experts, e, (size_t)row_off * (K >> 5), (size_t)N * (K >> 5), w16); return true;
        default: return false;
    }
}

inline bool gsq_prefill_tc(
    cudaStream_t st,
    const InkLayerMoeInfo& info,
    const uint8_t* sec4_base,
    const InkExpertDev* experts,
    InkMoeWorkspace& ws,
    const float* x_f32,
    int M) {
    if (M == 1) {
        return gsq_m1_iq_tc(st, info, sec4_base, experts, ws, x_f32);
    }
    static const int pf_on = [] {
        const char* e = std::getenv("SHUNTMOD_INK_PREFILL_TC");
        return !(e && e[0] == '0');
    }();
    static const int pf_min_m = [] {
        const char* e = std::getenv("SHUNTMOD_INK_PREFILL_TC_MIN");
        return e ? std::atoi(e) : 128;
    }();
    static const int gu_split = [] {
        const char* e = std::getenv("SHUNTMOD_INK_PREFILL_GU_SPLIT");
        return e ? std::atoi(e) : 0;
    }();
    static const int dn_split = [] {
        const char* e = std::getenv("SHUNTMOD_INK_PREFILL_DN_SPLIT");
        return e ? std::atoi(e) : 0;
    }();
    if (!pf_on || M < pf_min_m) return false;
    if (info.has_sf4 || info.has_mx8 || info.has_sk || info.mixed_gu_dn) return false;
    if (!pf_supports_type(info.gguf_gu_t, kInkHidden) ||
        !pf_supports_type(info.gguf_dn_t, kInkInter)) return false;

    const InkPfTcCtx& ctx = ink_pf_tc_ctx();
    const int gu_tile = (gu_split >= 2) ? 576 : ((gu_split == 1) ? kInkInter : (2 * kInkInter));
    const int dn_tile = (dn_split >= 2) ? 576 : ((dn_split == 1) ? kInkInter : kInkHidden);
    const size_t need_w16 = (size_t)gu_tile * (size_t)kInkHidden;
    const size_t x_need = (size_t)M * (size_t)kInkHidden;
    if (!ctx.gemm_tn_ldc || !ctx.cublas || !ctx.w16 || ctx.w16_elems < need_w16 ||
        !ctx.x16 || ctx.x16_elems < x_need) return false;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }

    int32_t* h_buf = ink_pf_host_cnt_off();
    if (!h_buf) return false;
    int32_t* h_cnt = h_buf;
    int32_t* h_off = h_buf + kInkExperts;

    const size_t x4 = x_need >> 2;
    k_pf_f32_to_f16_vec4<<<(unsigned)((x4 + 255u) / 256u), 256, 0, st>>>(x_f32, ctx.x16, x4);
    if (cudaMemcpyAsync(h_cnt, ws.tb.cnt, kInkExperts * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    if (cudaMemcpyAsync(h_off, ws.tb.off, (kInkExperts + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;

    const int S = h_off[kInkExperts];
    if (S <= 0) { ink_moe_mark(4); ink_moe_mark(5); return true; }

    __half* rows16 = reinterpret_cast<__half*>(ws.h_f32);
    float*  gu32   = ws.y_pair;

    k_pf_gather_all_x16<<<S, 256, 0, st>>>(ctx.x16, ws.tb.tok_idx, S, rows16);

    for (int e = 0; e < kInkExperts; ++e) {
        const int c = h_cnt[e];
        if (c <= 0) continue;
        const int beg = h_off[e];
        const __half* ex16 = rows16 + (size_t)beg * kInkHidden;
        float* e_gu32 = gu32 + (size_t)beg * (2 * kInkInter);
        for (int r0 = 0; r0 < 2 * kInkInter; r0 += gu_tile) {
            pf_launch_decode_f16<false>(st, info.gguf_gu_t, sec4_base, experts, e, r0, gu_tile, kInkHidden, ctx.w16);
            if (!ctx.gemm_tn_ldc(ctx.cublas, st, gu_tile, c, kInkHidden, ctx.w16, ex16, e_gu32 + r0, 2 * kInkInter)) return false;
        }
    }
    ink_moe_mark(4);

    __half* h16 = rows16;
    k_pf_situ_all_to_f16<<<S, 256, 0, st>>>(sec4_base, experts, ws.topk_idx, ws.tb.pairs, gu32, S, h16);

    const size_t h_total_bytes = (size_t)M * (size_t)kInkTopK * (size_t)kInkInter * sizeof(float);
    const size_t h16_bytes = (((size_t)S * (size_t)kInkInter * sizeof(__half)) + 255u) & ~size_t(255u);
    float* dn_buf = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(ws.h_f32) + h16_bytes);
    const int dn_cap = (int)((h_total_bytes - h16_bytes) / ((size_t)kInkHidden * sizeof(float)));

    int b_start = 0, b_rows = 0;
    auto flush_dn = [&]() {
        if (b_rows > 0) {
            k_pf_scatter_batch_y_pair<<<b_rows, 256, 0, st>>>(
                sec4_base, experts, ws.topk_idx, dn_buf, ws.tb.pairs, ws.topk_w, b_start, b_rows, ws.y_pair);
            b_rows = 0;
        }
    };
    for (int e = 0; e < kInkExperts; ++e) {
        const int c = h_cnt[e];
        if (c <= 0) continue;
        const int beg = h_off[e];
        if (b_rows > 0 && b_rows + c > dn_cap) flush_dn();
        if (b_rows == 0) b_start = beg;
        if (c > dn_cap) {
            for (int off_c = 0; off_c < c; off_c += dn_cap) {
                const int cc = (off_c + dn_cap <= c) ? dn_cap : (c - off_c);
                const __half* eh16 = h16 + (size_t)(beg + off_c) * kInkInter;
                for (int r0 = 0; r0 < kInkHidden; r0 += dn_tile) {
                    pf_launch_decode_f16<true>(st, info.gguf_dn_t, sec4_base, experts, e, r0, dn_tile, kInkInter, ctx.w16);
                    if (!ctx.gemm_tn_ldc(ctx.cublas, st, dn_tile, cc, kInkInter, ctx.w16, eh16, dn_buf + r0, kInkHidden)) return false;
                }
                k_pf_scatter_batch_y_pair<<<cc, 256, 0, st>>>(
                    sec4_base, experts, ws.topk_idx, dn_buf, ws.tb.pairs, ws.topk_w, beg + off_c, cc, ws.y_pair);
            }
            continue;
        }
        const __half* eh16 = h16 + (size_t)beg * kInkInter;
        float* e_dn32 = dn_buf + (size_t)b_rows * kInkHidden;
        for (int r0 = 0; r0 < kInkHidden; r0 += dn_tile) {
            pf_launch_decode_f16<true>(st, info.gguf_dn_t, sec4_base, experts, e, r0, dn_tile, kInkInter, ctx.w16);
            if (!ctx.gemm_tn_ldc(ctx.cublas, st, dn_tile, c, kInkInter, ctx.w16, eh16, e_dn32 + r0, kInkHidden)) return false;
        }
        b_rows += c;
    }
    flush_dn();
    ink_moe_mark(5);
    return true;
}
