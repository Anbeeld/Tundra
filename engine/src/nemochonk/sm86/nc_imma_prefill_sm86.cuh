#pragma once
// Adapted from strata86 tiles. Strata uses exponent byte zero for scale zero.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace strata::nemochonk::sm86::imma {
using U = unsigned;
using BF = __nv_bfloat16;
static_assert(sizeof(U) == 4 && sizeof(BF) == 2);
#define NC35_DEV __device__ __forceinline__

// Generic PRMT, NOT a helper that masks away selector bit 3.
NC35_DEV U perm(U a, U b, U c) {
    U d;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
// 0,1,2,3,4,6,8,12 and 0,127,126,125,124,122,120,116.
// All source bytes < 128: a selector with high bit 1 returns ZERO.
NC35_DEV U four(U x) {
    U p = perm(0x03020100u, 0x0c080604u, x);
    U n = perm(0x7d7e7f00u, 0x74787a7cu, x ^ 0x8888u);
    U y = p | n;
    return y | ((y << 1) & 0x80808080u);
}
NC35_DEV uint2 eight(U x) { return make_uint2(four(x), four(x >> 16)); }

NC35_DEV float ue(unsigned char e) { return __uint_as_float(U(e) << 23); }
NC35_DEV void im(int (&d)[4], U a0, U a1, U a2, U a3, U b0, U b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
NC35_DEV void cp16(void *dst, const void *src, int bytes = 16) {
    U sh = static_cast<U>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(sh), "l"(src), "r"(bytes) : "memory");
}
NC35_DEV void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
NC35_DEV void wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
template <bool MX> using Scale = std::conditional_t<MX, unsigned char, __half>;
template <bool MX> NC35_DEV float ws(Scale<MX> e) {
    if constexpr (MX)
        return 0.5f * ue(e);
    else
        return __half2float(e);
}
// One job = one expert slice. x[G,M,8], sx[G,M], w[G,N,MX?4:8],
// sw[G,N], out[M,N]. Uniform batch, implicit offsets. N%64==0. x,w 16B aligned.
template <bool MX> struct Job {
    const U *x, *w;
    const float *sx;
    const Scale<MX> *sw;
    void *out;
    int M, N, G;
};
template <bool MX, int BM> struct alignas(16) Stage {
    U a[BM][8], b[64][MX ? 4 : 8];
    float xs[BM], bs[64];
};
NC35_DEV int off(int row) { return row & 4; }
template <bool MX, int BM> NC35_DEV void fill(Stage<MX, BM> &s, Job<MX> j, int m, int n, int k) {
    int t = threadIdx.x;
    if (t < 2 * BM) {
        int r = t / 2, h = (t & 1) * 4;
        bool ok = (m + r < j.M);
        cp16(&s.a[r][h ^ off(r)], j.x + 8 * (k * j.M + (ok ? m + r : 0)) + h, ok ? 16 : 0);
    }
    constexpr int words = MX ? 4 : 8;
    if (t < 64 * words / 4) {
        int r = t / (words / 4), h = (4 * t) % words;
        cp16(&s.b[r][h ^ (MX ? 0 : off(r))], j.w + words * (k * j.N + n + r) + h);
    }
    commit();
    if (t < BM) s.xs[t] = (m + t < j.M ? j.sx[k * j.M + m + t] : 0.f);
    if (t < 64) s.bs[t] = ws<MX>(j.sw[k * j.N + n + t]);
}
// 4 warps per 16 rows; warp tile 16x16. Uniform CTA exits only.
template <bool MX, int BM, class Output> static __global__ void tc(Job<MX> job) {
    static_assert(BM == 16 || BM == 32);
    __shared__ Stage<MX, BM> s[2];
    auto j = job;
    int batch = blockIdx.z;
    j.x += batch * j.G * j.M * 8;
    j.w += batch * j.G * j.N * (MX ? 4 : 8);
    j.sx += batch * j.G * j.M;
    j.sw += batch * j.G * j.N;
    Output *out = static_cast<Output *>(j.out) + batch * j.M * j.N;
    int m = BM * blockIdx.y, n = 64 * blockIdx.x;
    if (m >= j.M || n >= j.N || j.G <= 0) return;
    int t = threadIdx.x, warp = t >> 5, g = (t & 31) >> 2, f = t & 3;
    int r = (warp >> 2) * 16 + g, col = (warp & 3) * 16;
    float acc[2][4] = {};
    fill(s[0], j, m, n, 0);
    for (int k = 0; k < j.G; k++) {
        wait0();
        __syncthreads();
        if (k + 1 < j.G) fill(s[(k + 1) & 1], j, m, n, k + 1);
        auto &v = s[k & 1];
        int l = f ^ off(r);
        U a0 = v.a[r][l], a1 = v.a[r + 8][l], a2 = v.a[r][l ^ 4], a3 = v.a[r + 8][l ^ 4];
#pragma unroll
        for (int z = 0; z < 2; z++) {
            int c = col + 8 * z, b = c + g;
            uint2 p;
            if constexpr (MX)
                p = eight(v.b[b][f]);
            else {
                int h = f ^ off(b);
                p = make_uint2(v.b[b][h], v.b[b][h ^ 4]);
            }
            int d[4];
            im(d, a0, a1, a2, a3, p.x, p.y);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float scale = v.xs[r + 8 * (i >> 1)] * v.bs[c + 2 * f + (i & 1)];
                acc[z][i] = fmaf(float(d[i]), scale, acc[z][i]);
            }
        }
        // At the next loop barrier all consumers have finished the current slot.
    }
#pragma unroll
    for (int z = 0; z < 2; z++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int y = m + r + 8 * (i >> 1), x = n + col + 8 * z + 2 * f + (i & 1);
            if (y < j.M) out[y * j.N + x] = Output(acc[z][i]);
        }
    }
}
#undef NC35_DEV
// Offline: row-major blocks -> group-major. Pair K=0..3 with K=16..19
// in one register, and likewise for the other three IMMA lanes.
template <bool MX>
static __global__ void repack(const U *w, const Scale<MX> *s, U *dst, Scale<MX> *ds, int G, int N) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= N * G) return;
    int j = (i % G) * N + i / G;
    i += blockIdx.y * N * G;
    j += blockIdx.y * N * G;
    ds[j] = s[i];
    if constexpr (MX) {
        uint4 a = reinterpret_cast<const uint4 *>(w)[i];
        reinterpret_cast<uint4 *>(dst)[j] =
            make_uint4(__byte_perm(a.x, a.z, 0x5410), __byte_perm(a.x, a.z, 0x7632),
                       __byte_perm(a.y, a.w, 0x5410), __byte_perm(a.y, a.w, 0x7632));
    } else {
        reinterpret_cast<uint4 *>(dst)[2 * j] = reinterpret_cast<const uint4 *>(w)[2 * i];
        reinterpret_cast<uint4 *>(dst)[2 * j + 1] = reinterpret_cast<const uint4 *>(w)[2 * i + 1];
    }
}
// Symmetric Q8_1. No zero point: group sums are unused.
static __global__ void quantize(const BF *x, U *data, float *scales, int M, int G) {
    int i = blockIdx.x * 16 + threadIdx.x / 8, l = threadIdx.x % 8;
    if (i >= M * G) return;
    int j = (i % G) * M + i / G;
    i += blockIdx.y * M * G;
    j += blockIdx.y * M * G;
    uint2 a = reinterpret_cast<const uint2 *>(x)[8 * i + l];
    float vals[4] = {__uint_as_float(a.x << 16), __uint_as_float(a.x & 0xffff0000), __uint_as_float(a.y << 16),
                     __uint_as_float(a.y & 0xffff0000)};
    float m = 0;
#pragma unroll
    for (int u = 0; u < 4; u++)
        m = fmaxf(m, fabsf(vals[u]));
#pragma unroll
    for (int d = 4; d; d /= 2)
        m = fmaxf(m, __shfl_xor_sync(__activemask(), m, d, 8));
    if (!l) scales[j] = m / 127;
    U v = 0;
#pragma unroll
    for (int u = 0; u < 4; u++)
        v |= U(__float2int_rn(m ? vals[u] * 127.f / m : 0) & 255) << (8 * u);
    data[j * 8 + l] = v;
}
template <bool MX>
inline void pack(const void *w, const Scale<MX> *s, U *dst, Scale<MX> *ds, int K, int N, int J,
                 cudaStream_t stream) {
    repack<MX>
        <<<dim3((K / 32 * N + 127) / 128, J), 128, 0, stream>>>(static_cast<const U *>(w), s, dst, ds, K / 32, N);
}
inline void quant(const BF *x, U *q, float *scale, int M, int K, int J, cudaStream_t stream) {
    quantize<<<dim3((M * (K / 32) + 15) / 16, J), 128, 0, stream>>>(x, q, scale, M, K / 32);
}
template <bool MX, class O>
inline void run(const U *q, const float *sx, const U *w, const Scale<MX> *sw, O *out, int M, int N, int K, int J,
                cudaStream_t stream, int tile = 32) {
    Job<MX> job{q, w, sx, sw, out, M, N, K / 32};
    if (tile == 32)
        tc<MX, 32, O><<<dim3(N / 64, (M + 31) / 32, J), 256, 0, stream>>>(job);
    else
        tc<MX, 16, O><<<dim3(N / 64, (M + 15) / 16, J), 128, 0, stream>>>(job);
}
} // namespace strata::nemochonk::sm86::imma
