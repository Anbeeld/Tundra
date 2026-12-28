// SPDX-License-Identifier: MIT
// The per-row normalization, rotation and candidate indexing follow ds4_kernels.cu.
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT).
// See third_party/project-maya/NOTICE.md and third_party/project-maya/LICENSE.
#include "ds4_kv_ops.cuh"
#include "ds4_numerics.cuh"
#include <cfloat>
#include <type_traits>

namespace strata::ds4::cache {
namespace {
constexpr int threads = 256;
constexpr unsigned full = 0xffffffffu;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(full, v, i);
    return v;
}

__device__ __forceinline__ float encode(uint8_t* row, int fmt, int d, int e, float x) {
    x = kv_finite(x);
    if (fmt == kKvBf16 || fmt == kKvF16) {
        const float limit = fmt == kKvBf16 ? kv_scale_value(0x7f7f) : 65504.f;
        x = fminf(limit, fmaxf(-limit, x));
        const uint16_t bits = fmt == kKvBf16 ? bf16_rn(x) : __half_as_ushort(__float2half(x));
        reinterpret_cast<uint16_t*>(row)[e] = bits;
        return fmt == kKvBf16 ? kv_scale_value(bits) : __half2float(__ushort_as_half(bits));
    }
    float peak = fabsf(x);
#pragma unroll
    for (int i = 16; i; i >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, i));
    const uint16_t bits = kv_scale_bits(peak, fmt);
    const float scale = kv_scale_value(bits);
    const int q = kv_quantize(x, scale, fmt);
    if ((e & 31) == 0)
        reinterpret_cast<uint16_t*>(row + (fmt == kKvQ8 ? d : d / 2))[e / 32] = bits;
    if (fmt == kKvQ8) row[e] = uint8_t(q + 128);
    else {
        const int hi = __shfl_down_sync(full, q + 8, 1);
        if ((e & 1) == 0) row[e / 2] = uint8_t((q + 8) | (hi << 4));
    }
    return q * scale;
}

__device__ __forceinline__ float decode(const uint8_t* row, int fmt, int d, int e) {
    if (fmt == kKvFp8) return e4m3_value(row[e]) * __uint_as_float(unsigned(row[d + e / 32]) << 23);
    if (fmt == kKvBf16) return kv_scale_value(reinterpret_cast<const uint16_t*>(row)[e]);
    if (fmt == kKvF16) return __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(row)[e]));
    return kv_integer_value(row, d, e, fmt);
}

// An explicit window stores the exact serialized bits in the consumed F32
// projection as well as the working BF16 row. CKV/index must keep x intact.
__global__ void pack_rows(const float* x, int d, long long stride, Finish f) {
    const int tid = threadIdx.x, lane = tid & 31;
    const float* src = x + blockIdx.x * stride;
    float v[2] = {};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = j * threads + tid;
        if (e < d) v[j] = kv_finite(src[e]);
    }
    if (f.w) {
        __shared__ float sums[threads / 32];
        const float part = warp_sum(v[0] * v[0] + v[1] * v[1]);
        if (!lane) sums[tid / 32] = part;
        __syncthreads();
        const float norm = rsqrtf(warp_sum(lane < threads / 32 ? sums[lane] : 0.f) / d + f.eps);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = j * threads + tid;
            if (e < d) v[j] = v[j] * norm * f.w[e];
        }
    }
    if (f.rd > 0) {
        const int pos = f.pos + int(blockIdx.x / f.vpp) * f.pos_step;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = j * threads + tid - (d - f.rd);
            const float peer = __shfl_xor_sync(full, v[j], 1);
            if (i >= 0 && i < f.rd) {
                const float ang = float(pos) * f.freqs[i / 2];
                const float sn = f.inverse ? -sinf(ang) : sinf(ang);
                v[j] = (i & 1) ? peer * sn + v[j] * cosf(ang) : v[j] * cosf(ang) - peer * sn;
            }
        }
    }
    __syncthreads();  // all reads precede any in-place write
    uint8_t* row = f.pdst + blockIdx.x * f.pdst_stride;
    const size_t pad = kv_payload_bytes(f.quant, d) + tid;
    if (pad < kv_row_bytes(f.quant, d)) row[pad] = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int e = j * threads + tid;
        if (e >= d) break;  // whole warps only
        const float y = encode(row, f.quant, d, e, v[j]);
        if (f.dst) f.dst[blockIdx.x * f.dst_stride + e] = bf16_rn(y);
    }
}

__global__ void ring_read(const uint8_t* ring, uint16_t* ext, long long p0, int n, int d, int fmt) {
    const long long p = p0 - n + blockIdx.x;
    const uint8_t* row = ring + size_t(p >= 0 ? p % n : 0) * kv_row_bytes(fmt, d);
    for (int e = threadIdx.x; e < d; e += blockDim.x)
        ext[size_t(blockIdx.x) * d + e] = p >= 0 ? bf16_rn(decode(row, fmt, d, e)) : 0;
}

__global__ void ring_write(const uint8_t* src, long long stride, uint8_t* ring, long long p0,
                           int n, int count, size_t bytes, uint8_t* backup) {
    const int t = blockIdx.x;
    if (count - t > n) return;
    uint8_t* dst = ring + size_t((p0 + t) % n) * bytes;
    for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) {
        if (backup) backup[size_t(t) * bytes + i] = dst[i];
        dst[i] = src[t * stride + i];
    }
}

__global__ void ring_undo(RingBatch batch, long long p0, int n, int keep, size_t bytes) {
    const int t = keep + blockIdx.x;
    uint8_t* dst = batch.ring[blockIdx.y] + size_t((p0 + t) % n) * bytes;
    const uint8_t* src = batch.bak[blockIdx.y] + size_t(t) * bytes;
    for (size_t i = threadIdx.x; i < bytes; i += blockDim.x) dst[i] = src[i];
}

template<int F>
__global__ void __launch_bounds__(threads) index_scores(const float* q, const float* w, const uint8_t* keys,
                                                       int h, int n, const int* cand, int cs, int blk,
                                                       Rows r, float* out, long long os) {
    constexpr int d = 128;
    extern __shared__ float queries[];
    const int t = blockIdx.y;
    for (int i = threadIdx.x; i < h * d; i += blockDim.x) queries[i] = q[size_t(t) * h * d + i];
    if (threadIdx.x < h) queries[h * d + threadIdx.x] = w[size_t(t) * 64 + threadIdx.x];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float& result = out[t * os + i];
    // Frame descriptors use n/k; chunked index scoring uses gen 1 (all
    // available rows) or gen 2 (a candidate block list from the prior slab).
    const int available = r.gen ? int((r.p0 + t + 1) / r.R) : r.n[t];
    int p = i;
    if (cand) {
        const int blocks = r.gen ? min(r.ccap, (available + r.blk - 1) / r.blk) : r.k[t];
        if (i / blk >= blocks) { result = -INFINITY; return; }
        p = cand[size_t(t) * cs + i / blk] * blk + i % blk;
    }
    if (p < 0 || p >= available) { result = -INFINITY; return; }
    const uint8_t* row = keys + size_t(p) * kv_row_bytes(F, d);
    float acc[32] = {};
#pragma unroll 2
    for (int j = 0; j < d; j += 8) {
        float key[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) key[e] = decode(row, F, d, j + e);
#pragma unroll
        for (int a = 0; a < 32; ++a) {
            if (a >= h) break;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[a] += queries[a * d + j + e] * key[e];
        }
    }
    float s = 0;
#pragma unroll
    for (int a = 0; a < 32; ++a) {
        if (a >= h) break;
        s += fmaxf(acc[a], 0.f) * queries[h * d + a];
    }
    result = s;
}

// A warp streams every eighth selected row. Merge the eight online softmax
// states with one sink, without allocating an uncompressed context or using
// the native FP4 scratch decoder for a different layout of the same width.
template<int F>
__global__ void __launch_bounds__(threads, 3) attention(const float* q, const uint16_t* win, const uint8_t* ckv,
                                                        const int* sel, int ss, AttnRows a, const float* sink,
                                                        int h, float scale, float* out) {
    constexpr int d = 512, warps = threads / 32;
    const int t = blockIdx.y, head = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const size_t off = (size_t(t) * h + head) * d;
    int w0, nw, ns;
    if (a.gen) {
        const long long ta = a.t0 + t;
        w0 = int(max(a.win - a.p0, ta + 1));
        nw = int(a.win + ta + 1 - w0);
        ns = a.R ? int(min((long long) a.kcap, (a.p0 + ta + 1) / a.R)) : 0;
    } else {
        w0 = a.win0[t]; nw = a.nwin[t]; ns = a.nsel[t];
    }
    float query[16], acc[16] = {}, m = -FLT_MAX, sum = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) query[j] = q[off + j * 32 + lane];
    for (int i = warp; i < nw + ns; i += warps) {
        const uint16_t* w = i < nw ? win + size_t(w0 + i) * d : nullptr;
        const uint8_t* row = w ? nullptr : ckv + size_t(sel[size_t(t) * ss + i - nw]) * kv_row_bytes(F, d);
        float v[16], dot = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int e = j * 32 + lane;
            v[j] = w ? kv_scale_value(w[e]) : kv_scale_value(bf16_rn(decode(row, F, d, e)));
            dot += v[j] * query[j];
        }
        dot = warp_sum(dot) * scale;
        const float next = fmaxf(m, dot);
        const float alpha = expf(m - next), beta = expf(dot - next);
        sum = sum * alpha + beta;
        m = next;
#pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = acc[j] * alpha + v[j] * beta;
    }
    __shared__ float partial[warps][d];
    __shared__ float2 stats[warps];
    if (!lane) stats[warp] = make_float2(m, sum);
#pragma unroll
    for (int j = 0; j < 16; ++j) partial[warp][j * 32 + lane] = acc[j];
    __syncthreads();
    float mx = sink[head];
#pragma unroll
    for (int i = 0; i < warps; ++i) mx = fmaxf(mx, stats[i].x);
    float den = expf(sink[head] - mx), lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < warps; ++i) {
        const float factor = expf(stats[i].x - mx);
        den += factor * stats[i].y;
        lo += factor * partial[i][threadIdx.x];
        hi += factor * partial[i][threadIdx.x + threads];
    }
    out[off + threadIdx.x] = lo / den;
    out[off + threadIdx.x + threads] = hi / den;
}

template<typename Fn> void dispatch(int fmt, Fn fn) {
    switch (fmt) {
        case kKvF16: fn(std::integral_constant<int, kKvF16>{}); break;
        case kKvFp8: fn(std::integral_constant<int, kKvFp8>{}); break;
        case kKvQ8:  fn(std::integral_constant<int, kKvQ8>{}); break;
        case kKvQ4:  fn(std::integral_constant<int, kKvQ4>{}); break;
    }
}
} // namespace

void pack(const float* x, int n, int d, long long stride, const Finish& f, cudaStream_t s) {
    if (n > 0) pack_rows<<<n, threads, 0, s>>>(x, d, stride, f);
}
void read_ring(const uint8_t* ring, uint16_t* ext, int64_t p, int n, int d, cudaStream_t s, int fmt) {
    ring_read<<<n, threads, 0, s>>>(ring, ext, p, n, d, fmt);
}
void write_ring(uint8_t* ring, int64_t p, int n, int t, int d, cudaStream_t s, uint8_t* bak, const Finish& f) {
    if (t > 0) ring_write<<<t, threads, 0, s>>>(f.pdst, f.pdst_stride, ring, p, n, t, kv_row_bytes(f.quant, d), bak);
}
void restore(const RingBatch& b, int64_t p, int n, int keep, int t, size_t bytes, cudaStream_t s) {
    if (t > keep && b.n > 0) ring_undo<<<dim3(t - keep, b.n), threads, 0, s>>>(b, p, n, keep, bytes);
}
void score(const float* q, const float* w, const void* k, int h, int t, int n, const int* cand, int cs, int blk,
           const Rows& r, float* out, long long os, cudaStream_t s, int fmt) {
    if (n <= 0 || t <= 0) return;
    dispatch(fmt, [&](auto f) {
        index_scores<decltype(f)::value><<<dim3((n + threads - 1) / threads, t), threads, h * 129 * sizeof(float), s>>>(
            q, w, static_cast<const uint8_t*>(k), h, n, cand, cs, blk, r, out, os);
    });
}
void attend(const float* q, const uint16_t* win, const void* k, const int* sel, int ss, const AttnRows& a,
            const float* sink, int h, int t, float scale, float* out, cudaStream_t s, int fmt) {
    if (t <= 0 || h <= 0) return;
    dispatch(fmt, [&](auto f) {
        attention<decltype(f)::value><<<dim3(h, t), threads, 0, s>>>(
            q, win, static_cast<const uint8_t*>(k), sel, ss, a, sink, h, scale, out);
    });
}
} // namespace strata::ds4::cache
