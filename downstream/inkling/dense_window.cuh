// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// Included in strata::ink. Split a signed activation into two base-128
// digits per channel. Each eight-weight partial fits in int32. The same
// lane processes the same K offsets for every possible tree width.
struct Q8pWindow {
    uint4* digits;
    float* scale;
};
__device__ __forceinline__ void q8p_pack(Q8pWindow dst, int blk, float x) {
    const int lane = threadIdx.x % 32;
    float a = fabsf(x);
#pragma unroll
    for (int n = 16; n; n /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, n));
    const int z = __float2int_rn(x * (a > 0 ? 16256.f / a : 0.f));
    const int hi = (z + 64) >> 7;
    int8_t* p = reinterpret_cast<int8_t*>(dst.digits + blk * 4 + lane / 8);
    p[lane % 8] = int8_t(hi);
    p[8 + lane % 8] = int8_t(z - hi * 128);
    if (!lane) dst.scale[blk] = a * (1.f / 16256.f);
}
__global__ void __launch_bounds__(256) k_q8p_digits(
        Q8pWindow dst, int groups, const float* q, const float* k, const float* v) {
    const int ix = blockIdx.x * 256 + threadIdx.x;
    const int part = blockIdx.y;
    if (ix / 32 < groups)
        q8p_pack(dst, part * groups + ix / 32, (part == 0 ? q : part == 1 ? k : v)[ix]);
}

inline int q8p_digits_mode() {
    static const int on = [] {
        const char* e = std::getenv("SHUNTMOD_INK_PLANAR_DIGITS");
        return e ? std::atoi(e) : 1;
    }();
    return on;
}
struct Q8pStore {
    __device__ __forceinline__ void operator()(float* out, int i, float v) const { out[i]=v; }
};

struct Q8pOutput { float *q, *rel, *gate, *k, *v, *sink; };
template<int K, int T, class Store=Q8pStore>
__global__ void __launch_bounds__(128) k_q8p_window(
        const int8_t* __restrict__ q, const uint16_t* __restrict__ d,
        Q8pWindow x, Q8pOutput y, int M, bool shared, int rows, Store store = {}) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int off = 0, stride = 2304, plane = 0;
    float* out = y.q;
    if constexpr (K == 2304) {
        stride = 3072;
        if (row >= 8576) { off = 8576; stride = 24; out = y.sink; }
        else if (row >= 7552) { off = 7552; stride = 1024; out = y.v; plane = 2; }
        else if (row >= 6528) { off = 6528; stride = 1024; out = y.k; plane = 1; }
        else if (row >= 3456) { off = 3456; out = y.gate; }
        else if (row >= 3072) { off = 3072; stride = 384; out = y.rel; }
    }
    const int base = T * blockIdx.y;
    const int start = base + (shared ? 0 : M * plane);
    constexpr int groups = K / 32;
    float sum[T] = {};
#pragma unroll 3
    for (int i = lane; i < K / 8; i += 32) {
        const uint2 w = __ldg(reinterpret_cast<const uint2*>(q) + row * (K / 8) + i);
        const float scale = f16_to_f32(__ldg(d + row * groups + i / 4));
#pragma unroll
        for (int j = 0; j < T; ++j) {
            if (base + j >= M) continue;
            const uint4 u = __ldg(x.digits + (start + j) * (K / 8) + i);
            const int hi = __dp4a((int)w.x, (int)u.x, __dp4a((int)w.y, (int)u.y, 0));
            const int z = __dp4a((int)w.x, (int)u.z, __dp4a((int)w.y, (int)u.w, hi * 128));
            const float xs = __ldg(x.scale + (start + j) * groups + i / 4);
            sum[j] = fmaf((float)z, scale * xs, sum[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < T; ++j) {
        const float a = q8p_wsum(sum[j]);
        if (!lane && base + j < M) store(out, (base + j) * stride + row - off, a);
    }
#endif
}

// A 16x8 MMA consumes both digits for four tokens. Input channels in each
// group of 32 have the same permutation in A and B, so no transpose or
// cross-lane conversion of the packed weights is necessary.
template<int K, class Store=Q8pStore>
__global__ void __launch_bounds__(256) k_q8p_digit_tile(
        const int8_t* __restrict__ q, const uint16_t* __restrict__ d,
        Q8pWindow x, Q8pOutput y, int M, bool shared, int rows, Store store = {}) {
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5;
    const int g = lane / 4, t = lane & 3;
    const int row = blockIdx.x * 16 + g;
    int off = 0, stride = 2304, plane = 0;
    float* out = y.q;
    if constexpr (K == 2304) {
        stride = 3072;
        if (row >= 8576) { off = 8576; stride = 24; out = y.sink; }
        else if (row >= 7552) { off = 7552; stride = 1024; out = y.v; plane = 2; }
        else if (row >= 6528) { off = 6528; stride = 1024; out = y.k; plane = 1; }
        else if (row >= 3456) { off = 3456; out = y.gate; }
        else if (row >= 3072) { off = 3072; stride = 384; out = y.rel; }
    }
    const int base = shared ? 0 : M * plane;
    const int token = blockIdx.y * 4 + t;
    const int load = base + min((int)blockIdx.y * 4 + g / 2, M-1);
    const int scale = base + min(token,M-1);
    constexpr int groups = K / 32;
    float a = 0, b = 0;
#pragma unroll 3
    for (int k = split; k < groups; k += 8) {
        const int i = row * groups + k;
        const uint2* w = reinterpret_cast<const uint2*>(q) + 4*i + t;
        const uint2 w0 = __ldg(w), w1 = __ldg(w + K);
        const uint2* u = reinterpret_cast<const uint2*>(x.digits) + (load * groups + k) * 8;
        const uint2 v = __ldg(u + 2*t + (g&1));
        const float xs = __ldg(x.scale + scale * groups + k);
        const float d0 = f16_to_f32(__ldg(d + i)), d1 = f16_to_f32(__ldg(d + i + 8*groups));
        int32_t c[4] = {};
        mma_m16n8k32_s8(c, w0.x, w1.x, w0.y, w1.y, v.x, v.y);
        a = fmaf((float)(c[0]*128 + c[1]), d0*xs, a);
        b = fmaf((float)(c[2]*128 + c[3]), d1*xs, b);
    }
    __shared__ float2 partial[8][32];
    partial[split][lane] = make_float2(a,b);
    __syncthreads();
    if (split || token >= M) return;
    float2 v = partial[0][lane];
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        v.x += partial[j][lane].x;
        v.y += partial[j][lane].y;
    }
    store(out, token * stride + row - off, v.x);
    if (row + 8 < rows) store(out, token * stride + row - off + 8, v.y);
}

template<int K>
inline bool q8p_window(cudaStream_t st, const int8_t* q, const uint16_t* d, int rows,
        int M, __half* scratch, size_t cap, const float* a, const float* b,
        const float* c, bool shared, Q8pOutput y, bool packed=false) {
    const int on = q8p_digits_mode();
    const int planes = shared ? 1 : 3;
    const int groups = M * (K / 32);
    if (!on || M > 8 || !scratch || cap * sizeof(__half) < (size_t)planes * groups * 68) return false;
    Q8pWindow x{reinterpret_cast<uint4*>(scratch), reinterpret_cast<float*>(scratch + planes * M * K)};
    if (!packed) k_q8p_digits<<<dim3(groups / 8, planes), 256, 0, st>>>(x, groups, a, b, c);
    if (on == 2) {
        k_q8p_digit_tile<K><<<dim3((rows+15)/16, (M+3)/4), 256, 0, st>>>(q,d,x,y,M,shared,rows);
        return true;
    }
    const int grid = rows / 4;
    if (M == 1) k_q8p_window<K, 1><<<grid, 128, 0, st>>>(q, d, x, y, M, shared, rows);
    else if (M == 2) k_q8p_window<K, 2><<<grid, 128, 0, st>>>(q, d, x, y, M, shared, rows);
    else k_q8p_window<K, 4><<<dim3(grid, (M + 3) / 4), 128, 0, st>>>(q, d, x, y, M, shared, rows);
    return true;
}
