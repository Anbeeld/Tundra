// Q4 Lite Q8_0 hyper-connection reads. Keep the stock fused_gr TU and its
// dispatch tables intact. The private primitives below match Strata 0.2.43.
#include "hc_q8_bigblk.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/q4_opt.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "../../engine/src/kernels/cuda/s26_tsum.cuh"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace strata::kernels::bigblk {
namespace {
using s26ts::pow2_ceil;
using s26ts::tsum;
using s26ts::tsum_lane;
using s26ts::tsum_token;
constexpr int N = core::kCompiledGeometry.n_embd, HC = core::kCompiledGeometry.hc;
constexpr int LR = core::kCompiledGeometry.hc_lr, D = HC * N, PR = LR + HC;
constexpr int q8_chunk_cols(int n) {
    int best = 128;
    for (int k = 128; k <= 1024; k += 128) if (n % k == 0) best = k;
    return best;
}
constexpr int Q8B = 34, Q8_KC = q8_chunk_cols(N), Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC, Q8_SPB = Q8_KC / 128;
constexpr bool kIsQ4LiteBigBlk = (N == 2048 && HC == 4 && LR == 256 && Q8_KC == 1024);
static_assert(HC == 4 && N % 128 == 0 && N % Q8_KC == 0 && D % Q8_KC == 0 &&
              LR % 32 == 0 && ((Q8_KC / 32) % 2) == 0 && ((LR / 32) % 2) == 0 &&
              (Q8_KC / 4) <= 256 && ((8 * (LR / 32) * Q8B) % 16) == 0 &&
              kFusedGrMaxT == 8 && (PR + 1) * Q8_NKC <= D);
struct GrMulti { const FusedGrArgs* a; };
struct GrQ81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(GrQ81) == 36);
std::atomic<bool> repacked{false};
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
__device__ __forceinline__ uint32_t q8_smem_ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_GR_Q8_TC_SM80 1
__device__ __forceinline__ void gr_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#else
#define STRATA_GR_Q8_TC_SM80 0
#endif

#include "hc_q8_bigblk.cuh"

// Zero-spill, 0-ULP batch-invariant default Q8_0 hyper-connection read (STRATA_HC_Q8_BIGBLK=0).
// Matches the stock gr_down_q8_fast_kernel + gr_up_q8_tc_kernel grid and arithmetic while locking
// the per-float4 sum-of-squares contraction to x-first (identical to T=1 decode SASS on sm_86)
// across all T = 1..8, without modifying the SpillGate-pinned stock fused_gr.cu TU.
constexpr int INV_WARPS = 8, INV_THREADS = 256;
constexpr int INV_UP8_COLS = 8, INV_UP8_BLOCKS = N / INV_UP8_COLS;

__device__ __forceinline__ float gr_ssp4_x_first(float4 r) {
    return fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, __fmul_rn(r.x, r.x))));
}

template <int T, int RPW, bool STREAM_W>
__global__ void __launch_bounds__(INV_THREADS, 2)
gr_down_q8_inv_kernel(const HcBigDown<T> m) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (INV_WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[INV_WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && !m.inj_q8;
    const int nrows = inj ? ((m.w_inj != nullptr && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * INV_WARPS + warp) * RPW;
    const uint8_t* wb = inj ? reinterpret_cast<const uint8_t*>(m.w_inj) : m.w;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    auto load_row_q8 = [&](int r_idx, uint32_t* qr, float* dqr) {
        const uint8_t* row = wb + (size_t) (row0 + r_idx) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dqr[s] = q8_half(q8_ld16(blk));
            qr[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
        }
    };

    [[maybe_unused]] uint32_t q_pf[STREAM_W ? 1 : Q8_SPB];
    [[maybe_unused]] float dq_pf[STREAM_W ? 1 : Q8_SPB];
    if constexpr (!STREAM_W) {
        static_assert(RPW == 1, "STREAM_W=false reserved for RPW=1 to guarantee zero spills");
        if (nrows > 0 && !inj_bf16) load_row_q8(0, q_pf, dq_pf);
    }

    {
        float ssp[P];
#pragma unroll
        for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
        static_assert(Q8_KC / 4 <= INV_THREADS, "one staging chunk per thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            const float4 g = __ldg(reinterpret_cast<const float4*>(m.w_norm + col));
#pragma unroll
            for (int k0 = 0; k0 < T; k0 += 4) {
                constexpr int C_MAX = 4;
                float4 rr[C_MAX], bb[C_MAX];
                float gwk[C_MAX];
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        rr[j] = __ldg(reinterpret_cast<const float4*>(m.R[k] + col));
                        gwk[j] = 0.0f;
                        if (m.apply) {
                            bb[j] = __ldg(reinterpret_cast<const float4*>(m.bo[k] + (col - c * N)));
                            gwk[j] = 2.0f * sigmoidf_(__ldg(m.ij[k] + c) / (float) HC);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        float4 r = rr[j];
                        if (m.apply) {
                            const float4 b = bb[j];
                            r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                            r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                        }
                        if (rg == 0) ssp[k] = gr_ssp4_x_first(r);
                        *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
        if (rg == 0) {
            const float v = tsum<P>(ssp, lane);
            if (owner) red[warp][tk] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < INV_WARPS; ++w) s += red[w][t];
        m.ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    auto compute_row = [&](int r_idx, const uint32_t* qr, const float* dqr) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = __ldg(reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(m.w_inj) + (size_t) row0 * D + (size_t) kc * Q8_KC + v));
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(qr[s], dqr[s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r_idx;
        const float v = tsum<P>(acc, lane);
        if (owner) m.part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    };

    if constexpr (!STREAM_W) {
        compute_row(0, q_pf, dq_pf);
    } else {
#pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows) break;
            uint32_t qs[Q8_SPB];
            float dqs[Q8_SPB];
            if (!inj_bf16) load_row_q8(r, qs, dqs);
            compute_row(r, qs, dqs);
        }
    }
}

template <int T>
__global__ void __launch_bounds__(INV_THREADS)
gr_up_q8_tc_inv_kernel(const HcBigUp<T> m, unsigned* __restrict__ q8_cnt) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    constexpr int STREAM_BYTES = INV_UP8_COLS * NB_UP * Q8B;
    constexpr int STREAM_U4 = STREAM_BYTES / 16;
    __shared__ alignas(16) int8_t lo_q[8][LR];
    __shared__ float lo_d[8][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float g_out[T][HC][INV_UP8_COLS];
    __shared__ float p_acc[4][HC][8][INV_UP8_COLS];
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * INV_UP8_COLS;

    if (t < T * HC) {
        const int k = (T == 1) ? 0 : (t / HC);
        const int c = (T == 1) ? t : (t - k * HC);
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += m.ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.eps));
        rsS[k][c] = r;
        if (blockIdx.x == 0) {
            if constexpr (T == 1) m.rs[0][c] = r;
            else m.rs[k][c] = r;
        }
    }

    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.w + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) s_w[lc][u] = __ldg(src4 + u);
    }
    __syncthreads();

    for (int kb = warp; kb < T * NB_UP; kb += INV_WARPS) {
        const int k = kb / NB_UP;
        const int b = kb - k * NB_UP;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += m.part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        lo_q[k][r] = (int8_t) qv;
        if (lane == 0) lo_d[k][b] = dx;
    }
    if (blockIdx.x == 0 && m.has_inj && t < T * HC) {
        const int k = (T == 1) ? 0 : (t / HC);
        const int ir = (T == 1) ? t : (t - k * HC);
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += m.part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if constexpr (T == 1) m.inj[0][ir] = sum;
        else m.inj[k][ir] = sum;
    }
    __syncthreads();

    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4;
    const int b_end = ((kh + 1) * NB_UP) / 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = b_start; b < b_end; ++b) {
        const uint8_t* blk0 = w0 + b * Q8B;
        const uint8_t* blk1 = w1 + b * Q8B;
        const float dw0 = q8_half(q8_smem_ld16(blk0));
        const float dw1 = q8_half(q8_smem_ld16(blk1));
        const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
        const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
        const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
        const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    if (t < T * HC * INV_UP8_COLS) {
        const int tk = (T == 1) ? 0 : (t >> 5);
        const int sc = (t >> 3) & 3;
        const int dd = t & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const float* R_ptr = (T == 1) ? m.R[0] : m.R[tk];
        float rv = R_ptr[r_idx];
        if (m.apply) {
            const float* ij_ptr = (T == 1) ? m.ij[0] : m.ij[tk];
            const float* bo_ptr = (T == 1) ? m.bo[0] : m.bo[tk];
            float* Ro_ptr = (T == 1) ? m.R_out[0] : m.R_out[tk];
            const float gw = 2.0f * sigmoidf_(ij_ptr[sc] / (float) HC);
            rv = fmaf(bo_ptr[d0 + dd], gw, rv);
            Ro_ptr[r_idx] = rv;
        }
        g_out[tk][sc][dd] = (rv * m.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
    }
    __syncthreads();

    if (t < T * INV_UP8_COLS) {
        const int k = (T == 1) ? 0 : (t >> 3);
        const int col = t & 7;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        float* mix_ptr = (T == 1) ? m.mixed[0] : m.mixed[k];
        mix_ptr[d0 + col] = sum / (float) HC;
    }

    if (!m.write_q8) return;

    // Fused Q8_1 tail (4 blocks per 32-column group), bitwise identical to gr_q8_tail_n<4>.
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (t == 0) {
        unsigned* c = q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == 3u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (warp >= T) return;
    const int c0_q = (d0 / 32) * 32;
    const float* mix_q = (T == 1) ? m.mixed[0] : m.mixed[warp];
    uint8_t* q81_q = (T == 1) ? m.q81[0] : m.q81[warp];
    const float xi = *reinterpret_cast<const volatile float*>(mix_q + c0_q + lane);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t q = q8_1_quant(xi, d, amax);
    GrQ81* y = reinterpret_cast<GrQ81*>(q81_q) + c0_q / 32;
    y->qs[lane] = q;
    if (lane == 0) y->ds = q8_1_ds(d, sum);
#else
    (void) m; (void) q8_cnt;
#endif
}

static bool hc_q8_inv_on() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int ma = 0;
        cudaFuncAttributes fa{};
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
        const bool tc_bin = cudaFuncGetAttributes(&fa, gr_up_q8_tc_inv_kernel<1>) == cudaSuccess &&
                            fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (swapped) cudaThreadExchangeStreamCaptureMode(&mode);
        const bool good = tc_bin && cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && ma >= 8;
        if (!good) (void) cudaGetLastError();
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

static std::atomic<long long> g_hc_q8_inv_reads{ 0 };

static bool hc_q8_inv_switches() {
    auto zero = [](const char* v) { return !v || !*v || std::strcmp(v, "0") == 0; };
    auto one_or_unset = [](const char* v) { return !v || !*v || std::strcmp(v, "1") == 0; };
    static const bool static_ok =
        one_or_unset(std::getenv("STRATA_HC_Q8_TC")) &&
        zero(std::getenv("STRATA_HC_Q8_FAST")) &&
        zero(std::getenv("STRATA_HC_Q8_UP_FAST")) &&
        zero(std::getenv("STRATA_HC_SOA128")) &&
        zero(std::getenv("STRATA_HC_Q8_Q4")) &&
        zero(std::getenv("STRATA_GR_DOWN_NOSPILL")) &&
        zero(std::getenv("STRATA_GR_DOWN_RPW")) &&
        zero(std::getenv("STRATA_GR_Q8_DOWN_MODE")) &&
        zero(std::getenv("STRATA_GR_Q8_UP_COLS")) &&
        one_or_unset(std::getenv("STRATA_TSUM")) &&
        one_or_unset(std::getenv("STRATA_GR_Q8_PFS"));
    return static_ok;
}

template <int T>
static void launch_hc_q8_inv(const GrMulti& m, float* part, float* ssg, cudaStream_t st,
                             unsigned long long* stamp_buf, int stamp_i0, bool write_q8) {
    HcBigDown<T> d{};
    HcBigUp<T> u{};
    for (int t = 0; t < T; ++t) {
        const FusedGrArgs& a = m.a[t];
        d.R[t] = u.R[t] = a.R; d.bo[t] = u.bo[t] = a.bo_prev; d.ij[t] = u.ij[t] = a.inj_prev;
        u.R_out[t] = a.R_out; u.rs[t] = a.rs; u.inj[t] = a.inject_out; u.mixed[t] = a.mixed; u.q81[t] = a.q8_mixed;
    }
    const FusedGrArgs& a = m.a[0];
    d.w_norm = u.w_norm = a.w_norm; d.w = a.q8_down; u.w = a.q8_up; d.inj_q8 = a.q8_inject != nullptr;
    d.w_inj = d.inj_q8 ? (const void*) a.q8_inject : a.w_inject; u.has_inj = d.w_inj != nullptr;
    d.part = part; d.ssg = ssg; u.part = part; u.ssg = ssg; d.apply = u.apply = a.apply;
    u.write_q8 = write_q8; u.eps = a.eps;
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    if constexpr (T == 1) {
        gr_down_q8_inv_kernel<1, 1, false><<<dim3(LR / (INV_WARPS * 1) + 1, Q8_NKC), INV_THREADS, 0, st>>>(d);
    } else {
        gr_down_q8_inv_kernel<T, 4, true><<<dim3(LR / (INV_WARPS * 4) + 1, Q8_NKC), INV_THREADS, 0, st>>>(d);
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_q8_tc_inv_kernel<T><<<INV_UP8_BLOCKS, INV_THREADS, 0, st>>>(u, write_q8 ? a.q8_cnt : nullptr);
    g_hc_q8_inv_reads.fetch_add(1, std::memory_order_relaxed);
}
}  // namespace

// In-place projection repacking is irreversible. Be conservative if any
// model in this process has used it, even if the environment later changes.
void note_repack() { repacked.store(true); }
long long reads() { return g_hc_q8_bigblk_reads.load(); }
long long inv_reads() { return g_hc_q8_inv_reads.load(); }

bool try_read(const FusedGrArgs* a, int n, float* scratch, void* stream,
              unsigned long long* stamps, int index, bool* wrote_q8) {
    if (wrote_q8) *wrote_q8 = false;
    bool want_q8 = false;
    if (repacked.load() || !accepts_window(a, n, scratch, &want_q8)) return false;
    const auto enabled = std::getenv("STRATA_HC_Q8_BIGBLK");
    const bool use_bigblk = kIsQ4LiteBigBlk && core::q4_opt_enabled() && enabled && *enabled == '1' &&
                            switches(enabled, std::getenv("STRATA_HC_Q8_TC"), std::getenv("STRATA_HC_Q8_FAST"),
                                     std::getenv("STRATA_HC_Q8_UP_FAST"), std::getenv("STRATA_HC_SOA128")) &&
                            hc_q8_bigblk_on();
    const bool use_inv = !use_bigblk && hc_q8_inv_switches() && hc_q8_inv_on();
    if (!use_bigblk && !use_inv) return false;
    auto st = static_cast<cudaStream_t>(stream);
    for (int c0 = 0; c0 < n; c0 += kFusedGrMaxT) {
        const int ct = (n - c0 < kFusedGrMaxT) ? (n - c0) : kFusedGrMaxT;
        FusedGrArgs slice_args[kFusedGrMaxT];
        for (int k = 0; k < ct; ++k) slice_args[k] = a[c0 + k];
        slice_args[0].q8_cnt = want_q8 ? a[0].q8_cnt : nullptr;
        const GrMulti m{slice_args};
        float* slice_part = scratch + (size_t) c0 * D;
        float* slice_ssg = slice_part + (size_t) ct * Q8_NKC * PR;
        unsigned long long* slice_stamps = (c0 == 0) ? stamps : nullptr;
        if (use_bigblk) {
            switch (ct) {
#define CASE(T) case T: launch_hc_q8_bigblk<T>(m, slice_part, slice_ssg, st, slice_stamps, index, want_q8); break
                CASE(1); CASE(2); CASE(3); CASE(4); CASE(5); CASE(6); CASE(7); CASE(8);
#undef CASE
                default: return false;
            }
        } else {
            switch (ct) {
#define CASE(T) case T: launch_hc_q8_inv<T>(m, slice_part, slice_ssg, st, slice_stamps, index, want_q8); break
                CASE(1); CASE(2); CASE(3); CASE(4); CASE(5); CASE(6); CASE(7); CASE(8);
#undef CASE
                default: return false;
            }
        }
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        std::fprintf(stderr, "Q8 hyper-connection read: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
    if (wrote_q8) *wrote_q8 = want_q8;
    return true;
}

bool try_read(const FusedGrArgs* a, int n, float* scratch, void* stream, unsigned long long* stamps, int index) {
    bool want_q8 = false;
    if (!accepts_window(a, n, scratch, &want_q8) || !want_q8) return false;
    bool wrote_q8 = false;
    return try_read(a, n, scratch, stream, stamps, index, &wrote_q8) && wrote_q8;
}
}  // namespace strata::kernels::bigblk
