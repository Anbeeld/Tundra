#include "common.cuh"
#include "../nc_mxfp4_decode_sm86.cuh"
#include <cooperative_groups.h>
// Single grid for both projections. Benchmark only on GA102 with at least
// 128 resident CTAs. 40 rows per CTA per round for W1, one per CTA for W2.
namespace strata::nemochonk::sm86::decode {
static __global__ void __launch_bounds__(320, 2)
    persistent(const B *x, Pool p, const int *ids, const float *wt, Work z, float *y) {
    int t = threadIdx.x, l = t % 8;
#pragma unroll 1
    for (int k = 0; k < 2; k++) {
        int off = (k * 128 + blockIdx.x) * 40 + t / 8;
        const uint8_t *a = p.data + p.stride * ids[off / 1024];
        int g = off % 1024 * 24;
        float d = 0;
#pragma unroll
        for (int j = l; j < 24; j += 8) {
            uint4 b = read_weight<false>(reinterpret_cast<const uint4 *>(a) + g + j);
            float sc = .5f * __uint_as_float(unsigned(a[p.s1 + g + j]) << 23);
            d += block_dot<false>(b, j, x, nullptr, nullptr, sc);
        }
        for (int m = 4; m; m /= 2)
            d += __shfl_xor_sync(~0u, d, m);
        if (!l) z.inter[off] = act(d, 16.f);
    }
    cooperative_groups::this_grid().sync();
    __shared__ float parts[6][10];
    int slot = t / 32, lane = t % 32;
    const uint8_t *a = p.data + p.stride * ids[slot];
#pragma unroll 1
    for (int k = 0; k < 6; k++) {
        int g = (k * 128 + blockIdx.x) * 32 + lane;
        uint4 b = read_weight<false>(reinterpret_cast<const uint4 *>(a + p.w2) + g);
        float sc = .5f * __uint_as_float(unsigned(a[p.s2 + g]) << 23);
        float d = block_dot<false>(b, slot * 32 + lane, z.inter, nullptr, nullptr, sc);
        for (int m = 16; m; m /= 2)
            d += __shfl_xor_sync(~0u, d, m);
        if (!lane) parts[k][slot] = __fmul_rn(d, wt[slot]);
    }
    __syncthreads();
    if (t < 6) {
        float d = 0;
        for (int j = 0; j < 10; j++)
            d += parts[t][j];
        y[t * 128 + blockIdx.x] = d;
    }
}
inline cudaError_t cooperative(const B *x, Pool p, const int *ids, const float *wt, Work z, float *y,
                               cudaStream_t s) {
    void *args[] = {&x, &p, &ids, &wt, &z, &y};
    return cudaLaunchCooperativeKernel((const void *)persistent, 128, 320, args, 0, s);
}
// Keep each weight fragment live while walking the active slots serially.
// The 8-lane W2 version pairs blocks (0,16) and (8,24) before adding.
template <bool Down, bool Q, int Lanes, int T>
static __global__ void compact(const B *x, Pool pool, const int *ids, const float *wt, Work z, float clamp) {
    constexpr int G = Down ? 32 : 24, C = G / Lanes;
    static_assert(G % Lanes == 0 && (Down || Lanes == 8));
    int l = threadIdx.x % Lanes, row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    int job = blockIdx.y;
    const Tile &tile = z.tiles[job];
    int n = T == 1 ? 1 : tile.n;
    if (!n) return;
    int expert = T == 1 ? ids[job] : tile.expert;
    const uint8_t *a = pool.data + expert * pool.stride;
    uint4 b[C];
    float sc[C];
#pragma unroll
    for (int i = 0; i < C; i++) {
        int g = row * G + i * Lanes + l;
        b[i] = reinterpret_cast<const uint4 *>(a + (Down ? pool.w2 : 0))[g];
        sc[i] = .5f * __uint_as_float(unsigned(a[(Down ? pool.s2 : pool.s1) + g]) << 23);
    }
#pragma unroll 1
    for (int j = 0; j < n; j++) {
        int slot = T == 1 ? job : tile.slot[j];
        int at = (Down ? slot : slot / 10) * G + l + (Q && Down ? T * 24 : 0);
        float s[2] = {};
#pragma unroll
        for (int i = 0; i < C; i++) {
            s[C == 4 ? i % 2 : 0] += block_dot<Q, Down>(b[i], at + i * Lanes, x, z.q, z.scales, sc[i]);
        }
        float v = C == 4 ? s[0] + s[1] : s[0];
        for (int h = Lanes / 2; h; h /= 2)
            v += __shfl_xor_sync(~0u, v, h);
        if (!l) {
            if (Down)
                z.partial[slot * 768 + row] = v * wt[slot];
            else
                z.inter[slot * 1024 + row] = act(v, clamp);
        }
    }
}
template <int T, bool Q, int Down, int Threads = 128>
inline void small_decode(const B *x, Pool pool, const int *ids, const float *wt, Work z, float *y, cudaStream_t stream,
                  float clamp = 16.f) {
    if (T > 1) nc_mxfp4_coalesce_v4<<<1, 64, 0, stream>>>(ids, z.tiles, 10 * T);
    if (Q) quant<<<T * 6, 128, 0, stream>>>(x, z.q, z.scales, T * 24);
    compact<false, Q, 8, T><<<dim3(1024 * 8 / Threads, T * 10), Threads, 0, stream>>>(x, pool, ids, wt, z, clamp);
    if (Q) quant<<<T * 80, 128, 0, stream>>>(z.inter, z.q + T * 24, z.scales + T * 24, T * 320);
    compact<true, Q, Down, T>
        <<<dim3(768 * Down / Threads, T * 10), Threads, 0, stream>>>(z.inter, pool, ids, wt, z, clamp);
    reduce<<<dim3(6, T), 128, 0, stream>>>(z.partial, y);
}
} // namespace strata::nemochonk::sm86::decode

using namespace strata::nemochonk::sm86;
__global__ void pool_init(uint8_t *data, int stride) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= stride / 4) return;
    unsigned a = hash32(i + blockIdx.y * stride);
    if (i * 4 % (stride / 2) >= 768 * 512) a = 0x76767676 + (a & 0x03030303);
    reinterpret_cast<unsigned *>(data + blockIdx.y * stride)[i] = a;
}
// An optimistic bandwidth control. One 128-bit read per lane, one
// checksum per warp. The contiguous payload has the same byte count.
__global__ void read_control(const uint4 *src, unsigned *sink) {
    int t = (blockIdx.x * blockDim.x + threadIdx.x);
    uint4 a = src[t];
    unsigned v = (a.x ^ a.y) ^ (a.z ^ a.w);
    for (int r = 16; r; r /= 2)
        v ^= __shfl_xor_sync(~0u, v, r);
    if (!(t % 32)) sink[t / 32] = v;
}
template <class F> float median(F launch) {
    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));
    cudaGraph_t g;
    cudaGraphExec_t e;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 12; i++)
        launch(s);
    CHECK(cudaStreamEndCapture(s, &g));
    CHECK(cudaGraphInstantiate(&e, g, 0));
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    CHECK(cudaGraphLaunch(e, s));
    float times[7];
    for (auto &us : times) {
        CHECK(cudaEventRecord(a, s));
        CHECK(cudaGraphLaunch(e, s));
        CHECK(cudaEventRecord(b, s));
        CHECK(cudaEventSynchronize(b));
        CHECK(cudaEventElapsedTime(&us, a, b));
        us *= 1000.f / 12;
    }
    CHECK(cudaGraphExecDestroy(e));
    CHECK(cudaGraphDestroy(g));
    CHECK(cudaStreamDestroy(s));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    std::sort(times, times + 7);
    return times[3];
}
template <int T> int test(int mode) {
    constexpr int L = 768, I = 1024, P = T * 10, N = T * L, K = I * L, stride = K + K / 16;
    Array<uint8_t> data(P * stride);
    mx::Pool pool{data, stride, K / 2, K / 2 + K / 32, K + K / 32};
    Array<int> ids(P), tok(P);
    Array<float> wt(P), partial(P * L), out(N), ref(N), qref(N);
    Array<B> x(N), mid(P * I), base(P * I), qmid(P * I);
    Array<mx::Tile> tiles(P);
    Array<mx::Q8> q((N + P * I) / 32);
    Array<float> sx(q.n);
    mx::Work z{tiles, mid, partial, q, sx};
    using Ptr = const uint8_t *;
    Array<Ptr> a(P), b(P), c(P), d(P);
    Ptr u[P], v[P], w[P], r[P];
    int id[P], t[P];
    float weights[P];
    for (int i = 0; i < P; i++) {
        t[i] = i / 10;
        id[i] = mode && i % 10 < 4 ? i % 10 : i;
        if (mode == 2) {
            // Mixed multiplicities 1..4 with different router positions per token.
            int k = (i % 10 + 7 * t[i]) % 10;
            id[i] = t[i] <= k % 4 ? k : 10 * t[i] + k;
        }
        weights[i] = .02f * (1 + i % 10);
        u[i] = data.p + stride * id[i];
        v[i] = u[i] + pool.s1;
        w[i] = u[i] + pool.w2;
        r[i] = u[i] + pool.s2;
    }
    int unique = 0;
    for (int i = 0; i < P; i++)
        if (std::find(id, id + i, id[i]) == id + i) ++unique;
    ids.put(id);
    tok.put(t);
    wt.put(weights);
    a.put(u);
    b.put(v);
    c.put(w);
    d.put(r);
    pool_init<<<dim3((stride + 1023) / 1024, P), 256>>>(data, stride);
    fill(x, 1.5, 3732091);
    auto stock = [&](cudaStream_t s) {
        nc_mxfp4_experts_gpu_batched(x, a, b, c, d, tok, wt, mid, out, P, L, I, 16, s, partial);
        mx::reduce<<<dim3(6, T), 128, 0, s>>>(partial, out);
    };
    stock(0);
    base.copy(mid);
    ref.copy(out);
    auto wave = [&](cudaStream_t s, bool q8) {
        nc_mxfp4_tc_sm86(x, pool, ids, wt, z, out, T, I, s, q8 ? mx::Path::Q8 : mx::Path::Fast);
    };
    wave(0, true);
    qref.copy(out);
    qmid.copy(mid);
    int bad = 0;
    auto trial = [&](const char *name, bool q8, auto launch) {
        CHECK(cudaMemset(mid, 0xff, P * I * 2));
        CHECK(cudaMemset(out, 0xff, N * 4));
        float us = median(launch);
        float em = diff(base.p, mid.p, P * I), ey = diff(ref.p, out.p, N), eq = q8 ? diff(qref.p, out.p, N) : ey,
              eqm = q8 ? diff(qmid.p, mid.p, P * I) : em;
        printf("%d %d %d %s %.4f %.3f %.3f %.9g %.9g %.9g %.9g\n", T, mode, q8, name, us,
               unique * stride / us / 1000., P * stride / us / 1000., em, ey, eqm, eq);
        fflush(stdout);
        bad |= (eq != 0 || eqm != 0);
    };
    trial("stock", false, stock);
    trial("wave3", false, [&](cudaStream_t s) { wave(s, false); });
    trial("wave3", true, [&](cudaStream_t s) { wave(s, true); });
#define TRY(Q, CS, U, D, F, BLOCK)                                                                               \
    trial(#CS "_" #U "_" #D "_" #F "_" #BLOCK, Q,                                                                \
          [&](cudaStream_t s) { decode::launch<T, Q, CS, U, D, F, BLOCK>(x, pool, ids, wt, z, out, s); })
    TRY(0, 0, 8, 32, 0, 128);
    TRY(0, 1, 8, 32, 0, 128);
    TRY(0, 0, 32, 32, 0, 128);
    TRY(0, 1, 32, 32, 0, 128);
    TRY(0, 0, 8, 16, 0, 128);
    TRY(0, 1, 8, 16, 0, 128);
    TRY(0, 0, 8, 32, 0, 64);
    TRY(0, 0, 8, 32, 0, 256);
    TRY(0, 0, 32, 32, 0, 64);
    TRY(1, 0, 8, 32, 0, 128);
    TRY(1, 1, 8, 32, 0, 128);
    TRY(1, 0, 32, 32, 0, 128);
    TRY(1, 0, 8, 16, 0, 128);
    if constexpr (T == 1) {
        int blocks, sm, coop;
        CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
        CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, 0));
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, decode::persistent, 320, 0));
        if (coop && blocks * sm >= 128)
            trial("coop", false,
                  [&](cudaStream_t s) { CHECK(decode::cooperative(x, pool, ids, wt, z, out, s)); });
        TRY(0, 0, 8, 32, 1, 128);
        TRY(0, 1, 8, 32, 1, 128);
        TRY(0, 0, 32, 32, 1, 128);
        TRY(0, 0, 8, 16, 1, 128);
        TRY(1, 0, 8, 32, 1, 128);
        TRY(1, 0, 8, 16, 1, 128);
        TRY(0, 1, 8, 16, 1, 128);
        TRY(0, 1, 8, 32, 1, 64);
        TRY(0, 1, 8, 32, 1, 256);
        TRY(0, 1, 8, 16, 0, 64);
        TRY(1, 1, 8, 16, 0, 128);
        TRY(1, 1, 8, 32, 1, 128);
    }
#undef TRY
#define SMALL(Q, D, BLOCK)                                                                                       \
    trial("compact_" #D "_" #BLOCK, Q,                                                                           \
          [&](cudaStream_t s) { decode::small_decode<T, Q, D, BLOCK>(x, pool, ids, wt, z, out, s); })
    SMALL(0, 32, 128);
    SMALL(0, 32, 64);
    SMALL(0, 32, 256);
    SMALL(0, 16, 128);
    SMALL(0, 8, 128);
    SMALL(1, 32, 128);
    SMALL(1, 16, 128);
    SMALL(1, 8, 128);
#undef SMALL
    if constexpr (T == 4) {
#define ALT(Q, D, F, LOCAL, SEP)                                                                                 \
    trial("alt_" #D "_" #F "_" #LOCAL "_" #SEP, Q, [&](cudaStream_t s) {                                         \
        decode::launch<T, Q, false, 8, D, F, 128, LOCAL, SEP>(x, pool, ids, wt, z, out, s);                      \
    })
        ALT(0, 32, 0, 1, 0);
        ALT(1, 32, 0, 1, 0);
        ALT(0, 16, 0, 1, 0);
        ALT(1, 16, 0, 1, 0);
        ALT(0, 32, 0, 0, 1);
        ALT(0, 32, 1, 0, 1);
        ALT(1, 32, 0, 0, 1);
        ALT(1, 32, 1, 0, 1);
#undef ALT
#define INLINE(Q, D, BLOCK)                                                                                      \
    trial("ballot_" #D "_" #BLOCK, Q, [&](cudaStream_t s) {                                                      \
        decode::launch<T, Q, true, 8, D, false, BLOCK, true>(x, pool, ids, wt, z, out, s);                       \
    })
        INLINE(0, 16, 64);
        INLINE(0, 16, 128);
        INLINE(0, 16, 256);
        INLINE(0, 32, 128);
        INLINE(1, 16, 64);
        INLINE(1, 16, 128);
        INLINE(1, 16, 256);
        INLINE(1, 32, 128);
#undef INLINE
#define ROUTE(D, R)                                                                                              \
    trial("route_" #D "_" #R, false, [&](cudaStream_t s) {                                                       \
        decode::launch<T, false, true, 8, D, false, 128, true, false, R>(x, pool, ids, wt, z, out, s);           \
    })
        ROUTE(16, 1);
        ROUTE(16, 2);
        ROUTE(16, 3);
        ROUTE(32, 1);
        ROUTE(32, 2);
        ROUTE(32, 3);
#undef ROUTE
    }
    for (bool q8 : {false, true})
        trial("dispatch", q8, [&](cudaStream_t s) {
            nc_mxfp4_decode_sm86(x, pool, ids, wt, z, out, T, I, s, q8 ? mx::Path::Q8 : mx::Path::Fast);
        });
    auto stage = [&](const char *name, auto f) { printf("part %d %d %s %.5f\n", T, mode, name, median(f)); };
    if (T == 4)
        stage("coalesce", [&](cudaStream_t s) { mx::nc_mxfp4_coalesce_v4<<<1, 64, 0, s>>>(ids, tiles, P); });
    enum : int { M = T == 1 ? 1 : 4 };
    static_assert(stride % 4096 == 0);
    Array<unsigned> checksums(unique * stride / 512);
    stage("read_control", [&](cudaStream_t s) {
        read_control<<<unique * stride / 4096, 256, 0, s>>>(reinterpret_cast<const uint4 *>(data.p), checksums);
    });
    stage("W1", [&](cudaStream_t s) {
        decode::op<false, false, false, 8, M><<<dim3(64, P), 128, 0, s>>>(x, pool, ids, wt, z, out, T, 16);
    });
    stage("W2", [&](cudaStream_t s) {
        decode::op<true, false, false, 32, M><<<dim3(192, P), 128, 0, s>>>(mid, pool, ids, wt, z, out, T, 16);
    });
    stage("reduce", [&](cudaStream_t s) { mx::reduce<<<dim3(6, T), 128, 0, s>>>(partial, out); });
    return bad;
}
template <class K> void occupancy(const char *name, K k, int threads) {
    cudaFuncAttributes a{};
    CHECK(cudaFuncGetAttributes(&a, k));
    int blocks;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, threads, 0));
    printf("occupancy %s %d %d %d\n", name, a.numRegs, threads, blocks);
}
int main() {
    occupancy("ballotW1", decode::op<false, false, false, 8, 4, false, true>, 128);
    occupancy("ballotW2", decode::op<true, false, false, 16, 4, false, true>, 128);
    occupancy("dispatchW1", decode::op<false, false, true, 8, 1>, 128);
    occupancy("dispatchW2", decode::op<true, false, true, 16, 1>, 128);
    occupancy("compactW1", decode::compact<false, false, 8, 4>, 128);
    occupancy("compactW2", decode::compact<true, false, 32, 4>, 128);
    occupancy("coop", decode::persistent, 320);
    occupancy("W1", decode::op<false, false, false, 8, 1>, 128);
    occupancy("W1_split", decode::op<false, false, false, 32, 1>, 128);
    occupancy("W2", decode::op<true, false, false, 32, 1>, 128);
    occupancy("W2_fused", decode::op<true, false, false, 32, 1, true>, 320);
    occupancy("W1_V4", decode::op<false, false, false, 8, 4>, 128);
    occupancy("W2_V4", decode::op<true, false, false, 32, 4>, 128);
    puts("T overlap q8 CS_W1lanes_W2lanes_fused_threads us uniqueGBs logicalGBs BFerr FPerr pathBF pathFP");
    int r = test<1>(0);
    r |= test<4>(0);
    r |= test<4>(1);
    r |= test<4>(2);
    return r;
}
