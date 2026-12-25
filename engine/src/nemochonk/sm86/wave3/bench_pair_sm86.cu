#include "common.cuh"
#include "../nc_mxfp4_tc_sm86.cuh"
#include "../nc_imma_prefill_sm86.cuh"
using namespace strata::nemochonk::sm86;
constexpr int J = 512, M = 40, I = 1024, L = 768, K = L * I, T = 2048, P = T * 10, stride = K + K / 16;
static_assert(J * M == P);
__global__ void init_pool(uint8_t *dst) {
    int e = blockIdx.y;
    for (int i = threadIdx.x + blockIdx.x * 256; i < stride / 4; i += gridDim.x * 256) {
        unsigned v = hash32(e * stride + i);
        if (i * 4 % (stride / 2) >= K / 2) v = 0x76767676 + (v & 0x03030303);
        reinterpret_cast<unsigned *>(dst + e * stride)[i] = v;
    }
}
__global__ void init_route(int *ids, float *wt) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < P) {
        ids[i] = i % J;
        wt[i] = .02f * (i % 10 + 1);
    }
}
__global__ void gather(const B *x, B *jobs) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= P * L) return;
    int job = i / (M * L), m = i / L % M;
    jobs[i] = x[((m * J + job) / 10) * L + i % L];
}
__global__ void activate(const float *w1, B *inter, B *slots) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= P * I) return;
    auto y = mx::act(w1[i], 16);
    inter[i] = y;
    if (slots) slots[(i / I % M * J + i / (M * I)) * I + i % I] = y;
}
__global__ void combine(const float *w2, const float *wt, float *y) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= T * L) return;
    float total = 0;
#pragma unroll
    for (int j = 0; j < 10; j++) {
        int slot = i / L * 10 + j;
        total += __fmul_rn(w2[(slot % J * M + slot / J) * L + i % L], wt[slot]);
    }
    y[i] = total;
}
int main() {
    Array<uint8_t> data(J * stride), ds1(J * K / 32), ds2(ds1.n);
    Array<unsigned> wp1(J * K / 8), wp2(wp1.n), q(P * I / 4);
    Array<B> x(T * L), jobs(P * L), inter(P * I), mid(P * I), ordered(P * I);
    Array<int> ids(P);
    Array<mx::Tile> tiles((P + 15) / 16 + 511);
    Array<mx::Q8> q3((T * L + P * I) / 32);
    Array<float> sx(P * I / 32), wt(P), partial(P * L), s3(q3.n), y(T * L), ref(T * L), intref(T * L), tmp(P * I);
    mx::Pool pool{data, stride, K / 2, K / 2 + K / 32, K + K / 32};
    mx::Work work{tiles, mid, partial, q3, s3};
    init_pool<<<dim3(128, J), 256>>>(data);
    init_route<<<P / 256, 256>>>(ids, wt);
    fill(x, 1.5, 3732091);
    for (int j = 0; j < J; j++) {
        auto p = data.p + j * stride;
        imma::pack<true>(p, p + pool.s1, wp1.p + j * K / 8, ds1.p + j * K / 32, L, I, 1, 0);
        imma::pack<true>(p + pool.w2, p + pool.s2, wp2.p + j * K / 8, ds2.p + j * K / 32, I, L, 1, 0);
    }
    auto old = [&](mx::Path path) { nc_mxfp4_tc_sm86(x, pool, ids, wt, work, y, T, I, 0, path); };
    auto pair = [&](B *slots) {
        gather<<<P * L / 256, 256>>>(x, jobs);
        imma::quant(jobs, q, sx, M, L, J, 0);
        imma::run<true>(q, sx, wp1, ds1, tmp.p, M, I, L, J, 0, 16);
        activate<<<P * I / 256, 256>>>(tmp, inter, slots);
        imma::quant(inter, q, sx, M, I, J, 0);
        imma::run<true>(q, sx, wp2, ds2, tmp.p, M, L, I, J, 0, 16);
        combine<<<T * L / 256, 256>>>(tmp, wt, y);
    };
    float bf = bench([&]() { old(mx::Path::Fast); }, 6);
    ref.copy(y);
    float qi = bench([&]() { old(mx::Path::Q8); }, 6);
    intref.copy(y);
    float us = bench([&]() { pair(nullptr); }, 6);
    pair(ordered);
    float eb = diff(ordered.p, mid.p, P * I), ef = diff(y.p, intref.p, T * L), err = diff(y.p, ref.p, T * L);
    printf("T H jobs cnt wave3_BF_us wave3_Q8_us kit_us wave3_TF kit_TOPs vs_BF_FPerr vs_Q8_BFerr vs_Q8_FPerr\n");
    printf("%d %d %d %d %.4f %.4f %.4f %.4f %.4f %.9g %.9g %.9g\n", T, I, J, M, bf, qi, us, 4. * P * K / bf / 1e6,
           4. * P * K / us / 1e6, err, eb, ef);
    return !std::isfinite(err) || eb != 0 || ef != 0;
}
