#include "common.cuh"
#include "../nc_imma_prefill_sm86.cuh"
using namespace strata::nemochonk::sm86;
using namespace strata::nemochonk::sm86::imma;
template <bool MX> __device__ int code(const U *w, int i) {
    if constexpr (!MX) return reinterpret_cast<const signed char *>(w)[i];
    unsigned n = w[i / 8] >> ((i % 8) * 4);
    int a = (0xc8643210u >> (4 * (n & 7))) & 15;
    return n & 8 ? -a : a;
}
template <bool MX> __global__ void init(U *w, Scale<MX> *d, int n, bool exact) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n / (MX ? 8 : 4)) {
        unsigned a = hash32(i + 9999);
        if (!MX) {
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (((a >> (8 * j)) & 255) == 128) a ^= 1u << (8 * j);
        }
        w[i] = a;
    }
    if (i < n / 32) {
        if constexpr (MX)
            d[i] = 118 + (hash32(i) & 3);
        else
            d[i] = __float2half(exact ? 1.f / 4096 : (1 + float(hash32(i) % 151) / 100) / 8192);
    }
}
template <bool MX> __global__ void expand(const U *w, const Scale<MX> *d, B *out, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = B(code<MX>(w, i) * ws<MX>(d[i / 32]));
}
// Independent integer dots using original weight layout, all rows, 8 columns per job.
template <bool MX>
__global__ void oracle(const U *w, const Scale<MX> *d, const U *x, const float *sx, const float *out, int M,
                       int N, int K, unsigned *bad) {
    int b = blockIdx.y, m = blockIdx.x * 16 + threadIdx.x / 8,
        col = threadIdx.x % 8 * (N / 8) + blockIdx.x % (N / 8);
    if (m >= M) return;
    float sum = 0;
    for (int g = 0; g < K / 32; g++) {
        int off = (b * N + col) * (K / 32) + g, ix = (b * (K / 32) + g) * M + m;
        int v = 0;
        for (int i = 0; i < 32; i++)
            v += code<MX>(w, off * 32 + i) * reinterpret_cast<const signed char *>(x)[ix * 32 + i];
        sum = fmaf(v, sx[ix] * ws<MX>(d[off]), sum);
    }
    if (sum != out[(b * M + m) * N + col]) atomicAdd(bad, 1);
}
template <bool MX> int trial(cublasHandle_t h, int K, int N, int M, int J, bool exact = false) {
    int nw = J * N * K, nx = J * M * K, ny = J * M * N;
    Array<U> w(nw / (MX ? 8 : 4)), wp(w.n), q(nx / 4), bad(1);
    Array<Scale<MX>> d(nw / 32), dp(d.n);
    Array<B> x(nx), e(nw), y(ny), yb(ny);
    Array<float> sx(nx / 32), f(ny), ref(ny);
    fill(x, 1.5, 761234);
    init<MX><<<(w.n + 255) / 256, 256>>>(w, d, nw, exact);
    pack<MX>(w, d, wp, dp, K, N, J, 0);
    if (MX) expand<MX><<<(nw + 255) / 256, 256>>>(w, d, e, nw);
    NcLinearWeight W{};
    W.N = N;
    W.K = K;
    W.q8 = reinterpret_cast<int8_t *>(w.p);
    W.scale = reinterpret_cast<__half *>(d.p);
    auto blas = [&](void *dst, cudaDataType_t type) {
        float one = 1, zero = 0;
        if (cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, e.p, CUDA_R_16BF, K, N * K,
                                       x.p, CUDA_R_16BF, K, M * K, &zero, dst, type, N, M * N, J,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP))
            exit(2);
    };
    auto stock = [&]() {
        if (MX)
            blas(yb.p, CUDA_R_16BF);
        else
            nc_linear(h, x, W, yb, M, e, 0);
    };
    auto act = [&]() { quant(x, q, sx, M, K, J, 0); };
    int it = M >= 2048 ? 4 : M >= 512 ? 8 : 24;
    float base = bench(stock, it);
    if (MX)
        blas(ref.p, CUDA_R_32F);
    else
        nc_linear_f32(h, x, W, ref, M, e, 0);
    float tq = bench(act, it);
    int fail = 0;
    for (int tile : {16, 32}) {
        auto raw = [&]() { run<MX>(q, sx, wp, dp, y.p, M, N, K, J, 0, tile); };
        float tr = bench(raw, it), full = bench(
                                       [&]() {
                                           act();
                                           raw();
                                       },
                                       it);
        run<MX>(q, sx, wp, dp, f.p, M, N, K, J, 0, tile);
        CHECK(cudaMemset(bad, 0, 4));
        oracle<MX><<<dim3((M + 15) / 16, J), 128>>>(w, d, q, sx, f, M, N, K, bad);
        unsigned err;
        CHECK(cudaMemcpy(&err, bad.p, 4, cudaMemcpyDeviceToHost));
        float bf = diff(y.p, yb.p, ny), fp = diff(f.p, ref.p, ny);
        printf("%d %d %d %d %d %d %d %.4f %.4f %.4f %.4f %.4f %.4f %.9g %.9g %u\n", int(MX), K, N, J, M, tile,
               exact, base, tq, tr, full, 2. * J * K * N * M / tr / 1e6, 2. * J * K * N * M / full / 1e6, bf, fp,
               err);
        fail |= err || !std::isfinite(bf + fp);
        fflush(stdout);
    }
    return fail;
}
int main() {
    cublasHandle_t h;
    if (cublasCreate(&h)) return 2;
    puts("MX K N jobs M tile power2 base_us quant_us raw_us full_us raw_TOPs full_TOPs BFerr FPerr "
         "integer_mismatch");
    int rc = 0;
    for (int m : {8, 32, 40, 64}) {
        rc |= trial<true>(h, 768, 1024, m, 32);
        rc |= trial<true>(h, 1024, 768, m, 32);
    }
    for (int n : {3072, 12288, 18432})
        for (int m : {64, 512, 2048})
            rc |= trial<false>(h, 3072, n, m, 1);
    rc |= trial<false>(h, 3072, 3072, 64, 1, true);
    cublasDestroy(h);
    return rc;
}
