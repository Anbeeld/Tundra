#include <cstring>
#include "common.cuh"
#include "../nc_mqa_fast_sm86.cuh"
using namespace strata::nemochonk::sm86;
using F = __nv_fp8_e4m3;
__global__ void pack(B *x, F *y, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = F(x[i]);
}
__global__ void reference(const float *a, const float2 *ml, float *o, int S) {
    int h = blockIdx.x, d = threadIdx.x;
    float m = -FLT_MAX, s = 0, x = 0;
    for (int j = 0; j < S; j++)
        m = fmaxf(m, ml[h * S + j].x);
    for (int j = 0; j < S; j++) {
        float2 st = ml[h * S + j];
        float p = expf(st.x - m);
        s = fmaf(st.y, p, s);
        x = fmaf(a[(h * S + j) * 256 + d], p, x);
    }
    o[h * 256 + d] = s ? x / s : 0;
}
__global__ void indices(int *idx, int top, int pos) {
    int t = blockIdx.x, n = pos + t + 1;
    for (int j = threadIdx.x; j < top; j += 256)
        idx[t * top + j] =
            j < min(n, top) ? (n < top ? n - 1 - j : (int)((long long)(j * 1031 % top) * n / top)) : -1;
}
static int single(int argc, char **argv) {
    if (!(argc >= 5)) { fprintf(stderr, "usage: %s tokens [heads length sparse]\n", argv[0]); return 2; }
    int T = atoi(argv[1]), H = atoi(argv[2]), L = atoi(argv[3]), sp = atoi(argv[4]);
    int pos = L < T ? L - 1 : L - T, top = 2048, N = T * H * 256, M = (pos + T) * 256;
    Array<B> q(N), k(M), v(M), out(N), ref(N);
    Array<int> ix(T * top), live(1);
    Array<float> a(N * (T <= 16 ? 32 : 1)), ml(a.n / 128), r(N), f(N);
    Array<F> k8(M), v8(M);
    fill(q, 1.5, 20971521);
    fill(k, 1.5, 87623521);
    fill(v, 1.5, 38624839);
    pack<<<M / 256, 256>>>(k, k8, M);
    pack<<<M / 256, 256>>>(v, v8, M);
    live.put(&pos);
    indices<<<T, 256>>>(ix, top, pos);
    int *idx = sp ? ix.p : nullptr;
    int S = T <= 4 && (sp || L >= 128) ? 8 : T <= 16 && (sp || L >= 512) ? 4 : 1;
    auto orig = [&]() { nc_mqa_attention(q, k, v, idx, top, ref, a, ml, pos, T, H, 256, 0, live); };
    int it = T <= 4 ? 30 : T * H >= 8192 ? 1 : 2;
    float base = bench(orig, it, T <= 4 ? 3 : 0);
    reference<<<T * H, 256>>>(a, reinterpret_cast<float2 *>(ml.p), r, S);
    printf("T H L sparse splits wide fp8 stock_us new_us BFerr FPerr\n");
    int fails = 0;
    auto test = [&](auto K, auto V, int splits, bool wide, bool fp8) {
        auto run = [&](cudaStream_t s) {
            nc_mqa_fast_sm86(q, K, V, idx, top, out, a, ml, T > 4 ? pos : 0, T, H, 256, s, live, splits, f, wide);
        };
        float us = bench([&]() { run(0); }, T <= 4 ? 60 : 3);
        if (T <= 4) replay(run);
        float eb = diff(ref.p, out.p, N), ef = diff(r.p, f.p, N);
        printf("%d %d %d %d %d %d %d %.4f %.4f %.9g %.9g\n", T, H, L, sp, splits, wide, fp8, base, us, eb, ef);
        if (!fp8 && (!(eb < .002f) || !(ef < 1e-4f))) fails++;
    };
    if (T <= 4) {
        for (int s : {4, 8, 16, 32})
            test(k.p, v.p, s, false, false);
        if (H == 16 || (!sp && T == 4)) test(k.p, v.p, 32, true, false);
        test(k8.p, v8.p, 32, false, true);
    } else
        test(k.p, v.p, 1, false, false);
    return fails ? 1 : 0;
}
// One invocation can cover one T across both TP widths without a context restart.
static int matrix(int argc, char **argv) {
    if (argc != 2) return single(argc, argv);
    int rc = 0, T = atoi(argv[1]);
    for (int h : {4, 16})
        for (int len : {128, 512, 2048, 8192})
            for (int sparse : {0, 1}) {
                if ((T == 2 || T == 3 || T == 64) && len != 2048) continue;
                char a[16], b[16], c[16];
                sprintf(a, "%d", h);
                sprintf(b, "%d", len);
                sprintf(c, "%d", sparse);
                char *args[] = {argv[0], argv[1], a, b, c};
                rc |= single(5, args);
                fflush(stdout);
            }
    return rc;
}
int main(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[1], "--batch")) return matrix(argc, argv);
    int result = 0;
    for (int j = 2; j < argc; j++) {
        char *args[] = {argv[0], argv[j]};
        int rc = matrix(2, args);
        printf("exit %s %d\n", argv[j], rc);
        fflush(stdout);
        result |= rc;
    }
    return result;
}
