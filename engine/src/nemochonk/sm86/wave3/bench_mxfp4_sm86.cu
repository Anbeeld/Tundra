#include <cstring>
#include "common.cuh"
#include "../nc_mxfp4_tc_sm86.cuh"
#include <random>
using namespace strata::nemochonk::sm86;
using Byte = const uint8_t *;
__global__ void initpool(uint8_t *pool, int stride, int K) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= stride / 4) return;
    unsigned a = hash32(i + blockIdx.y * stride);
    int j = i * 4 % (K / 2 + K / 32);
    if (j >= K / 2) a = 0x76767676 + (a & 0x03030303);
    reinterpret_cast<unsigned *>(pool + blockIdx.y * stride)[i] = a;
}
__global__ void ordered(const float *x, float *y, const int *rev, int T) {
    int d = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
    float a = 0;
    for (int i = 0; i < 10; i++)
        a += x[rev[t * 10 + i] * 768 + d];
    y[t * 768 + d] = a;
}
__global__ void rearrange(B *x, B *y, int *rev, int I) {
    int i = blockIdx.x;
    for (int d = threadIdx.x; d < I; d += 256)
        y[i * I + d] = x[rev[i] * I + d];
}
static int single(int argc, char **argv) {
    if (!(argc == 4)) { fprintf(stderr, "usage: %s tokens [width skew]\n", argv[0]); return 2; }
    int T = atoi(argv[1]), I = atoi(argv[2]), mode = atoi(argv[3]), L = 768, K = L * I, N = T * 10,
        E = T <= 4 ? N : 512;
    size_t stride = K + K / 16;
    Array<uint8_t> data(stride * E);
    mx::Pool pool{data, stride, size_t(K / 2), size_t(K / 2 + K / 32), size_t(K + K / 32)};
    std::mt19937 gen(761);
    std::vector<double> zipf(E);
    for (int j = 0; j < E; j++)
        zipf[j] = 1. / (1 + j);
    std::discrete_distribution<int> skew(zipf.begin(), zipf.end());
    std::vector<int> ids(N), token(N), rev(N);
    std::vector<float> wt(N), groupwt(N);
    std::vector<Byte> w1(N), s1(N), w2(N), s2(N);
    std::vector<std::vector<int>> routes(E);
    for (int i = 0; i < N; i++) {
        int e = i;
        if (T <= 4) {
            if (mode) e = i % 10 < 4 ? i % 10 : 4 + (i / 10) * 6 + i % 10 - 4;
        } else {
            do {
                e = mode ? skew(gen) : gen() % E;
            } while (std::find(ids.begin() + i / 10 * 10, ids.begin() + i, e) != ids.begin() + i);
        }
        ids[i] = e;
        routes[e].push_back(i);
        token[i] = i / 10;
        wt[i] = .02f * (i % 10 + 1);
        rev[i] = i;
        w1[i] = data.p + stride * e;
        s1[i] = w1[i] + pool.s1;
        w2[i] = w1[i] + pool.w2;
        s2[i] = w1[i] + pool.s2;
    }
    std::vector<GpuExpertGroup> groups;
    int num = 0, unique = 0, tiles = 0;
    for (auto &row : routes) {
        unique += !row.empty();
        tiles += (row.size() + 15) / 16;
        if (T <= 4) continue;
        for (int j = 0; j < int(row.size()); j += 8) {
            int i = row[j], n = std::min(8, int(row.size()) - j);
            groups.push_back({w1[i], s1[i], w2[i], s2[i], num, n});
            for (int k = 0; k < n; k++) {
                int u = row[j + k];
                rev[u] = num;
                token[num] = u / 10;
                groupwt[num++] = wt[u];
            }
        }
    }
    Array<int> id(N), tok(N), back(N);
    Array<float> weight(N), gw(N);
    Array<Byte> a(N), b(N), c(N), d(N);
    Array<GpuExpertGroup> gg(groups.size());
    id.put(ids.data());
    tok.put(token.data());
    back.put(rev.data());
    weight.put(wt.data());
    if (T <= 4) {
        a.put(w1.data());
        b.put(s1.data());
        c.put(w2.data());
        d.put(s2.data());
    } else {
        gg.put(groups.data());
        gw.put(groupwt.data());
    }
    Array<B> x(T * L), inter(N * I), ri(N * I), sorted(N * I);
    Array<float> ref(T * L), out(T * L), again(T * L), rp(N * L), part(N * L);
    Array<mx::Tile> tile(T <= 4 ? N : (N + 15) / 16 + 511);
    Array<mx::Q8> q((T * L + N * I) / 32);
    Array<float> scale(q.n);
    mx::Work work{tile, inter, part, q, scale};
    initpool<<<dim3((stride + 1023) / 1024, E), 256>>>(data, stride, K);
    fill(x, 1.5, 3732091);
    auto stock = [&]() {
        if (T <= 4)
            nc_mxfp4_experts_gpu_batched(x, a, b, c, d, tok, weight, ri, ref, N, L, I, 16, 0, rp);
        else
            nc_mxfp4_experts_gpu_grouped(x, gg, gg.n, tok, gw, ri, ref, L, I, 16, 0, rp);
        ordered<<<dim3(6, T), 128>>>(rp, ref, back, T);
    };
    int it = T <= 4 ? 40 : 2;
    float base = bench(stock, it, 1);
    rearrange<<<N, 256>>>(ri, sorted, back, I);
    int fails = 0;
    printf("T I mode path unique tiles stock_us new_us BFerr FPerr repeat GBs TFs\n");
    for (int quant = 0; quant <= (T > 4 ? 2 : 1); quant++) {
        auto run = [&](cudaStream_t s) {
            nc_mxfp4_tc_sm86(x, pool, id, weight, work, out, T, I, s, mx::Path(quant));
        };
        float us = bench([&]() { run(0); }, it, 2);
        again.copy(out);
        replay(run);
        float eb = diff(inter.p, sorted.p, N * I), ef = diff(out.p, ref.p, T * L),
              rep = diff(out.p, again.p, T * L);
        printf("%d %d %d %d %d %d %.4f %.4f %.9g %.9g %.9g %.3f %.4f\n", T, I, mode, quant, unique, tiles, base,
               us, eb, ef, rep, tiles * stride / us / 1000., 4. * K * N / us / 1e6);
        if (rep != 0 || !std::isfinite(eb + ef) ||
            ((quant != 1) && (T <= 4 || quant == 2 ? (eb != 0 || ef != 0) : ef >= .002)))
            fails++;
    }
    return !!fails;
}
static int matrix(int argc, char **argv) {
    if (argc != 2) return single(argc, argv);
    int rc = 0, T = atoi(argv[1]);
    for (int width : {1024, 4096})
        for (int skew : {0, 1}) {
            if (T == 1 && skew) continue;
            char a[16], b[16];
            sprintf(a, "%d", width);
            sprintf(b, "%d", skew);
            char *args[] = {argv[0], argv[1], a, b};
            rc |= single(4, args);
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
