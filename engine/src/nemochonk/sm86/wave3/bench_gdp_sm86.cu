#include "common.cuh"
#include "../nc_gdp_wy_sm86.cuh"
using namespace strata::nemochonk::sm86;
struct Fixture {
    int T, C;
    Array<B> x, w, init, st, hist, out, ref, rs, rh;
    Fixture(int T, int C, int seed)
        : T(T), C(C), x((T + 1) * C), w(C * 4), init(C * 3), st(C * 3), hist(T <= 4 ? T * C * 3 : 0),
          out((T + 1) * C), ref(out.n), rs(st.n), rh(hist.n) {
        fill(x, 1, seed);
        fill(w, .9, seed + 4194304);
        fill(init, .7, seed + 6999999);
    }
    void reset() {
        st.copy(init);
        rs.copy(init);
    }
    gdp::Conv args(bool cont = false) {
        int i = cont ? T * C : 0;
        return {x.p + i, out.p + i, st, w, cont ? nullptr : hist.p};
    }
    void stock(bool cont = false) {
        int i = cont ? T * C : 0;
        nc_gdp_conv1d_silu(x.p + i, ref.p + i, rs, w, cont ? 1 : T, C, 0, cont ? nullptr : rh.p);
    }
    float err() {
        float e = std::max(diff(out.p, ref.p, C * T), diff(st.p, rs.p, C * 3));
        if (hist.n) e = std::max(e, diff(hist.p, rh.p, hist.n));
        return e;
    }
};
int main(int argc, char **argv) {
    if (!(argc >= 3)) { fprintf(stderr, "usage: %s tokens heads\n", argv[0]); return 2; }
    int T = atoi(argv[1]), H = atoi(argv[2]), N = (T + 1) * H, S = H * 8192;
    cublasHandle_t h;
    if (cublasCreate(&h) || cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH)) return 2;
    Fixture q(T, H * 128, 700000), k(T, H * 384, 55555000), v(T, H * 192, 102399999);
    Array<B> d(N), beta(N * 3), gate(N * 64), weight(H * 64), o(N * 64), r(N * 64), y(N * 64), ry(N * 64);
    Array<float> A(H), bias(H), s(S), rs(S), init(S), hist(T <= 4 ? S * T : 0), rh(hist.n);
    Array<gdp::Block> work((T + 31) / 32 * H);
    fill(d, 2, 334425);
    fill(beta, 2, 123810);
    fill(gate, 2, 2458911);
    fill(weight, .3, 55507, 1);
    fill(A, .5, 7478, -1);
    fill(bias, 1, 18455, -2);
    fill(init, .2, 17851);
    gdp::Args a{q.out, k.out, v.out, d, beta, A, bias, s, o, T, H, -.25f, hist, gate, weight, y, 1e-5f};
    auto stock = [&](bool next = false) {
        int u = next ? T * H : 0, n = next ? 1 : T;
        q.stock(next);
        k.stock(next);
        v.stock(next);
        nc_gdp_recurrence(q.ref.p + u * 128, k.ref.p + u * 384, v.ref.p + u * 192, d.p + u, beta.p + 3 * u, A,
                          bias, rs, r.p + 64 * u, n, H, 128, 64, 3, a.floor, 0, next ? nullptr : rh.p);
        nc_gdp_o_norm_gated(r.p + 64 * u, gate.p + 64 * u, weight, ry.p + 64 * u, n, H, 64, a.eps, 0);
    };
    auto call = [&](int mode, cudaStream_t stream = 0) {
        nc_gdp_conv_sm86(q.args(), k.args(), v.args(), T, H, stream);
        if (mode == 2) {
            auto b = a;
            b.hist = nullptr;
            if (auto rc = nc_gdp_wy_sm86(b, work, h, stream)) {
                fprintf(stderr, "cublas %d\n", int(rc));
                exit(2);
            }
        } else
            nc_gdp_decode_sm86(a, stream, mode);
    };
    auto reset = [&]() {
        s.copy(init);
        rs.copy(init);
        q.reset();
        k.reset();
        v.reset();
    };
    int it = T <= 4 ? 40 : T <= 64 ? 6 : 2;
    reset();
    float base = bench([&]() { stock(); }, it);
    int fails = 0;
    printf("T H mode stock_us fast_us conv raw state hist norm next_raw next_S\n");
    for (int mode = 0; mode < 3; mode++) {
        if (T > 4 && mode == 1) continue;
        reset();
        float us = bench([&]() { call(mode); }, it);
        reset();
        stock();
        if (mode == 2)
            call(mode);
        else
            replay([&](cudaStream_t stream) { call(mode, stream); });
        float ec = std::max({q.err(), k.err(), v.err()}), es = diff(s.p, rs.p, S),
              eo = diff(o.p, r.p, 64 * H * T), ey = diff(y.p, ry.p, 64 * H * T);
        float eh = hist.n && mode != 2 ? diff(hist.p, rh.p, hist.n) : 0;
        stock(true);
        nc_gdp_conv_sm86(q.args(true), k.args(true), v.args(true), 1, H, 0);
        int u = T * H;
        gdp::Args b{q.out.p + 128 * u,
                    k.out.p + 384 * u,
                    v.out.p + 192 * u,
                    d.p + u,
                    beta.p + 3 * u,
                    A,
                    bias,
                    s,
                    o.p + 64 * u,
                    1,
                    H,
                    a.floor,
                    nullptr,
                    gate.p + 64 * u,
                    weight,
                    y.p + 64 * u,
                    a.eps};
        nc_gdp_decode_sm86(b, 0, false);
        float e1 = diff(o.p + 64 * u, r.p + 64 * u, 64 * H), e2 = diff(s.p, rs.p, S);
        printf("%d %d %d %.4f %.4f %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", T, H, mode, base, us, ec, eo, es, eh,
               ey, e1, e2);
        if (!(std::max({ec, eo, es, eh, e1, e2}) < .001) || !std::isfinite(ey)) fails++;
    }
    cublasDestroy(h);
    return !!fails;
}
