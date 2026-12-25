#include "common.cuh"
#include "../nc_butterfly_sm86.cuh"
using namespace strata::nemochonk::sm86;
using namespace strata::nemochonk::sm86::butterfly;
// Explicitly instantiate all P2P launches, never execute in this test.
void compile_only(Exchange<float> f, Exchange<B> b) {
    nc_butterfly_wide_sm86<float, false>(f, 0);
    nc_butterfly_wide_sm86<float, true>(f, 0);
    nc_butterfly_wide_sm86<B, false>(b, 0);
    nc_butterfly_wide_sm86<B, true>(b, 0);
}
template <class W, bool Left>
__global__ void simulate(const float *values, int T, int D, int rank, W *first, W *second, B *expected,
                         float *latent) {
    int L = T * D, i = threadIdx.x + blockIdx.x * 256;
    if (i >= L) return;
    W x[4];
    for (int h = 0; h < 4; h++)
        x[h] = W(values[h * L + i]);
    first[i] = x[rank ^ 1];
    int peer = (rank ^ 2) & 2;
    float total;
    if constexpr (Left) {
        second[i] = x[peer];
        second[i + L] = x[peer + 1];
        total = ((float(x[0]) + float(x[1])) + float(x[2])) + float(x[3]);
    } else {
        W a = W(float(x[0]) + float(x[1])), b = W(float(x[2]) + float(x[3]));
        second[i] = peer ? b : a;
        total = float(a) + float(b);
    }
    int t = i / D, d = i % D;
    if (d < 3072)
        expected[t * 3072 + d] = B(total);
    else
        latent[t * 768 + d - 3072] = total;
}
template <class W, bool Left> __global__ void local(Exchange<W> e, W *first, W *second) {
    __shared__ Scratch sm;
    finish<W, Left>(e, first, second, sm);
}
template <class W, bool Left> int test() {
    int H = 3072, maxL = 4 * 3840, fail = 0;
    Array<float> values(4 * maxL), ref(12 * H), streams(12 * H), init(12 * H), logits(12), lat(4 * 768),
        expected(4 * 768);
    Array<W> a(maxL), b(2 * maxL);
    Array<B> update(4 * H), extra(4 * H), w(2 * H), y(8 * H), r(8 * H);
    fill(values, 3, 317);
    fill(init, 2.5, 300000);
    fill(logits, 4, 1513);
    fill(extra, .725, 12712);
    fill(w, .75, 241882, 1);
    float worst[4] = {};
    for (int T : {1, 4})
        for (int D : {3072, 3840})
            for (int rank = 0; rank < 4; rank++)
                for (int flags = 0; flags < 4; flags++) {
                    int L = T * D;
                    simulate<W, Left><<<(L + 255) / 256, 256>>>(values, T, D, rank, a, b, update, expected);
                    streams.copy(init);
                    ref.copy(init);
                    Exchange<W> e{};
                    e.x = values.p + rank * L;
                    e.T = T;
                    e.D = D;
                    e.rank = rank;
                    e.sum = lat;
                    const B *ex = (flags & 1) ? extra.p : nullptr;
                    bool two = flags & 2;
                    e.w = {streams,
                           ex,
                           logits,
                           logits.p + 3,
                           .119f,
                           {logits.p + 6, w, y, 1e-5f},
                           {two ? logits.p + 9 : nullptr, w.p + H, y.p + T * H, 1e-6f}};
                    local<W, Left><<<1, 256>>>(e, a, b);
                    nc_wide_write(ref, update, ex, logits, logits.p + 3, .119f, T, H, 3, 0);
                    nc_wide_read_rmsnorm(ref, logits.p + 6, w, r, T, H, 3, 1e-5f, 0);
                    if (two) nc_wide_read_rmsnorm(ref, logits.p + 9, w.p + H, r.p + T * H, T, H, 3, 1e-6f, 0);
                    float err[] = {diff(ref.p, streams.p, T * H * 3), diff(y.p, r.p, T * H),
                                   two ? diff(y.p + T * H, r.p + T * H, T * H) : 0,
                                   D == 3840 ? diff(expected.p, lat.p, 768 * T) : 0};
                    for (int j = 0; j < 4; j++) {
                        worst[j] = std::max(worst[j], err[j]);
                        fail |= err[j] != 0;
                    }
                }
    printf("%zu %d 64 %.9g %.9g %.9g %.9g\n", sizeof(W), Left, worst[0], worst[1], worst[2], worst[3]);
    return fail;
}
int main() {
    puts("wire_bytes left cases state main shortcut latent");
    return test<float, false>() | test<float, true>() | test<B, false>() | test<B, true>();
}
