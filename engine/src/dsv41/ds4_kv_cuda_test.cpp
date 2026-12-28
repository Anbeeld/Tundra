// SPDX-License-Identifier: MIT
// Exercise the production kernels without a model pack.
#include "ds4_kv_ops.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace strata::ds4;
namespace {
void cuda_check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(rc));
        std::abort();
    }
}
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::abort(); }
}
template<typename T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) {
        cuda_check(cudaMallocManaged(&p, n * sizeof(T)));
        std::fill_n(p, n, T{});
    }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void exceptional(int fmt) {
    constexpr int d = 512;
    Buffer<float> x(d);
    Buffer<uint16_t> view(d);
    Buffer<uint8_t> bits(cache::kv_row_bytes(fmt, d));
    x.p[0] = std::numeric_limits<float>::quiet_NaN();
    x.p[32] = std::numeric_limits<float>::infinity();
    x.p[64] = -std::numeric_limits<float>::infinity();
    x.p[96] = std::numeric_limits<float>::max();
    x.p[128] = -std::numeric_limits<float>::max();
    for (int j : {1, 33, 65}) x.p[j] = 2.f;
    Finish f;
    f.quant = fmt;
    f.pdst = bits.p;
    f.pdst_stride = cache::kv_row_bytes(fmt, d);
    f.dst = view.p;
    f.dst_stride = d;
    cache::finish(x.p, 1, d, d, f, nullptr);
    cuda_check(cudaDeviceSynchronize());
    for (int i = 0; i < d; ++i) check(std::isfinite(cache::kv_scale_value(view.p[i])), "nonfinite output");
    for (int i : {0, 32, 64})
        check(view.p[i] == 0 && std::fabs(cache::kv_scale_value(view.p[i + 1]) - 2.f) < .02f, "isolated NaN/Inf");
    check(cache::kv_scale_value(view.p[96]) > 0 && cache::kv_scale_value(view.p[128]) < 0, "extreme finite sign");
    if (fmt == cache::kKvF16) {
        const auto* half = reinterpret_cast<const uint16_t*>(bits.p);
        check(half[96] == 0x7bff && half[128] == 0xfbff, "FP16 saturation");
    }
}

// Three chunked queries, a nonzero row offset, more than one native tile,
// nonuniform scores and a sink. Check against a host softmax on rounded rows.
void chunked(int fmt) {
    constexpr int d = 512, n = 73, t = 3, h = 4, win = 8;
    Buffer<float> x(n * d), norm(d), freq(1), q(t * h * d), sink(h), out(t * h * d);
    Buffer<uint16_t> ref(n * d), ext((win + t + 2) * d);
    Buffer<uint8_t> rows(n * cache::kv_row_bytes(fmt, d));
    Buffer<int> sel(t * n);
    std::fill_n(x.p, n * d, 2.f);
    std::fill_n(norm.p, d, 1.f);
    freq.p[0] = .017f;
    for (int i = 0; i < win + t + 2; ++i)
        std::fill_n(ext.p + i * d, d, uint16_t(i & 1 ? 0x3f80 : 0));
    for (int i = 0; i < t * h; ++i) q.p[(i + 1) * d - 1] = (i + 1) * .035f;
    for (int i = 0; i < h; ++i) sink.p[i] = .1f * i;
    for (int i = 0; i < t * n; ++i) sel.p[i] = (17 * i + i / n) % n;
    Finish f;
    f.quant = fmt;
    f.w = norm.p;
    f.rd = 2;
    f.pos = 1;
    f.pos_step = 2;
    f.freqs = freq.p;
    f.pdst = rows.p;
    f.pdst_stride = cache::kv_row_bytes(fmt, d);
    f.dst = ref.p;
    f.dst_stride = d;
    cache::finish(x.p, n, d, d, f, nullptr);
    AttnRows a{};
    a.gen = 1; a.t0 = 2; a.win = win; a.p0 = 160; a.R = 2; a.kcap = n;
    cache::sparse_attn(q.p, ext.p, rows.p, sel.p, n, a, sink.p, h, d, t, 1.f, out.p, nullptr, fmt);
    cuda_check(cudaDeviceSynchronize());
    for (int i = 0; i < n; ++i) {
        const float angle = (1 + i * 2) * freq.p[0];
        const float y = cache::kv_scale_value(ref.p[(i + 1) * d - 1]);
        check(std::fabs(y - std::sin(angle) - std::cos(angle)) < .33f, "norm and rotary");
    }
    for (int i = 0; i < t * h; ++i) {
        const int r = i / h;
        double den = std::exp(double(sink.p[i % h])), sum[d] = {};
        for (int j = 0; j < win + n; ++j) {
            const auto* row = j < win ? ext.p + (a.t0 + r + 1 + j) * d : ref.p + sel.p[r * n + j - win] * d;
            const double w = std::exp(double(q.p[(i + 1) * d - 1]) * cache::kv_scale_value(row[d - 1]));
            den += w;
            for (int k = 0; k < d; ++k) sum[k] += w * cache::kv_scale_value(row[k]);
        }
        for (int k = 0; k < d; ++k) check(std::fabs(sum[k] / den - out.p[i * d + k]) < 1.e-5, "chunked attention");
    }
}

void run(cache::KvLayout fmt) {
    chunked(fmt.compressed);
    if (fmt.window != kKvFp8) exceptional(fmt.window);
    constexpr int d = 512, n = 8, count = 11, verify = 4;
    const size_t rb = cache::kv_row_bytes(fmt.window, d);
    Buffer<float> raw(count * d);
    Buffer<uint8_t> ring(n * rb), bak(verify * rb);
    Buffer<uint16_t> ext((n + count) * d);
    auto append = [&](int pos, int T, uint8_t* backup) {
        for (int i = 0; i < T * d; ++i) raw.p[i] = std::sin(float(i + pos * d) * .007f);
        Finish f;
        f.quant = fmt.window;
        f.dst = ext.p + n * d;
        f.dst_stride = d;
        if (fmt.window != kKvFp8) {
            f.pdst = reinterpret_cast<uint8_t*>(raw.p);
            f.pdst_stride = d * sizeof(float);
        }
        cache::finish(raw.p, T, d, d, f, nullptr);
        cache::ext_to_ring(ext.p, ring.p, pos, n, T, d, nullptr, backup, &f);
        cache::ring_to_ext(ring.p, ext.p, pos + T, n, d, nullptr, fmt.window);
        cuda_check(cudaDeviceSynchronize());
        const int m = std::min(n, T);
        check(!std::memcmp(ext.p + (n - m) * d, f.dst + (T - m) * d, m * d * 2), "immediate vs restored");
        for (int i = 0; i < T * d; ++i) {
            const float x = std::sin(float(i + pos * d) * .007f);
            const float tol = fmt.window == cache::kKvQ4 ? .077f : fmt.window == kKvFp8 ? .064f : .009f;
            check(std::fabs(cache::kv_scale_value(f.dst[i]) - x) < tol, "window roundtrip error");
        }
    };
    append(0, count, nullptr); // wrap and overwrite the first three rows
    const std::vector<uint8_t> saved(ring.p, ring.p + n * rb);
    append(count, verify, bak.p);
    cache::ring_restore(ring.p, bak.p, count, n, 1, verify, d, nullptr, fmt.window);
    cuda_check(cudaDeviceSynchronize());
    for (int r = 0; r < n; ++r)
        check((std::memcmp(ring.p + r * rb, saved.data() + r * rb, rb) == 0) == (r != count % n), "partial rollback");
    RingBatch batch;
    batch.ring[0] = ring.p;
    batch.bak[0] = bak.p;
    batch.n = 1;
    cache::ring_restore_batch(batch, count, n, 0, verify, d, nullptr, fmt.window);
    cuda_check(cudaDeviceSynchronize());
    check(!std::memcmp(ring.p, saved.data(), n * rb), "batch rollback");
    cache::ring_to_ext(ring.p, ext.p, 2, n, d, nullptr, fmt.window);
    cuda_check(cudaDeviceSynchronize());
    check(std::all_of(ext.p, ext.p + (n - 2) * d, [](uint16_t x){ return x == 0; }), "negative positions");

    // Zero queries give equal weights to one window row, two compressed
    // rows (non-contiguous selection) and the zero sink.
    Buffer<uint8_t> ckv(3 * cache::kv_row_bytes(fmt.compressed, d));
    Buffer<uint16_t> ref(3 * d);
    Buffer<float> q(4 * d), sink(4), out(4 * d);
    Buffer<int> sel(2);
    sel.p[0] = 2;
    sel.p[1] = 0;
    for (int i = 0; i < 3 * d; ++i) raw.p[i] = std::cos(float(i) * .042f);
    Finish f;
    f.quant = fmt.compressed;
    f.pdst = ckv.p;
    f.pdst_stride = cache::kv_row_bytes(fmt.compressed, d);
    f.dst = ref.p;
    f.dst_stride = d;
    cache::finish(raw.p, 3, d, d, f, nullptr);
    AttnRows rows{};
    rows.win0[0] = n - 1;
    rows.nwin[0] = 1;
    rows.nsel[0] = 2;
    for (int heads : {1, 4}) {
        cache::sparse_attn(q.p, ext.p, ckv.p, sel.p, 2, rows, sink.p, heads, d, 1, 1.f, out.p, nullptr, fmt.compressed);
        cuda_check(cudaDeviceSynchronize());
        for (int i = 0; i < heads * d; ++i) {
            const int j = i % d;
            const float expected = (cache::kv_scale_value(ext.p[(n - 1) * d + j]) + cache::kv_scale_value(ref.p[j])
                                  + cache::kv_scale_value(ref.p[2 * d + j])) * .25f;
            check(std::fabs(out.p[i] - expected) < 1.e-5f, "compressed score/value");
        }
    }

    constexpr int hd = 128;
    Buffer<uint8_t> ik(3 * cache::kv_row_bytes(fmt.index, hd));
    // Native rows keep the zeroed padding supplied by Model::dalloc.
    if (fmt.index == cache::kKvQ4 || fmt.index == cache::kKvQ8)
        std::fill_n(ik.p, 3 * cache::kv_row_bytes(fmt.index, hd), uint8_t(0xab));
    Buffer<float> weights(128);
    weights.p[0] = weights.p[64] = 1;
    std::fill_n(q.p, 2 * hd, 1.f);
    for (int i = 0; i < 3 * hd; ++i) raw.p[i] = float(i / hd - 1) * .5f;
    f.quant = fmt.index;
    f.pdst = ik.p;
    f.pdst_stride = cache::kv_row_bytes(fmt.index, hd);
    f.dst_stride = hd;
    cache::finish(raw.p, 3, hd, hd, f, nullptr);
    Rows lim{};
    lim.n[0] = 3;
    cache::index_score(q.p, weights.p, ik.p, 1, hd, 1, 4, nullptr, 0, 1, lim, out.p, 4, nullptr, fmt.index);
    cuda_check(cudaDeviceSynchronize());
    for (int j = 0; j < 3; ++j)
        for (size_t i = cache::kv_payload_bytes(fmt.index, hd); i < cache::kv_row_bytes(fmt.index, hd); ++i)
            check(ik.p[j * f.pdst_stride + i] == 0, "index padding");
    check(out.p[0] == 0 && out.p[1] == 0 && std::fabs(out.p[2] - 64.f) < .5f &&
          std::isinf(out.p[3]) && out.p[3] < 0, "index scores and masking");
    Buffer<int> cand(4);
    cand.p[2] = 1;
    lim.gen = 2; lim.p0 = 1; lim.ccap = 2; lim.blk = 2;
    cache::index_score(q.p, weights.p, ik.p, 1, hd, 2, 4, cand.p, 2, 2, lim, out.p, 4, nullptr, fmt.index);
    cuda_check(cudaDeviceSynchronize());
    check(std::isinf(out.p[2]) && std::isinf(out.p[3]) && std::fabs(out.p[4] - 64.f) < .5f &&
          std::isinf(out.p[5]) && out.p[6] == 0 && out.p[7] == 0, "candidate blocks and tail");
    std::printf("PASS window=%s ckv=%s index=%s row=%zu/%zu/%zu\n", cache::kv_name(fmt.window),
                cache::kv_name(fmt.compressed), cache::kv_name(fmt.index), rb, cache::kv_row_bytes(fmt.compressed, d), cache::kv_row_bytes(fmt.index, hd));
}
}
int main() {
    static_assert(cache::selectable);
    int n = 0;
    const cudaError_t rc = cudaGetDeviceCount(&n);
    if (rc == cudaErrorNoDevice || rc == cudaErrorInsufficientDriver || (rc == cudaSuccess && !n)) return 77;
    cuda_check(rc);
    run({});
    for (int f : {kKvBf16, cache::kKvF16, kKvFp8, cache::kKvQ8, cache::kKvQ4}) run({f, f, f});
}
