// SPDX-License-Identifier: MIT
// Compare the CUDA writer + packed tile loader with an independently rounded
// FP16 image. Ring-vs-linear parity alone would miss a shared stride error.
#include "strata/hy41/kv_cache.hpp"
#include "strata/hy41/kv_codec.cuh"
#include "strata/hy41/mla_latent_attn.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

using namespace strata::hy41_flash;
using namespace strata::hy41_mla;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void fp8_pairs(__half2* pairs, uint8_t* codes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    pairs[i] = kv_codec::unpack_fp8(i);
    codes[i] = kv_codec::pack_fp8(__half2float(__ushort_as_half(static_cast<unsigned short>(i))));
}

static void check_fp8_pairs() {
    std::vector<__half2> pairs(65536);
    std::vector<uint8_t> codes(pairs.size());
    __half2* device = nullptr;
    uint8_t* encoded = nullptr;
    check(cudaMalloc(&device, pairs.size() * sizeof(__half2)));
    check(cudaMalloc(&encoded, codes.size()));
    fp8_pairs<<<256, 256>>>(device, encoded);
    check(cudaMemcpy(codes.data(), encoded, codes.size(), cudaMemcpyDeviceToHost));
    check(cudaFree(encoded));
    check(cudaMemcpy(pairs.data(), device, pairs.size() * sizeof(__half2), cudaMemcpyDeviceToHost));
    check(cudaFree(device));
    const auto same = [](__half a, __half b) {
        return __half_as_ushort(a) == __half_as_ushort(b) ||
               (std::isnan(__half2float(a)) && std::isnan(__half2float(b)));
    };
    for (unsigned i = 0; i < pairs.size(); ++i) {
        const auto ref = kv_codec::unpack_fp8(i); // host CUDA reference
        if (!same(pairs[i].x, ref.x) || !same(pairs[i].y, ref.y))
            throw std::runtime_error("E4M3 pair mismatch at " + std::to_string(i));
        const float value = __half2float(__ushort_as_half(static_cast<unsigned short>(i)));
        if (codes[i] != __nv_fp8_e4m3(value).__x)
            throw std::runtime_error("E4M3 encoding mismatch at " + std::to_string(i));
    }
    std::puts("E4M3: all 65536 packed pairs and all 65536 half inputs match");
}

// Exercise the real writer on both vector-aligned planes and subspans.
template<int Bits>
static void check_extremes() {
    constexpr int R = 512, P = 64, bias = 1 << (Bits - 1);
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    const int fmt = Bits == 4 ? kKvI4 : kKvI8;
    std::vector<float> x(R + P);
    for (int i = 0; i < R + P; i += 16) {
        x[i] = inf; x[i+1] = -inf; x[i+2] = nan; x[i+3] = 65504.f;
    }
    KvCache kv;
    std::string err;
    if (!kv_cache_init(kv, 1, R, P, 1, fmt, err)) throw std::runtime_error(err);
    float* mem = nullptr;
    check(cudaMalloc(&mem, (R + P + 1) * sizeof(float)));
    for (int offset : {0, 1}) {
        float* src = mem + offset;
        check(cudaMemcpy(src, x.data(), x.size()*sizeof(float), cudaMemcpyHostToDevice));
        if (!kv_cache_append(kv, 0, 0, src, src + R, 1, err, nullptr)) throw std::runtime_error(err);
        __half scales[8];
        const auto* bytes = static_cast<const uint8_t*>(kv.kv_cmpr[0]);
        check(cudaMemcpy(scales, bytes + R*Bits/8, sizeof(scales), cudaMemcpyDeviceToHost));
        for (const auto d : scales) {
            const float peak = __half2float(d) * (bias - 1);
            if (!(peak > 65000.f && peak <= 65504.f)) throw std::runtime_error("unsafe KV scale");
        }
        for (const auto* plane : {kv.kv_cmpr[0], kv.k_pe[0]}) {
            unsigned word = 0;
            check(cudaMemcpy(&word, plane, sizeof(word), cudaMemcpyDeviceToHost));
            constexpr unsigned max = 2*bias - 1;
            const unsigned expected = max | (1u << Bits) | (unsigned(bias) << (2*Bits)) | (max << (3*Bits));
            if ((word & (Bits == 4 ? 0xffffu : ~0u)) != expected)
                throw std::runtime_error("nonfinite KV codes");
        }
    }
    check(cudaFree(mem));
    std::printf("Q%d: nonfinite, saturation and unaligned append passed\n", Bits);
}

static void round_plane(std::vector<float>& x, int fmt, int group) {
    for (size_t start = 0; start < x.size(); start += group) {
        float peak = 0;
        for (int i = 0; i < group; ++i) peak = std::max(peak, std::fabs(x[start + i]));
        const int qmax = fmt == kKvI4 ? 7 : 127;
        const float d = __half2float(__float2half_rn(peak / qmax));
        for (int i = 0; i < group; ++i) {
            float& v = x[start + i];
            if (fmt == kKvFP8) v = float(__nv_fp8_e4m3(v));
            else if (fmt == kKvBF16) v = __bfloat162float(__float2bfloat16_rn(v));
            else v = d ? d * std::clamp(int(std::nearbyint(v * (1.f / d))), -qmax, qmax) : 0.f;
        }
    }
}

int main() try {
    check_fp8_pairs();
    check_extremes<4>();
    check_extremes<8>();
    constexpr int rows = 37, heads = 32, tokens = 16, R = 512, P = 64;
    std::vector<float> q(heads * tokens * (R + P)), lat(rows * R), pe(rows * P);
    for (auto* v : {&q, &lat, &pe}) {
        for (size_t i = 0; i < v->size(); ++i)
            (*v)[i] = std::sin(float(i % 65521) * 0.71f) * (1 + (i / 16) % 5) * 0.19f;
    }
    std::fill_n(lat.begin(), 128, 0.f);
    std::fill_n(pe.begin() + 16, 16, 0.f);
    float* mem = nullptr;
    check(cudaMalloc(&mem, (q.size() + lat.size() + pe.size() + tokens * heads * R) * sizeof(float)));
    float* dl = mem + q.size();
    float* dp = dl + lat.size();
    float* out = dp + pe.size();
    check(cudaMemcpy(mem, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int fmt : {kKvBF16, kKvFP8, kKvI8, kKvI4}) {
        std::string err;
        KvCache native, ref;
        auto append = [&](KvCache& kv, int f, std::vector<float> l, std::vector<float> p) {
            if (!kv_cache_init(kv, 1, R, P, rows, f, err)) throw std::runtime_error(err);
            if (f == kKvF16) {
                round_plane(l, fmt, 128);
                round_plane(p, fmt, 16);
            }
            check(cudaMemcpy(dl, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(dp, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
            if (!kv_cache_append(kv, 0, 0, dl, dp, rows, err, nullptr)) throw std::runtime_error(err);
        };
        append(native, fmt, lat, pe);
        append(ref, kKvF16, lat, pe);
        for (auto precision : {MlaPrecision::kTcFast, MlaPrecision::kTcSplit}) {
            for (int t : {1, 8, tokens}) {
                auto run = [&](const KvCache& kv) {
                    MlaLatentArgs a;
                    a.n_head = heads; a.n_tok = t; a.scale = 1.f / 16;
                    a.q_abs = mem; a.qa_tok = R; a.qa_head = t * R;
                    a.q_rope = mem + tokens * heads * R; a.qr_tok = heads * P; a.qr_head = P;
                    a.type = static_cast<MlaCacheType>(kv_format(kv));
                    a.lat = kv.kv_cmpr[0]; a.pe = kv.k_pe[0]; a.n_kv = a.max_kv = rows;
                    a.precision = precision; a.n_split = 1;
                    a.out = out; a.out_tok = heads * R; a.out_head = R;
                    check(mla_latent_attn(a, nullptr));
                    std::vector<float> v(t * heads * R);
                    check(cudaMemcpy(v.data(), out, v.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    return v;
                };
                const auto expected = run(ref);
                if (run(native) != expected || std::all_of(expected.begin(), expected.end(), [](float x) { return x == 0; }))
                    throw std::runtime_error(std::string(kv_format_name(fmt)) + " MLA disagrees with rounded reference");
            }
        }
        std::printf("%s: exact FP16 reference, T=1/8/16, fast + split\n", kv_format_name(fmt));
    }
    check(cudaFree(mem));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
