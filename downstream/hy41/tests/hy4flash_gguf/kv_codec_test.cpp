// SPDX-License-Identifier: MIT
// Host numerics against the CUDA header reference. No device or runtime.
#include "strata/hy41/kv_codec.cuh"
#include "strata/hy41/fp8.hpp"
#include <cstdio>
#include <limits>
#include <stdexcept>

using namespace strata::hy41_flash;

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template<int Bits>
static void integers() {
    constexpr int m = (1 << (Bits - 1)) - 1;
    for (float peak : {0.f, 0.0001f, 0.7f, 1.f, 127.f}) {
        const __half d = kv_codec::scale<Bits>(peak);
        const float scale = __half2float(d);
        const float inv = scale > 0 ? 1.f / scale : 0;
        for (int i = -m; i <= m; ++i) {
            const float x = float(i) * scale;
            const unsigned lo = kv_codec::code<Bits>(x, inv);
            const unsigned hi = kv_codec::code<Bits>(-x, inv);
            const auto v = __half22float2(kv_codec::unpack<Bits>(lo | (hi << Bits), d));
            check(v.x == __half2float(__float2half_rn(x)) && v.y == -v.x, "signed pair round trip");
        }
    }
    check(kv_codec::code<Bits>(-1000, 1) == 1 && kv_codec::code<Bits>(1000, 1) == 2 * m + 1, "saturation");
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    check(__half2float(kv_codec::scale<Bits>(nan)) == 0, "NaN peak");
    check(kv_codec::code<Bits>(nan, 1) == m + 1 && kv_codec::code<Bits>(inf, 0) == m + 1, "NaN code");
    for (float peak : {65472.f, 65504.f, 65536.f, std::numeric_limits<float>::max(), inf}) {
        const __half d = kv_codec::scale<Bits>(peak);
        const float inv = 1.f / __half2float(d);
        const unsigned lo = kv_codec::code<Bits>(-peak, inv);
        const unsigned hi = kv_codec::code<Bits>(peak, inv);
        const auto v = __half22float2(kv_codec::unpack<Bits>(lo | (hi << Bits), d));
        check(lo == 1 && hi == 2 * m + 1 && std::isfinite(v.x) && v.x == -v.y, "bounded decode");
    }
}

int main() try {
    integers<4>();
    integers<8>();
    for (unsigned u = 0; u < 256; ++u) {
        const uint8_t pairs[]{uint8_t(u), uint8_t(u ^ 128)};
        float expected[2];
        dequant_f8_e4m3_row(pairs, 2, expected);
        const auto v = __half22float2(kv_codec::unpack_fp8(pairs[0] | (pairs[1] << 8)));
        if ((u & 127) == 127) check(std::isnan(v.x) && std::isnan(v.y), "E4M3 NaN");
        else {
            check(v.x == expected[0] && v.y == expected[1], "E4M3 decode");
            check(kv_codec::pack_fp8(expected[0]) == u, "E4M3 encode");
        }
    }
    for (unsigned i = 0; i < 126; ++i) {
        const uint8_t codes[]{uint8_t(i), uint8_t(i + 1)};
        float edges[2];
        dequant_f8_e4m3_row(codes, 2, edges);
        const float mid = (edges[0] + edges[1]) * .5f;
        for (float x : {std::nextafter(mid, 0.f), mid, std::nextafter(mid, 448.f)}) {
            check(kv_codec::pack_fp8(x) == __nv_fp8_e4m3(x).__x, "E4M3 tie");
            check(kv_codec::pack_fp8(-x) == __nv_fp8_e4m3(-x).__x, "E4M3 negative tie");
        }
    }
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    for (float x : {0.f, -0.f, 448.f, 999.f, -999.f, inf, -inf, nan, -nan})
        check(kv_codec::pack_fp8(x) == __nv_fp8_e4m3(x).__x, "E4M3 special");
    std::puts("Hy4.1 KV signed pairs, nonfinite inputs and E4M3 boundaries passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
