// SPDX-License-Identifier: MIT
#include "ds4_kv.hpp"
#include <algorithm>
#include <limits>
#include <vector>

using namespace strata::ds4::cache;

static void check(bool ok) {
    if (!ok) std::abort();
}

static void integer_rows(int fmt, int d) {
    const size_t stride = kv_row_bytes(fmt, d);
    const int codes = fmt == kKvQ8 ? d : d / 2;
    const int limit = fmt == kKvQ8 ? 127 : 7;
    std::vector<uint8_t> data(3 * stride, 0xab);
    auto* row = data.data() + stride;
    for (int base = 0; base < d; base += 32) {
        float x[32], peak = 0;
        for (int i = 0; i < 32; ++i) {
            x[i] = base == 0 ? 0.f : (i - 16) * (base * 0.0031f);
            peak = std::max(peak, std::fabs(x[i]));
        }
        const uint16_t bits = kv_scale_bits(peak, fmt);
        const float scale = kv_scale_value(bits);
        row[codes + base / 16] = uint8_t(bits);
        row[codes + base / 16 + 1] = uint8_t(bits >> 8);
        for (int i = 0; i < 32; ++i) {
            const int q = kv_quantize(x[i], scale, fmt), e = base + i;
            check(std::abs(q) <= limit);
            if (fmt == kKvQ8) row[e] = uint8_t(q + 128);
            else if (i % 2 == 0) row[e / 2] = uint8_t(q + 8);
            else row[e / 2] |= uint8_t((q + 8) << 4);
        }
        for (int i = 0; i < 32; ++i) {
            const float y = kv_integer_value(row, d, base + i, fmt);
            check(std::isfinite(y) && std::fabs(y - x[i]) <= 0.51f * scale + 1.e-6f);
        }
    }
    for (size_t i = 0; i < stride; ++i) check(data[i] == 0xab && data[2 * stride + i] == 0xab);
    check(kv_quantize(1.5f, 1.f, fmt) == 2 && kv_quantize(-2.5f, 1.f, fmt) == -2);
    check(kv_quantize(-9999.f, 1.f, fmt) == -limit);
    check(kv_quantize(0.f, 0.f, fmt) == 0);
    const float inf = std::numeric_limits<float>::infinity();
    const uint32_t payload = 0x7fffffffu;
    float nan;
    std::memcpy(&nan, &payload, sizeof(nan));
    for (float bad : {nan, inf, -inf}) {
        check(kv_finite(bad) == 0 && kv_scale_bits(bad, fmt) == 0);
        check(kv_quantize(bad, 1.f, fmt) == 0 && kv_quantize(1.f, bad, fmt) == 0);
    }
    const float largest = kv_scale_value(kv_scale_bits(std::numeric_limits<float>::max(), fmt));
    check(largest > 0 && largest * limit <= kv_scale_value(0x7f7f));
}

int main(int argc, char** argv) {
    if (argc == 2) check(kv_env() == argv[1]);
    check(kv_env("q8") == "q8" && kv_env("").empty() && kv_env({}, true) == "auto");
    check(kv_env("bogus", true) == "bogus");
    struct Case { const char* arg; int fmt; size_t hd, ix; };
    const Case cases[] = {
        {"BF16", kKvBf16, 1024, 256}, {"f16", kKvF16, 1024, 256}, {"fp16", kKvF16, 1024, 256},
        {"fp8", kKvFp8, 528, 144}, {"fp8_e4m3", kKvFp8, 528, 144}, {"E4M3", kKvFp8, 528, 144},
        {"int8", kKvQ8, 544, 144}, {"q8", kKvQ8, 544, 144}, {"q8_0", kKvQ8, 544, 144}, {"i8", kKvQ8, 544, 144},
        {"int4", kKvQ4, 288, 80}, {"q4", kKvQ4, 288, 80}, {"q4_0", kKvQ4, 288, 80},
        {"q4_1", kKvQ4, 288, 80}, {"i4", kKvQ4, 288, 80},
    };
    KvLayout l;
    for (const auto& c : cases) {
        check(parse_kv(c.arg, l) && l.valid() && !l.native());
        check(l.window == c.fmt && l.compressed == c.fmt && l.index == c.fmt);
        check(std::string(info_name(l)) == kv_name(c.fmt));
        check(kv_row_bytes(l.window, 512) == c.hd && kv_row_bytes(l.index, 128) == c.ix);
    }
    check(parse_kv("auto", l) && l.native());
    check(std::string(info_name(l)) == "fp4");
    check(40 * 128 * kv_row_bytes(l.window, 512) == 2703360);
    check(kv_row_bytes(l.compressed, 512) == 288 && kv_row_bytes(l.index, 128) == 80);
    check(!parse_kv("q5", l) && l.native() && !kv_row_bytes(123, 512) && !kv_row_bytes(kKvQ8, 31));
    check(!KvLayout{kKvQ4, kKvFp4, kKvFp4p}.valid());
    for (int d : {128, 512}) for (int fmt : {kKvQ4, kKvQ8}) integer_rows(fmt, d);
    std::puts("DS4 KV: CLI aliases, row geometry, groupwise roundtrip and guards PASS");
}
