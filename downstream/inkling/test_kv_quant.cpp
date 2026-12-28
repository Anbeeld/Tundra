// MIT License, Copyright (c) 2026 alesha-pro
#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../../engine/src/inkling2/ink_batch.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace ink2;

namespace {

void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

void test_parser_and_aliases() {
    auto expect_ok = [](const char* s, bool want_auto, KvDtype want_dt) {
        const KvTypeParseResult r = parse_kv_type(s);
        assert(r.ok);
        assert(r.is_auto == want_auto);
        if (!want_auto) assert(r.dtype == want_dt);
    };

    expect_ok("auto", true, KvDtype::FP16);
    expect_ok("  AUTO \t", true, KvDtype::FP16);

    expect_ok("fp16", false, KvDtype::FP16);
    expect_ok("f16", false, KvDtype::FP16);
    expect_ok("FP16", false, KvDtype::FP16);

    expect_ok("bf16", false, KvDtype::BF16);
    expect_ok("BF16", false, KvDtype::BF16);

    expect_ok("fp8", false, KvDtype::FP8_E4M3);
    expect_ok("fp8_e4m3", false, KvDtype::FP8_E4M3);
    expect_ok("e4m3", false, KvDtype::FP8_E4M3);
    expect_ok(" E4M3 ", false, KvDtype::FP8_E4M3);

    expect_ok("q8", false, KvDtype::Q8);
    expect_ok("int8", false, KvDtype::Q8);
    expect_ok("q8_0", false, KvDtype::Q8);
    expect_ok("i8", false, KvDtype::Q8);
    expect_ok("Q8_0", false, KvDtype::Q8);

    expect_ok("q4", false, KvDtype::Q4);
    expect_ok("int4", false, KvDtype::Q4);
    expect_ok("q4_0", false, KvDtype::Q4);
    expect_ok("q4_1", false, KvDtype::Q4);
    expect_ok("i4", false, KvDtype::Q4);
    expect_ok("INT4", false, KvDtype::Q4);

    expect_ok("k8v8", false, KvDtype::K8V8);
    expect_ok("k8v4", false, KvDtype::K8V4);

    const char* bad[] = {nullptr, "", "   ", "\t\n", "fp4", "fp32", "q2", "q5_0", "int2", "k4v4", "auto1"};
    for (const char* s : bad) {
        const KvTypeParseResult r = parse_kv_type(s);
        assert(!r.ok);
    }

    assert(std::string(kv_dtype_name(KvDtype::FP16)) == "fp16");
    assert(std::string(kv_dtype_name(KvDtype::BF16)) == "bf16");
    assert(std::string(kv_dtype_name(KvDtype::FP8_E4M3)) == "fp8");
    assert(std::string(kv_dtype_name(KvDtype::Q8)) == "q8");
    assert(std::string(kv_dtype_name(KvDtype::Q4)) == "q4");
    assert(std::string(kv_dtype_name(KvDtype::K8V8)) == "k8v8");
    assert(std::string(kv_dtype_name(KvDtype::K8V4)) == "k8v4");

    assert(kv_dtype_is_16bit(KvDtype::FP16));
    assert(kv_dtype_is_16bit(KvDtype::BF16));
    assert(!kv_dtype_is_16bit(KvDtype::FP8_E4M3));
    assert(!kv_dtype_is_16bit(KvDtype::Q8));
    assert(!kv_dtype_is_16bit(KvDtype::Q4));

    assert(!kv_dtype_is_int_quant(KvDtype::FP16));
    assert(!kv_dtype_is_int_quant(KvDtype::BF16));
    assert(!kv_dtype_is_int_quant(KvDtype::FP8_E4M3));
    assert(kv_dtype_is_int_quant(KvDtype::Q8));
    assert(kv_dtype_is_int_quant(KvDtype::Q4));
    assert(kv_dtype_is_int_quant(KvDtype::K8V8));
    assert(kv_dtype_is_int_quant(KvDtype::K8V4));
}

void test_env_resolution() {
    set_env("TUNDRA_KV_TYPE", nullptr);
    set_env("STRATA_KV_TYPE", nullptr);

    const char* name = nullptr;
    const char* val = nullptr;
    KvTypeParseResult r = resolve_kv_type_from_env(&name, &val);
    assert(r.ok && r.is_auto && name == nullptr && val == nullptr);

    set_env("STRATA_KV_TYPE", "q4_0");
    r = resolve_kv_type_from_env(&name, &val);
    assert(r.ok && !r.is_auto && r.dtype == KvDtype::Q4);
    assert(name != nullptr && std::string(name) == "STRATA_KV_TYPE");

    // TUNDRA_KV_TYPE takes precedence over STRATA_KV_TYPE
    set_env("TUNDRA_KV_TYPE", "bf16");
    r = resolve_kv_type_from_env(&name, &val);
    assert(r.ok && !r.is_auto && r.dtype == KvDtype::BF16);
    assert(name != nullptr && std::string(name) == "TUNDRA_KV_TYPE");

    set_env("TUNDRA_KV_TYPE", "bad_fmt");
    r = resolve_kv_type_from_env(&name, &val);
    assert(!r.ok);
    assert(name != nullptr && std::string(name) == "TUNDRA_KV_TYPE");
    assert(val != nullptr && std::string(val) == "bad_fmt");

    // Whitespace-only TUNDRA_KV_TYPE is treated as unset and falls through to STRATA_KV_TYPE.
    set_env("TUNDRA_KV_TYPE", "   \t ");
    set_env("STRATA_KV_TYPE", "q4");
    r = resolve_kv_type_from_env(&name, &val);
    assert(r.ok && !r.is_auto && r.dtype == KvDtype::Q4);
    assert(name != nullptr && std::string(name) == "STRATA_KV_TYPE");

    set_env("STRATA_KV_TYPE", " \r\n ");
    r = resolve_kv_type_from_env(&name, &val);
    assert(r.ok && r.is_auto && name == nullptr && val == nullptr);

    set_env("TUNDRA_KV_TYPE", nullptr);
    set_env("STRATA_KV_TYPE", nullptr);
}

void test_fp16_and_bf16_conversions() {
    // Mantissa-to-exponent carry cases (catches | instead of + bug!)
    assert(f32_to_fp16(1.9999f) == 0x4000u);      // -> 2.0
    assert(f32_to_fp16(0.4999f) == 0x3800u);      // -> 0.5
    assert(f32_to_fp16(7.9999f) == 0x4800u);      // -> 8.0
    assert(f32_to_fp16(0.124998f) == 0x3000u);    // -> 0.125
    assert(f32_to_fp16(-1.9999f) == 0xC000u);     // -> -2.0

    // Overflow boundary (65519 -> 65504, 65520 -> +Inf, ties-to-even)
    assert(f32_to_fp16(65504.0f) == 0x7BFFu);
    assert(f32_to_fp16(65519.0f) == 0x7BFFu);
    assert(f32_to_fp16(65520.0f) == 0x7C00u);
    assert(f32_to_fp16(-65520.0f) == 0xFC00u);

    // Ties-to-even for normal and subnormal
    assert(f32_to_fp16(1.0f + 0.5f / 1024.0f) == 0x3C00u);   // even lsb=0 stays 0
    assert(f32_to_fp16(1.0f + 1.5f / 1024.0f) == 0x3C02u);   // odd lsb=1 rounds up to 2
    assert(f32_to_fp16(std::ldexp(0.5f, -24)) == 0x0000u);   // subnormal tie to 0 (even)
    assert(f32_to_fp16(std::ldexp(1.5f, -24)) == 0x0002u);   // subnormal tie to 2 (even)
    assert(f32_to_fp16(std::ldexp(1023.5f, -24)) == 0x0400u); // subnormal carry to min normal

    // Signed zero, +/-Inf, NaN
    assert(f32_to_fp16(0.0f) == 0x0000u);
    assert(f32_to_fp16(-0.0f) == 0x8000u);
    assert(f32_to_fp16(std::numeric_limits<float>::infinity()) == 0x7C00u);
    assert(f32_to_fp16(-std::numeric_limits<float>::infinity()) == 0xFC00u);
    assert(std::isnan(fp16_to_f32(f32_to_fp16(std::numeric_limits<float>::quiet_NaN()))));

    // BF16 NaN preservation (must never round NaN into Inf)
    assert(std::isnan(bf16_to_f32(f32_to_bf16(std::numeric_limits<float>::quiet_NaN()))));
    uint32_t max_nan_bits = 0x7FFFFFFFu;
    float max_nan = 0.0f;
    std::memcpy(&max_nan, &max_nan_bits, 4);
    assert(std::isnan(bf16_to_f32(f32_to_bf16(max_nan))));
}

void test_cpu_codec_edge_and_random_vectors() {
    constexpr int kDim = 1024;
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // 1. Exact allocated bytes per visit-position on CPU SlotKvPages (packed FP16 scales for Q8/Q4)
    {
        for (const auto& pair : std::vector<std::pair<KvDtype, size_t>>{
                 {KvDtype::FP16, 4096u}, {KvDtype::BF16, 4096u},
                 {KvDtype::Q8, 2176u}, {KvDtype::Q4, 1152u}}) {
            SlotKvPages p;
            p.init(1, 1, kDim, 64, pair.first);
            std::vector<float> z(kDim, 1.0f);
            p.store_global(0, 0, z.data(), z.data());
            assert(p.allocated_bytes_per_visit_pos() == pair.second);
            const size_t ks = p.glob_k_scales[0].empty() ? 0u : p.glob_k_scales[0][0].size();
            const size_t vs = p.glob_v_scales[0].empty() ? 0u : p.glob_v_scales[0][0].size();
            const size_t page_bytes = p.glob_k_pages[0][0].size() + p.glob_v_pages[0][0].size() +
                                      (ks + vs) * sizeof(float);
            assert(page_bytes == static_cast<size_t>(kKvPageTokens) * pair.second);
        }
    }

    // 2. Boundary vectors (FP16 carry-boundary, overflow, Inf, NaN) -> zero UB, finite outputs
    {
        SlotKvPages pq8, pq4, pk8v4;
        pq8.init(1, 1, kDim, 64, KvDtype::Q8);
        pq4.init(1, 1, kDim, 64, KvDtype::Q4);
        pk8v4.init(1, 1, kDim, 64, KvDtype::K8V4);

        // Q8 carry boundary: amax/127 just below 0.0078125 (power-of-two FP16 boundary)
        std::vector<float> vq8(kDim, 0.0f), out_k(kDim), out_v(kDim);
        vq8[0] = 127.0f * (0.0078125f - 0.0000005f);
        vq8[1] = -vq8[0];
        pq8.store_global(0, 0, vq8.data(), vq8.data());
        pq8.load_global(0, 0, out_k.data(), out_v.data());
        assert(std::fabs(out_k[0] - vq8[0]) < 0.004f);
        assert(std::fabs(out_k[1] - vq8[1]) < 0.004f);

        // Q4 carry boundary: span/15 just below 0.125
        std::vector<float> vq4(kDim, 0.0f);
        vq4[0] = 0.0f;
        vq4[1] = 15.0f * (0.125f - 0.00001f);
        pq4.store_global(0, 0, vq4.data(), vq4.data());
        pq4.load_global(0, 0, out_k.data(), out_v.data());
        assert(std::fabs(out_k[0] - vq4[0]) < 1e-4f);
        assert(std::fabs(out_k[1] - vq4[1]) < 0.01f);

        // Extreme values, overflow (> 127*65504, > 15*65504), +/-Inf, NaN -> deterministic saturation, zero UBSan!
        std::vector<float> extreme(kDim, 0.0f);
        extreme[0] = 1e7f;
        extreme[1] = -1e7f;
        extreme[32] = 1e30f;
        extreme[33] = -1e30f;
        extreme[64] = 1.52662e25f;
        extreme[65] = pos_inf;
        extreme[66] = neg_inf;
        extreme[67] = qnan;
        // Group of all NaNs at [128..191]
        for (int i = 128; i < 192; ++i) extreme[i] = qnan;

        pq8.store_global(0, 1, extreme.data(), extreme.data());
        pq8.load_global(0, 1, out_k.data(), out_v.data());
        for (int i = 0; i < kDim; ++i) assert(std::isfinite(out_k[i]) && std::isfinite(out_v[i]));
        assert(std::fabs(out_k[0] - 8319008.0f) < 1.0f);
        assert(std::fabs(out_k[1] + 8319008.0f) < 1.0f);
        assert(std::fabs(out_k[32] - 8319008.0f) < 1.0f);
        assert(std::fabs(out_k[65] - 8319008.0f) < 1.0f);
        assert(std::fabs(out_k[66] + 8319008.0f) < 1.0f);
        assert(out_k[67] == 0.0f);
        assert(out_k[128] == 0.0f);

        pq4.store_global(0, 1, extreme.data(), extreme.data());
        pq4.load_global(0, 1, out_k.data(), out_v.data());
        for (int i = 0; i < kDim; ++i) assert(std::isfinite(out_k[i]) && std::isfinite(out_v[i]));
        assert(out_k[128] == 0.0f);

        // Positive-only 1e7/1e30/+Inf group for Q4 -> exact saturation 15*65504 = 982560
        std::vector<float> pos_ext(kDim, 0.0f);
        pos_ext[0] = 0.0f;
        pos_ext[1] = 1e7f;
        pos_ext[64] = 0.0f;
        pos_ext[65] = pos_inf;
        pq4.store_global(0, 2, pos_ext.data(), pos_ext.data());
        pq4.load_global(0, 2, out_k.data(), out_v.data());
        assert(std::fabs(out_k[1] - 982560.0f) < 1.0f);
        assert(std::fabs(out_k[65] - 982560.0f) < 1.0f);

        // Legacy K8V4 compatibility check on both normal and extreme inputs
        pk8v4.store_global(0, 0, extreme.data(), extreme.data());
        pk8v4.load_global(0, 0, out_k.data(), out_v.data());
        for (int i = 0; i < kDim; ++i) assert(std::isfinite(out_k[i]) && std::isfinite(out_v[i]));
        std::vector<float> k8v4_v(kDim, 0.0f);
        for (int i = 0; i < 64; ++i) k8v4_v[i] = -0.33333f + 0.05f * static_cast<float>(i);
        pk8v4.store_global(0, 1, k8v4_v.data(), k8v4_v.data());
        pk8v4.load_global(0, 1, out_k.data(), out_v.data());
        for (int i = 0; i < 64; ++i) assert(std::fabs(out_v[i] - k8v4_v[i]) < 0.16f);
    }

    // 3. 6,400 random N(0,1) rows (204,800 Q8 groups, 102,400 Q4 groups): 0 corrupted groups!
    {
        std::mt19937 rng(20261228u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        SlotKvPages pq8, pq4;
        pq8.init(1, 1, kDim, 64, KvDtype::Q8);
        pq4.init(1, 1, kDim, 64, KvDtype::Q4);
        std::vector<float> row(kDim), out_k(kDim), out_v(kDim);
        for (int r = 0; r < 6400; ++r) {
            for (int i = 0; i < kDim; ++i) row[i] = nd(rng);
            const int slot_pos = r % 64;
            pq8.store_global(0, slot_pos, row.data(), row.data());
            pq8.load_global(0, slot_pos, out_k.data(), out_v.data());
            for (int g = 0; g < kDim / 32; ++g) {
                float am = 0.0f, max_err = 0.0f;
                for (int i = g * 32; i < (g + 1) * 32; ++i) {
                    am = std::max(am, std::fabs(row[i]));
                    max_err = std::max(max_err, std::fabs(out_k[i] - row[i]));
                }
                const float tol = am / 127.0f * 0.65f + 1e-4f;
                assert(max_err <= tol);
            }
            pq4.store_global(0, slot_pos, row.data(), row.data());
            pq4.load_global(0, slot_pos, out_k.data(), out_v.data());
            for (int g = 0; g < kDim / 64; ++g) {
                float mn = row[g * 64], mx = row[g * 64], max_err = 0.0f;
                for (int i = g * 64; i < (g + 1) * 64; ++i) {
                    mn = std::min(mn, row[i]);
                    mx = std::max(mx, row[i]);
                    max_err = std::max(max_err, std::fabs(out_k[i] - row[i]));
                }
                const float tol = (mx - mn) / 15.0f * 0.65f + 2e-3f;
                assert(max_err <= tol);
            }
        }
    }
}

void test_byte_budgets() {
    assert(kv_bytes_per_visit_pos(KvDtype::FP16) == 4096u);
    assert(kv_bytes_per_visit_pos(KvDtype::BF16) == 4096u);
    assert(kv_bytes_per_visit_pos(KvDtype::FP8_E4M3) == 2112u);
    assert(kv_bytes_per_visit_pos(KvDtype::K8V8) == 2112u);
    assert(kv_bytes_per_visit_pos(KvDtype::K8V4) == 1600u);
    assert(kv_bytes_per_visit_pos(KvDtype::Q8) == 2176u);
    assert(kv_bytes_per_visit_pos(KvDtype::Q4) == 1152u);

    constexpr size_t k256k = 262144u;
    constexpr size_t kGiB = 1024ull * 1024ull * 1024ull;
    const double fp16_gib = static_cast<double>(kv_bytes_per_token_global(KvDtype::FP16) * k256k) / static_cast<double>(kGiB);
    const double bf16_gib = static_cast<double>(kv_bytes_per_token_global(KvDtype::BF16) * k256k) / static_cast<double>(kGiB);
    const double fp8_gib  = static_cast<double>(kv_bytes_per_token_global(KvDtype::FP8_E4M3) * k256k) / static_cast<double>(kGiB);
    const double q8_gib   = static_cast<double>(kv_bytes_per_token_global(KvDtype::Q8) * k256k) / static_cast<double>(kGiB);
    const double q4_gib   = static_cast<double>(kv_bytes_per_token_global(KvDtype::Q4) * k256k) / static_cast<double>(kGiB);
    assert(std::fabs(fp16_gib - 8.0) < 1e-6);
    assert(std::fabs(bf16_gib - 8.0) < 1e-6);
    assert(std::fabs(fp8_gib - 4.125) < 1e-6);
    assert(std::fabs(q8_gib - 4.25) < 1e-6);
    assert(std::fabs(q4_gib - 2.25) < 1e-6);
    assert(q4_gib < fp8_gib * 0.55);

    const SlotMemBudget b_fp16 = estimate_slot_bytes(65536, KvDtype::FP16, false);
    const SlotMemBudget b_bf16 = estimate_slot_bytes(65536, KvDtype::BF16, false);
    const SlotMemBudget b_fp8  = estimate_slot_bytes(65536, KvDtype::FP8_E4M3, false);
    const SlotMemBudget b_q8   = estimate_slot_bytes(65536, KvDtype::Q8, false);
    const SlotMemBudget b_q4   = estimate_slot_bytes(65536, KvDtype::Q4, false);
    assert(b_fp16.global_kv_bytes == b_bf16.global_kv_bytes);
    assert(b_q4.global_kv_bytes < b_fp8.global_kv_bytes);
    assert(b_fp8.global_kv_bytes < b_fp16.global_kv_bytes);
    assert(b_q8.global_kv_bytes < b_fp16.global_kv_bytes);
}

void test_slot_kv_pages_roundtrip() {
    constexpr int kDim = 1024;
    std::vector<float> k_ref(kDim), v_ref(kDim);
    for (int i = 0; i < kDim; ++i) {
        const float t = static_cast<float>(i);
        // Asymmetric K with DC offset (non-RoPE channels) and RMS-scaled V
        k_ref[i] = 1.75f + 2.2f * std::sin(t * 0.17f) + 0.8f * std::cos(t * 0.43f);
        v_ref[i] = -0.35f + 1.1f * std::cos(t * 0.23f) - 0.6f * std::sin(t * 0.11f);
    }

    struct Case {
        KvDtype dt;
        double max_k_rmse;
        double max_v_rmse;
        double min_cos;
    };
    const Case cases[] = {
        {KvDtype::FP16,     2e-3, 2e-3, 0.99999},
        {KvDtype::BF16,     2e-2, 1e-2, 0.9999},
        {KvDtype::FP8_E4M3, 1.2e-1, 8e-2, 0.998},
        {KvDtype::Q8,       2e-2, 1.5e-2, 0.9999},
        {KvDtype::Q4,       2.5e-1, 1.5e-1, 0.994},
        {KvDtype::K8V8,     2.5e-2, 2e-2, 0.9999},
        {KvDtype::K8V4,     2.5e-2, 1.5e-1, 0.994},
    };

    for (const auto& tc : cases) {
        SlotKvPages pages;
        pages.init(1, 1, kDim, 64, tc.dt);
        pages.store_global(0, 0, k_ref.data(), v_ref.data());
        pages.store_swa(0, 3, k_ref.data(), v_ref.data());

        // Edge cases: all zeros, constant non-zero, tiny values
        std::vector<float> zeros(kDim, 0.0f);
        std::vector<float> const_v(kDim, 3.25f);
        std::vector<float> tiny_v(kDim, 1e-6f);
        pages.store_global(0, 1, zeros.data(), zeros.data());
        pages.store_global(0, 2, const_v.data(), tiny_v.data());

        std::vector<float> k_out(kDim), v_out(kDim);
        pages.load_global(0, 0, k_out.data(), v_out.data());
        double k_se = 0.0, v_se = 0.0, k_dot = 0.0, k_n1 = 0.0, k_n2 = 0.0;
        for (int i = 0; i < kDim; ++i) {
            assert(std::isfinite(k_out[i]) && std::isfinite(v_out[i]));
            const double dk = k_out[i] - k_ref[i];
            const double dv = v_out[i] - v_ref[i];
            k_se += dk * dk;
            v_se += dv * dv;
            k_dot += static_cast<double>(k_out[i]) * static_cast<double>(k_ref[i]);
            k_n1 += static_cast<double>(k_ref[i]) * static_cast<double>(k_ref[i]);
            k_n2 += static_cast<double>(k_out[i]) * static_cast<double>(k_out[i]);
        }
        const double k_rmse = std::sqrt(k_se / kDim);
        const double v_rmse = std::sqrt(v_se / kDim);
        const double k_cos = k_dot / std::sqrt(k_n1 * k_n2);
        assert(k_rmse <= tc.max_k_rmse);
        assert(v_rmse <= tc.max_v_rmse);
        assert(k_cos >= tc.min_cos);

        // Verify zeros / const / tiny produce finite non-NaN outputs
        pages.load_global(0, 1, k_out.data(), v_out.data());
        for (int i = 0; i < kDim; ++i) assert(k_out[i] == 0.0f && v_out[i] == 0.0f);

        pages.load_global(0, 2, k_out.data(), v_out.data());
        for (int i = 0; i < kDim; ++i) {
            assert(std::isfinite(k_out[i]) && std::isfinite(v_out[i]));
            assert(std::fabs(k_out[i] - 3.25f) < 0.05f);
            assert(std::fabs(v_out[i]) < 1e-4f);
        }

        // Verify SWA roundtrip matches global roundtrip identically
        std::vector<float> swa_k(kDim), swa_v(kDim);
        pages.load_global(0, 0, k_out.data(), v_out.data());
        pages.load_swa(0, 3, swa_k.data(), swa_v.data());
        assert(std::memcmp(k_out.data(), swa_k.data(), kDim * sizeof(float)) == 0);
        assert(std::memcmp(v_out.data(), swa_v.data(), kDim * sizeof(float)) == 0);
    }
}

}  // namespace

int main() {
    test_parser_and_aliases();
    test_env_resolution();
    test_fp16_and_bf16_conversions();
    test_byte_budgets();
    test_slot_kv_pages_roundtrip();
    test_cpu_codec_edge_and_random_vectors();
    std::printf("test_kv_quant OK\n");
    return 0;
}
