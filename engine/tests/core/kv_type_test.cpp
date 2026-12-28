// SPDX-License-Identifier: MIT
// Host only. No driver, model, or process environment required.
#include "strata/core/kv_type.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/program/kve3_auto.hpp"

#include <cmath>
#include <cstdio>
#include <string_view>

namespace kv = strata::core::kv_type;
namespace k = strata::kernels;
using namespace std::literals::string_view_literals;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    CHECK(kv::is_option("--kv") && kv::is_option("--kv-type"));
    CHECK(!kv::is_option("--kv-resident") && !kv::is_option("--kv-grow"));
    CHECK(kv::environment("i8", "i4") == "i8"sv);
    CHECK(kv::environment("", "f16") == "f16"sv);
    CHECK(kv::environment(nullptr, nullptr) == "auto"sv);
    CHECK(kv::automatic(false, 262144) == "fp16"sv);
    CHECK(kv::automatic(true, 131071) == "fp16"sv);
    CHECK(kv::automatic(true, 131072) == "int8"sv);
    const struct { const char* input; std::string_view expected; } cases[] = {
        {"AuTO", "auto"}, {"FP16", "fp16"}, {"F16", "fp16"}, {"bF16", "bf16"},
        {"fp8", "fp8"}, {"FP8_E4m3", "fp8"}, {"e4M3", "fp8"},
        {"q8", "int8"}, {"Q8_0", "int8"}, {"INT8", "int8"}, {"i8", "int8"},
        {"q4", "q4_0"}, {"INT4", "q4_0"}, {"q4_0", "q4_0"}, {"Q4_1", "q4_0"},
        {"i4", "q4_0"}, {"K8V4", "k8v4"}
    };
    for (const auto& c : cases) {
        const char* name = kv::parse(c.input);
        CHECK(name && name == c.expected);
    }
    for (auto bad : {"", "auto ", "fp4", "fp8_e5m2", "q8_1", "q4_2", "4", "i8x", "--help"})
        CHECK(!kv::parse(bad));

    // Both shapes have two KV heads of width 256, with 10 or 12 QSA layers.
    const auto s = k::qsa_real_shapes();
    const auto bytes = [&](bool q4, bool hybrid, bool byte) {
        return strata::program::kve3_auto::kv_bytes_per_cell_per_layer(
            s.n_head_kv, s.head_dim, q4, hybrid, byte);
    };
    CHECK(bytes(false, false, false) == 2048);
    CHECK(bytes(false, false, true) == k::kv_q8_bytes_per_cell(s));
    CHECK(bytes(false, false, true) == 1056);
    CHECK(bytes(true, false, false) == k::kv_q4_bytes_per_cell(s));
    CHECK(bytes(true, false, false) == 576);
    CHECK(bytes(false, true, false) == 816);
    CHECK(10 * bytes(false, false, true) == 10560 && 12 * bytes(false, false, true) == 12672);
    CHECK(10 * bytes(true, false, false) == 5760 && 12 * bytes(true, false, false) == 6912);
    CHECK(strata::program::kve3_auto::host_kv_bytes_per_session(12, 5, 4, 576) == 12 * (8 * 576 + 64));

    bool seen[512]{};
    for (unsigned bits = 0; bits < 8; ++bits) {
        const int tag = kv::snapshot_flags(bits & 1, bits & 2, bits & 4);
        CHECK(tag >= 0 && tag < 512 && !(tag & 63) && !seen[tag]);
        seen[tag] = true;
    }
    CHECK(kv::snapshot_flags(false, true, false) == 64);
    CHECK(kv::snapshot_flags(false, false, true) == 128);
    for (unsigned c = 0; c <= 255; ++c) {
        if ((c & 127) == 127) continue;  // reserved NaNs
        const float value = k::kv_fp8_to_f32(static_cast<uint8_t>(c));
        const auto h = static_cast<uint16_t>(((c & 128) << 8) | ((c & 127) << 7));
        CHECK(256.0f * k::f32_from_f16(h) == value);
        CHECK(k::kv_fp8_from_f32(value) == (value == 0.0f ? 0 : c));
    }
    CHECK(k::kv_fp8_from_f32(1.0625f) == 0x38);
    CHECK(k::kv_fp8_from_f32(1.1875f) == 0x3a);
    CHECK(k::kv_fp8_from_f32(-500.0f) == 0xfe);
    std::puts("kv_type_test: OK");
}
