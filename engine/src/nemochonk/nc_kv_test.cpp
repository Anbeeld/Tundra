// SPDX-License-Identifier: MIT
#include "nc_kv.hpp"
#include <initializer_list>

using namespace strata::nemochonk;
using F = NcKvType;
static void check(bool ok) {
    if (!ok) std::abort();
}

int main(int argc, char** argv) {
    if (argc == 2) check(nc_kv_env() == argv[1]);
    check(nc_kv_env("q8") == "q8" && nc_kv_env("").empty() && nc_kv_env({}, true) == "auto");
    check(nc_kv_env("bogus", true) == "bogus");
    F kv{};
    constexpr size_t mib = 1u << 20;
    const auto group = [&](std::initializer_list<const char*> aliases, F want, size_t sm86, size_t portable) {
        for (const char* alias : aliases) {
            check(nc_parse_kv(alias, kv) && kv == want);
            check(9 * nc_dsa_bytes(262144, 256, 128, kv, kv) == sm86 * mib);
            check(nc_parse_kv(alias, kv, true) && kv == want);
            check(9 * nc_dsa_bytes(262144, 256, 128, kv, F::BF16) == portable * mib);
        }
    };
    group({"bf16", "f16", "fp16"}, F::BF16, 2880, 2880);
    group({"fp8", "fp8_e4m3", "E4M3"}, F::FP8, 1440, 1728);
    group({"i8", "q8_0", "Q8", "int8"}, F::Q8_0, 1530, 1800);
    group({"i4", "q4_0", "q4_1", "q4", "INT4"}, F::Q4_0, 810, 1224);
    check(nc_parse_kv("auto", kv) && kv == F::BF16);
    check(nc_parse_kv("auto", kv, true) && kv == F::Q8_0);
    check(nc_dsa_bytes(1, 256, 64, kv, F::BF16) == 672);
    check(!nc_parse_kv("q5", kv));
    check(nc_sm86_tight_context((14ull << 30) - 1, F::BF16, true, .5));
    check(!nc_sm86_tight_context(14ull << 30, F::BF16, true, 1.25));
    for (auto f : {F::FP8, F::Q8_0, F::Q4_0}) {
        check(!nc_sm86_tight_context(11520 * mib, f, true, .5));
        check(nc_sm86_tight_context(9700 * mib, f, true, .5));
    }
    check(!nc_sm86_tight_context(11520 * mib, F::Q4_0, true, 1.25));
    check(nc_sm86_tight_context(11520 * mib, F::Q4_0, true, 2.0));
    check(nc_sm86_tight_context(11010 * mib - 1, F::Q4_0, true, 1.25));
    check(!nc_sm86_tight_context(11010 * mib, F::Q4_0, true, 1.25));
    check(!nc_sm86_tight_context(10920 * mib, F::Q4_0, false, 1.25));
    std::puts("Nano KV: CLI priority, portable BF16 index, DSA+MTP budgets and SM86 fallback PASS");
}
