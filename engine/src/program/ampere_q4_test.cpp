#include "strata/program/ampere_q4.hpp"
#include <cstdio>
#include <cstring>

// Exercise the profile without a CUDA context. Each case binds its own RuntimeConfig snapshot.
int main() {
    using namespace strata::program;
    int failed = 0;
    const auto check = [&](bool good, const char* why) {
        if (!good) {
            std::fprintf(stderr, "ampere_q4: %s\n", why);
            ++failed;
        }
    };
    char mask[] = "STRATA_W2_3090=20", cap[] = "STRATA_BATCH_WIN_MAX=24";
    char hc[] = "STRATA_HC_Q8_Q4=0", auto_df[] = "STRATA_DF2_BATCH_AUTO=0";
    char wrong[] = "STRATA_BATCH_WIN_MAX=24x", zero[] = "STRATA_W2_3090=0";
    char* wanted[] = {mask, cap, nullptr};
    char* existing[] = {mask, cap, hc, auto_df, nullptr};
    char* invalid[] = {wrong, zero, nullptr};
    const auto test = [&](char** env, int devices, int minor, int sm, bool planner, const char* q4) {
        const RuntimeConfig config(env);
        const RuntimeConfig::Lease binding(config);
        check(bool(binding), "lease");
        ampere_q4_profile(devices, 8, minor, sm);
        const auto eq = [&](const char* key, const char* expect) {
            auto v = config.get(key);
            check(expect ? v && !std::strcmp(v, expect) : !v, key);
        };
        eq("STRATA_BATCH_WINDOW_CAP", planner ? "24" : nullptr);
        eq("STRATA_BATCH_WINDOW_PLANNER", planner ? "1" : nullptr);
        eq("STRATA_BATCH_WIDE_DF2", planner ? "1" : nullptr);
        eq("STRATA_DF2_BATCH_AUTO", env == existing ? "0" : planner ? "1" : nullptr);
        eq("STRATA_HC_Q8_Q4", q4);
        const strata::memory::Placement facts{false, false, true, false, false, 10240, 24, 10240,
                                              strata::memory::KvFormat::Int8};
        check(config.resolve(64, facts, {64}, 512, 512).has_value(), "c=24 runtime policy");
    };
    test(wanted, 2, 6, 82, false, nullptr);
    test(wanted, 1, 0, 108, false, nullptr);
    test(wanted, 1, 6, 28, false, nullptr);
    test(wanted, 1, 6, 46, false, nullptr);
    test(invalid, 1, 6, 82, false, nullptr);
    test(wanted, 1, 6, 68, true, nullptr);
    test(wanted, 1, 6, 82, true, "1");
    test(existing, 1, 6, 82, true, "0");
    std::printf("ampere_q4: 8 profiles, %d failures\n", failed);
    return failed ? 1 : 0;
}
