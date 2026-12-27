// MIT License, Copyright (c) 2026 alesha-pro
#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "prefold.hpp"
#include "lookup.hpp"
#include "../../engine/src/inkling2/cuda/ink_dflash2_path.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>

inline bool& keep_q8_0_dense() {
    static bool v = false;
    return v;
}

namespace {
void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

struct Opts {
    int gpu_index = 0;
    std::string dspark_path;
    int spec_beam = 0;
    float spec_cost = 0.f;
    float spec_plain = -1.f;
};
struct Cfg {
    Opts bopts;
    std::string draft_mode = "auto";
};
struct Spec {
    int beam = 4;
    float cost = 2.f;
    float plain = 0.f;
};

void reset_env() {
    for (const char* k : {"STRATA_INK_GGUF_COMPACT", "STRATA_INK_Q8_0_DENSE", "STRATA_INK_DRAFTER",
                          "TUNDRA_INK_PLANAR_DENSE", "TUNDRA_INK_PLANAR_CTRL", "TUNDRA_INK_LOOKUP",
                          "STRATA_INK_SPEC_BEAM", "STRATA_INK_SPEC_COST", "STRATA_INK_SPEC_PLAIN"})
        set_env(k, nullptr);
}
} // namespace

int main() {
    auto auto_for = [](int cc) { return [cc](int) { return ink_gsq_cc(cc); }; };
    auto any_sm61 = [](int cc) { return [cc](int) { return cc >= 61; }; };

    // Single-GPU sm_80 / sm_86 / sm_89 enable compact + planar + DSpark without needing keep_q8_0_dense().
    for (int cc : {80, 86, 89}) {
        reset_env();
        allow_prefold = true;
        keep_q8_0_dense() = (cc == 86);
        ampere_compact = false;
        ampere_planar = false;
        Cfg cfg;
        cfg.draft_mode = "dspark";
        cfg.bopts.dspark_path = "dspark-Inkling-2-Mini-Q8_0.gguf";
        assert(compact_policy(cfg, auto_for(cc), any_sm61(cc)));
        assert(ampere_compact);
        assert(ink_gsq_experts(true, false));
        assert(!ink_gsq_experts(false, true));
        assert(ink_gsq_experts(true, true) == (cc == 86));
        assert(strata::ink::df2_dspark_selected() && !strata::ink::df2_requested());
        ampere_planar = true;
        assert(ink_planar_dense_mode() == 2);
        assert(ink_planar_ctrl_on());

        Spec sp;
        assert(strata::ink::lookup::configure(sp, cfg.bopts, ampere_planar));
        assert(sp.beam == 1 && sp.cost == 18.f && sp.plain == 1.f);
    }

    // sm_89 with --draft auto and explicit --dspark also selects DSpark; --draft dflash2 does not.
    {
        reset_env();
        allow_prefold = true;
        keep_q8_0_dense() = false;
        Cfg cfg;
        cfg.draft_mode = "auto";
        cfg.bopts.dspark_path = "dspark.gguf";
        assert(compact_policy(cfg, auto_for(89), any_sm61(89)));
        assert(std::getenv("STRATA_INK_DRAFTER") && std::string(std::getenv("STRATA_INK_DRAFTER")) == "dspark");

        reset_env();
        cfg.draft_mode = "dflash2";
        assert(compact_policy(cfg, auto_for(89), any_sm61(89)));
        assert(!std::getenv("STRATA_INK_DRAFTER"));
    }

    // Selecting a mode does not imply any weights are present. An explicit veto wins.
    {
        reset_env();
        allow_prefold = true;
        Cfg cfg;
        cfg.draft_mode = "dspark";
        assert(compact_policy(cfg, auto_for(89), any_sm61(89)));
        assert(strata::ink::df2_dspark_selected());
        set_env("STRATA_INK_DRAFTER", "off");
        cfg.bopts.dspark_path = "dspark.gguf";
        assert(compact_policy(cfg, auto_for(89), any_sm61(89)));
        assert(!strata::ink::df2_dspark_selected() && !strata::ink::df2_requested());
        reset_env();
        cfg.draft_mode = "off";
        assert(compact_policy(cfg, auto_for(89), any_sm61(89)));
        assert(!std::getenv("STRATA_INK_DRAFTER"));
    }

    // Non-Ampere/Ada GPUs (sm_75, sm_120) stay off automatic compact, while explicit --draft dspark still selects DSpark.
    for (int cc : {75, 120}) {
        reset_env();
        allow_prefold = true;
        keep_q8_0_dense() = false;
        Cfg cfg;
        cfg.draft_mode = "auto";
        cfg.bopts.dspark_path = "dspark.gguf";
        assert(!compact_policy(cfg, auto_for(cc), any_sm61(cc)));
        assert(!ampere_compact);
        assert(!std::getenv("STRATA_INK_DRAFTER"));

        cfg.draft_mode = "dspark";
        assert(!compact_policy(cfg, auto_for(cc), any_sm61(cc)));
        assert(std::getenv("STRATA_INK_DRAFTER") && std::string(std::getenv("STRATA_INK_DRAFTER")) == "dspark");
    }

    // Explicit env overrides: COMPACT=0 disables compact while --draft dspark keeps DSpark; Q8_0_DENSE=0 disables auto compact.
    {
        reset_env();
        allow_prefold = true;
        set_env("STRATA_INK_GGUF_COMPACT", "0");
        Cfg cfg;
        cfg.draft_mode = "dspark";
        cfg.bopts.dspark_path = "dspark.gguf";
        assert(!compact_policy(cfg, auto_for(89), any_sm61(89)));
        assert(std::getenv("STRATA_INK_DRAFTER") && std::string(std::getenv("STRATA_INK_DRAFTER")) == "dspark");

        reset_env();
        set_env("STRATA_INK_Q8_0_DENSE", "0");
        cfg.draft_mode = "auto";
        assert(!compact_policy(cfg, auto_for(86), any_sm61(86)));
        assert(!ampere_compact);
        assert(!std::getenv("STRATA_INK_DRAFTER"));

        reset_env();
        set_env("STRATA_INK_GGUF_COMPACT", "1");
        assert(compact_policy(cfg, auto_for(75), any_sm61(75)));
        assert(!ampere_compact);
    }

    // Multi-GPU (allow_prefold=false) never compacts; explicit STRATA_INK_DRAFTER wins.
    {
        reset_env();
        allow_prefold = false;
        set_env("STRATA_INK_DRAFTER", "dflash2");
        Cfg cfg;
        cfg.draft_mode = "dspark";
        cfg.bopts.dspark_path = "dspark.gguf";
        assert(!compact_policy(cfg, auto_for(89), any_sm61(89)));
        assert(!ampere_compact);
        assert(std::string(std::getenv("STRATA_INK_DRAFTER")) == "dflash2");
        assert(ink_planar_dense_mode() == 0);
    }

    std::puts("PASS inkling default policy (sm80/sm86/sm89, dspark, overrides, lookup)");
    return 0;
}
