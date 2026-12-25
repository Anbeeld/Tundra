void read_loop_config(const JsonVal& jroot, LoopAdapter& cfg, bool& per_pass_cond) {
    auto get_int = [&](const JsonVal& obj, const char* k, int& dst) {
        auto it = obj.obj.find(k);
        if (it != obj.obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
    };
    auto get_flt = [&](const JsonVal& obj, const char* k, float& dst) {
        auto it = obj.obj.find(k);
        if (it != obj.obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
    };
    auto get_bool = [&](const JsonVal& obj, const char* k, bool& dst) {
        auto it = obj.obj.find(k);
        if (it != obj.obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
    };
    auto get_str = [&](const JsonVal& obj, const char* k, std::string& dst) {
        auto it = obj.obj.find(k);
        if (it != obj.obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
    };
    get_int(jroot, "core_start", cfg.core_start);
    get_int(jroot, "core_end", cfg.core_end);
    get_int(jroot, "coda_lora_layers", cfg.coda_lora_layers);
    get_int(jroot, "t_max", cfg.t_max);
    get_int(jroot, "T_max", cfg.t_max);
    get_flt(jroot, "lora_alpha", cfg.lora_alpha);
    get_bool(jroot, "per_pass_conditioning", per_pass_cond);
    get_str(jroot, "mode", cfg.mode);
    // alesha-v3 sidecars put training metadata under "loop_config".
    auto it_lc = jroot.obj.find("loop_config");
    if (it_lc != jroot.obj.end() && it_lc->second.type == JsonVal::kObj) {
        const JsonVal& lc = it_lc->second;
        std::string mode;
        get_str(lc, "s_hat_mode", mode);
        get_bool(lc, "delta_rms_match", cfg.delta_rms);
        if (mode != "rms_match" && !cfg.delta_rms) return;
        get_int(lc, "core_start", cfg.core_start);
        get_int(lc, "core_end", cfg.core_end);
        get_int(lc, "coda_lora_layers", cfg.coda_lora_layers);
        get_int(lc, "t_max", cfg.t_max);
        get_int(lc, "max_trained_passes", cfg.t_max);
        get_flt(lc, "lora_alpha", cfg.lora_alpha);
        get_bool(lc, "per_pass_conditioning", per_pass_cond);
        get_str(lc, "mode", cfg.mode);
        cfg.s_hat_rms = mode == "rms_match";
    }
}
