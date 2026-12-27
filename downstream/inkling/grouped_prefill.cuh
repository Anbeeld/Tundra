// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// Reuse the resident FP8 fused prefill path on the planar SM80/SM86/SM89 trunk.
// Leave tiered, multi-device and non-FP8 attention with the normal planner.
template<class Runner>
inline bool ink_q8p_prefill(Runner& r, int cc, int fmt, const InkKvVisitDesc& kv,
                            int slot, int M, int pos) {
    static const int mode = [] {
        const char* e = std::getenv("TUNDRA_INK_PLANAR_FLASH");
        return e ? std::atoi(e) : 2;
    }();
    if (!mode || (cc != 80 && cc != 86 && cc != 89) || fmt != kFmtQ8_0P || kv.kv_fmt != 1 || kv.host_cap ||
        M < 128 || r.m.all_sf4_vram || r.m.ls_active || (pos == 0 && mode == 1)) return false;
    k_ink_flash_pf_mma<<<dim3((M + 63) / 64, kInkHeads), 128, 0, r.st>>>(
        r.d_q, kv, r.d_rel_table, r.d_sinks, r.d_gate_attn, slot, pos, M, kv.is_swa, r.d_attn_out);
    return true;
}
