// MIT License
// Copyright (c) 2026 alesha-pro
#pragma once

#include "prefill_iq_tc.cuh"

// v0.2.43 repacked IQ1_M layers to SF4. Preserve that arithmetic only
// when explicitly comparing to the original release. Native IQ1_M is the default.
inline bool ink_native_pair(unsigned gu, unsigned dn) {
    if (gu == 29) {
        const char* stock = std::getenv("SHUNTMOD_INK_STOCK_IQ1_M");
        if (stock && std::strcmp(stock, "1") == 0) return false;
    }
    return ink_gguf_has_gpu_kernel(gu) && ink_gguf_has_gpu_kernel(dn);
}

// Called after Q8 activation packing. The loader checks the pair on every expert.
// Unknown, heterogeneous or masked formats stay on the general dispatch.
inline bool gsq_prefill(cudaStream_t st, const InkLayerMoeInfo& info, const uint8_t* base,
                        const InkExpertDev* ex, InkMoeWorkspace& ws, const float* x,
                        int pairs, int groups, int tg) {
    if (info.gguf_dn_t != 20 && info.gguf_dn_t != 42) return false;
    const dim3 gu(kInkInter / 64, groups), dn(kInkHidden / 64, groups);
    auto gate = [&](auto type) {
        launch_iq_tc<true, decltype(type)::value>(gu, st, tg, base, ex, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
    };
    switch (info.gguf_gu_t) {
        case 16: gate(std::integral_constant<int, 16>{}); break;
        case 17: gate(std::integral_constant<int, 17>{}); break;
        case 18: gate(std::integral_constant<int, 18>{}); break;
        case 19: gate(std::integral_constant<int, 19>{}); break;
        case 21: gate(std::integral_constant<int, 21>{}); break;
        case 22: gate(std::integral_constant<int, 22>{}); break;
        case 29:
            // Keep IQ1_M packet scales and the exact lane-wise reduction.
            k_ink_moe_gu_gguf_dp4a<4, 29><<<dim3(kInkInter / 4, groups), 128, 0, st>>>(
                base, ex, ws.tb, ws.xq_g32, x, ws.h_f32, 0);
            break;
        default: return false;
    }
    ink_moe_mark(4);
    const int blocks = pairs * (kInkInter / 32);
    k_ink_quant_q8_1_g32<<<(blocks + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_g32, pairs, kInkInter);
    if (info.gguf_dn_t == 20)
        launch_iq_tc<false, 20>(dn, st, tg, base, ex, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
    else
        launch_iq_tc<false, 42>(dn, st, tg, base, ex, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
    ink_moe_mark(5);
    return true;
}
