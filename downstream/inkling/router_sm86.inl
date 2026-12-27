// MIT License, Copyright (c) 2026 alesha-pro
// Fast path inside the router warp. Float keys are monotone unsigned
// integers, with signed zero canonicalized. Reduce the ID independently
// so even an exact tie in different groups selects the lowest expert.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
if (!ta.on && !ta.cnt && !ta.cold_only && !ta.mode_fb) {
    constexpr unsigned mask = 0xffffffffu;
    unsigned key[4];
#pragma unroll
    for (int j=0; j<4; ++j) {
        const unsigned u = sc[j] == 0.f ? 0u : __float_as_uint(sc[j]);
        key[j] = sc[j] > -1.e30f ? (u ^ (u >> 31 ? mask : 0x80000000u)) : 0u;
    }
    int mine = 0;
    float prob = 0;
#pragma unroll
    for (int k=0; k<kInkTopK; ++k) {
        const unsigned winner = __reduce_max_sync(mask, max(max(key[0], key[1]), max(key[2], key[3])));
        if (!winner) break; // non-finite inputs: use the original fallback
        int candidate = kInkExperts;
        float p = 0;
#pragma unroll
        for (int j=3; j>=0; --j) {
            if (key[j] == winner) { candidate = id[j]; p = pr[j]; }
        }
        const int expert = __reduce_min_sync(mask, candidate);
        const float weight = __shfl_sync(mask, p, expert & 31);
        psum += weight;
        if (lane == k) { mine = expert; prob = weight; }
#pragma unroll
        for (int j=0; j<4; ++j) if (id[j] == expert) key[j] = 0;
        if (k+1 == kInkTopK) {
            if (lane < kInkTopK) {
                topk_idx[(size_t)tok * kInkTopK + lane] = mine;
                topk_w[(size_t)tok * kInkTopK + lane] = prob * (route_scale / (psum + 1.e-20f));
            }
            return;
        }
    }
    psum = 0;
}
#endif
