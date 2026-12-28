// engine/src/inkling2/ink_batch.h - Multi-Request Continuous Batching (1..64 slots), Paged SWA/Global KV (FP16/FP8) & ShortConv Pool
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ink2 {

constexpr int kMaxParallelSlots = 64;
constexpr int kKvPageTokens = 64;  // 64-token pages for on-demand SWA-1024 & Global KV allocation

enum class KvDtype : uint8_t {
    FP16     = 0, // 32 KiB/tok Global (8 visits x 4096 B: 8 kv_heads x 128 dim x K&V x 2B), 160 MiB max SWA-1024
    FP8_E4M3 = 1, // 16.5 KiB/tok Global (8 visits x 2112 B: 8 heads x 128 x 1B + 1 FP32 scale/head), 82.5 MiB max SWA-1024
    K8V8     = 2, // 16.5 KiB/tok Global (2112 B/visit on CUDA: 1 FP32 scale/head; CPU legacy per-64 FP32 scales)
    K8V4     = 3, // 12.5 KiB/tok Global (1600 B/visit on CUDA: INT8 K + signed 4-bit V, 1 FP32 scale/head)
    BF16     = 4, // 32 KiB/tok Global (8 visits x 4096 B: 16-bit bfloat16 uncompressed KV, max dynamic range)
    Q8       = 5, // 17 KiB/tok Global (2176 B/visit: 4 groups of 32/head symmetric INT8 + 4 FP16 scales/head)
    Q4       = 6, // 9 KiB/tok Global (9216 B/tok, 1152 B/visit: 2 groups of 64/head asym 4-bit + 2 (FP16 step, FP16 min)/head -> 2.25 GiB @ 256K)
};

inline const char* kv_dtype_name(KvDtype dt) noexcept {
    switch (dt) {
        case KvDtype::FP16:     return "fp16";
        case KvDtype::FP8_E4M3: return "fp8";
        case KvDtype::K8V8:     return "k8v8";
        case KvDtype::K8V4:     return "k8v4";
        case KvDtype::BF16:     return "bf16";
        case KvDtype::Q8:       return "q8";
        case KvDtype::Q4:       return "q4";
        default:                return "fp16";
    }
}

inline bool kv_dtype_is_16bit(KvDtype dt) noexcept {
    return dt == KvDtype::FP16 || dt == KvDtype::BF16;
}

// Integer quantized KV modes (K8V8/K8V4/Q8/Q4) have dedicated storage on CPU and CUDA;
// HIP, Metal, and SYCL pools currently allocate FP16/FP8 pages only and reject integer modes at init (#6681).
inline bool kv_dtype_is_int_quant(KvDtype dt) noexcept {
    return dt == KvDtype::K8V8 || dt == KvDtype::K8V4 || dt == KvDtype::Q8 || dt == KvDtype::Q4;
}

inline const char* kv_supported_formats_list() noexcept {
    return "auto, fp16 (f16), bf16, fp8 (fp8_e4m3, e4m3), q8 (int8, q8_0, i8), q4 (int4, q4_0, q4_1, i4), k8v8, k8v4";
}

struct KvTypeParseResult {
    bool ok = false;
    bool is_auto = false;
    KvDtype dtype = KvDtype::FP16;
};

inline KvTypeParseResult parse_kv_type(const char* raw) noexcept {
    KvTypeParseResult res{};
    if (!raw) return res;
    const char* s = raw;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
    const char* e = s + std::strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    const size_t len = static_cast<size_t>(e - s);
    if (len == 0 || len >= 32u) return res;
    char norm[32];
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        norm[i] = static_cast<char>(c);
    }
    norm[len] = '\0';
    auto eq = [&](const char* lit) noexcept { return std::strcmp(norm, lit) == 0; };
    if (eq("auto")) {
        res.ok = true;
        res.is_auto = true;
        return res;
    }
    if (eq("fp16") || eq("f16")) {
        res.ok = true;
        res.dtype = KvDtype::FP16;
        return res;
    }
    if (eq("bf16")) {
        res.ok = true;
        res.dtype = KvDtype::BF16;
        return res;
    }
    if (eq("fp8") || eq("fp8_e4m3") || eq("e4m3")) {
        res.ok = true;
        res.dtype = KvDtype::FP8_E4M3;
        return res;
    }
    // Note: q8/int8/q8_0/i8 map to group-32 symmetric INT8 (KvDtype::Q8, 2176 B/visit).
    // Legacy per-head INT8 remains explicitly selectable via k8v8 (2112 B/visit).
    if (eq("q8") || eq("int8") || eq("q8_0") || eq("i8")) {
        res.ok = true;
        res.dtype = KvDtype::Q8;
        return res;
    }
    // Note: q4/int4/q4_0/q4_1/i4 are CLI aliases for Inkling's group-64 asymmetric 4-bit KV
    // (KvDtype::Q4, 1152 B/visit, 9216 B/tok global; not byte-identical to GGUF q4_0/q4_1 blocks).
    if (eq("q4") || eq("int4") || eq("q4_0") || eq("q4_1") || eq("i4")) {
        res.ok = true;
        res.dtype = KvDtype::Q4;
        return res;
    }
    if (eq("k8v8")) {
        res.ok = true;
        res.dtype = KvDtype::K8V8;
        return res;
    }
    if (eq("k8v4")) {
        res.ok = true;
        res.dtype = KvDtype::K8V4;
        return res;
    }
    return res;
}

inline const char* kv_getenv_raw(const char* key) noexcept {
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
    return std::getenv(key);
#pragma warning(pop)
#else
    return std::getenv(key);
#endif
}

inline bool kv_env_non_blank(const char* val) noexcept {
    if (!val) return false;
    while (*val == ' ' || *val == '\t' || *val == '\r' || *val == '\n') ++val;
    return *val != '\0';
}

inline KvTypeParseResult resolve_kv_type_from_env(const char** env_name_out = nullptr,
                                                  const char** env_val_out = nullptr) noexcept {
    const char* name = nullptr;
    const char* val = nullptr;
#ifdef STRATA_BRAND_PREFIX
    {
        static const char kBrandKey[] = STRATA_BRAND_PREFIX "KV_TYPE";
        const char* bv = kv_getenv_raw(kBrandKey);
        if (kv_env_non_blank(bv)) {
            name = kBrandKey;
            val = bv;
        }
    }
#endif
    if (!name) {
        const char* tv = kv_getenv_raw("TUNDRA_KV_TYPE");
        if (kv_env_non_blank(tv)) {
            name = "TUNDRA_KV_TYPE";
            val = tv;
        }
    }
    if (!name) {
        const char* sv = kv_getenv_raw("STRATA_KV_TYPE");
        if (kv_env_non_blank(sv)) {
            name = "STRATA_KV_TYPE";
            val = sv;
        }
    }
    if (env_name_out) *env_name_out = name;
    if (env_val_out) *env_val_out = val;
    if (!name) {
        KvTypeParseResult def{};
        def.ok = true;
        def.is_auto = true;
        return def;
    }
    return parse_kv_type(val);
}

inline size_t kv_bytes_per_visit_pos(KvDtype dt) noexcept {
    constexpr size_t kKvDim = 8u * 128u;
    constexpr size_t kKvHeads = 8u;
    switch (dt) {
        case KvDtype::FP16:
        case KvDtype::BF16:     return kKvDim * 4u;                                       // 4096 B
        case KvDtype::FP8_E4M3:
        case KvDtype::K8V8:     return kKvDim * 2u + 2u * kKvHeads * 4u;                  // 2112 B
        case KvDtype::K8V4:     return kKvDim + (kKvDim / 2u) + 2u * kKvHeads * 4u;       // 1600 B
        case KvDtype::Q8:       return kKvDim * 2u + 2u * kKvHeads * 8u;                  // 2176 B (4x fp16 scale/head)
        case KvDtype::Q4:       return (kKvDim / 2u) * 2u + 2u * kKvHeads * 8u;           // 1152 B (2x (fp16 sc, fp16 min)/head)
        default:                return kKvDim * 4u;
    }
}

inline size_t kv_bytes_per_token_global(KvDtype dt, int n_global_visits = 8) noexcept {
    return static_cast<size_t>(std::max(1, n_global_visits)) * kv_bytes_per_visit_pos(dt);
}

// ---- Scalar FP16 / BF16 / FP8 E4M3FN conversion helpers (portable across CPU & GPU host prep) ----
inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // preserve quiet NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            uint32_t m = mant, e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            f = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// IEEE-754 binary16 round-to-nearest-even (matches CUDA __float2half_rn / x86 _cvtss_sh RN).
inline uint16_t f32_to_fp16(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp_u = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp_u == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
    }
    const int exp = static_cast<int>(exp_u) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return sign;
        const uint32_t m = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t h_mant = m >> shift;
        if (rem > half_bit || (rem == half_bit && (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t round_bias = 0x0FFFu + ((mant >> 13) & 1u);
    const uint32_t rounded = (static_cast<uint32_t>(exp) << 10) + ((mant + round_bias) >> 13);
    if (rounded >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | rounded);
}

// IEEE-style FP8 E4M3FN (max finite 448.0, zero NaN emission on clamp)
inline float fp8_e4m3_to_f32(uint8_t c) noexcept {
    static const struct Lut {
        float v[256];
        Lut() {
            for (int i = 0; i < 256; ++i) {
                int exp = (i & 0x7F) >> 3;
                int man = i & 0x07;
                float val = 0.0f;
                if ((i & 0x7F) == 0x7F) val = 0.0f;
                else if (exp == 0) val = static_cast<float>(man) * (1.0f / 512.0f);
                else val = (1.0f + static_cast<float>(man) * 0.125f) * std::ldexp(1.0f, exp - 7);
                v[i] = (i & 0x80) ? -val : val;
            }
        }
    } lut;
    return lut.v[c];
}

inline uint8_t f32_to_fp8_e4m3(float x) noexcept {
    if (!(x == x)) return 0;
    uint8_t sign = x < 0.0f ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 1.0f / 1024.0f) return sign;
    uint32_t u;
    std::memcpy(&u, &ax, 4);
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    if (exp < -6) {
        int man = static_cast<int>(std::lround(ax * 512.0f));
        if (man > 7) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | (man & 7));
    }
    int e4 = exp + 7;
    int man = static_cast<int>(((u & 0x7FFFFFu) + (1u << 19)) >> 20);
    if (man >= 8) { man = 0; ++e4; }
    if (e4 > 15 || (e4 == 15 && man >= 7)) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (e4 << 3) | (man & 7));
}

// ---- Per-Slot Memory Footprint Estimator (exact Inkling-2-Mini geometry) ----
struct SlotMemBudget {
    size_t swa_kv_bytes = 0;     // 40 SWA visits x min(max_ctx, 1024) x 2 (K+V) x 1024 x elem_bytes
    size_t global_kv_bytes = 0;  // 8 Global visits x max_ctx x 2 (K+V) x 1024 x elem_bytes
    size_t sconv_bytes = 0;      // 48 visits x 3 lags x (1024+1024+2304+2304) x 2B = 3.83 MB
    size_t dspark_bytes = 0;     // 2 SWA-1025 + 1 Global KV + f_rnn ring
    size_t total_bytes() const { return swa_kv_bytes + global_kv_bytes + sconv_bytes + dspark_bytes; }
};

inline SlotMemBudget estimate_slot_bytes(int max_ctx, KvDtype kv_dtype, bool with_dspark) {
    const size_t kv_dim = 8u * 128u;  // 1024
    const size_t swa_len = static_cast<size_t>(std::min(max_ctx, 1024));
    // Bytes per token per visit for K + V combined
    size_t kv_tok_bytes = 2u * kv_dim * 2u;  // FP16 / BF16: 4096 B
    if (kv_dtype == KvDtype::FP8_E4M3) kv_tok_bytes = 2u * kv_dim;
    else if (kv_dtype == KvDtype::K8V8) kv_tok_bytes = 2u * kv_dim + 2u * (kv_dim / 64u) * 2u;
    else if (kv_dtype == KvDtype::K8V4) kv_tok_bytes = kv_dim + (kv_dim / 2u) + (kv_dim / 64u) * 2u + (kv_dim / 64u) * 4u;
    else if (kv_dtype == KvDtype::Q8)   kv_tok_bytes = 2u * kv_dim + 2u * (kv_dim / 32u) * 2u;
    else if (kv_dtype == KvDtype::Q4)   kv_tok_bytes = kv_dim + 2u * (kv_dim / 64u) * 4u;
    SlotMemBudget b;
    b.swa_kv_bytes    = 40u * swa_len * kv_tok_bytes;
    b.global_kv_bytes = 8u * static_cast<size_t>(max_ctx) * kv_tok_bytes;
    b.sconv_bytes     = 48u * 3u * (1024u + 1024u + 2304u + 2304u) * 2u;  // 1,916,928 x 2 = 3,833,856 B (~3.83 MB)
    if (with_dspark) {
        b.dspark_bytes = (2u * std::min<size_t>(max_ctx, 1025u) + static_cast<size_t>(max_ctx)) * 2u * kv_dim * 2u
                       + static_cast<size_t>(max_ctx) * 2304u * 2u;
    }
    return b;
}

// ---- Batch scratch of B rows (the buffers a backend allocates for a step of B tokens / slots): the HIP backend's ensure_batch_scratch(B) as a formula ----
// Backends must reserve this (and the K/V of every slot they will run) BEFORE they fill the card with experts: a plan made without it ends with
// "scratch alloc: out of memory" at the first batch of 32 clients (INKOTHER, boxia, --bench --parallel 32).
struct BatchGeom {
    int hidden = 2304, n_head = 24, head_dim = 128, n_kv = 8, d_rel = 16, rel_extent = 1024, inter = 1152, n_experts = 128, top_k = 8;
};
inline size_t estimate_batch_scratch_bytes(const BatchGeom& g, int B) {
    const size_t b = static_cast<size_t>(std::max(1, B));
    const size_t D = static_cast<size_t>(g.hidden);
    const size_t q_dim = static_cast<size_t>(g.n_head) * g.head_dim;
    const size_t kv_dim = static_cast<size_t>(g.n_kv) * g.head_dim;
    const size_t r_dim = static_cast<size_t>(g.n_head) * g.d_rel;
    const size_t qkvrg = 2 * q_dim + r_dim + 2 * kv_dim;
    const size_t inter = static_cast<size_t>(g.inter);
    const size_t top_k = static_cast<size_t>(g.top_k);
    const size_t gu_cap = std::max<size_t>(b, std::min<size_t>(b * top_k, 512));
    const size_t x_bf16_k = std::max<size_t>({2 * D, q_dim, 4096});
    size_t t = 0;
    t += b * 4 * 7 + (b + 1) * 4;                              // slot ids, positions, token ids, image index, wanted index, group slot / token, group offsets
    t += std::max<size_t>(b, 1025) * x_bf16_k * 2;             // bf16 activations
    t += b * qkvrg * 4;
    t += 41 * b * D * 4;                                       // the [B, D] fp32 buffers (cur, res, inputs, mixes, messages, control, blocks, bank, taps ...)
    t += 3 * b * q_dim * 4 + 4 * b * kv_dim * 4 + b * r_dim * 4;   // q, gate, attention out / k, v raw and conv / r
    t += b * g.n_head * static_cast<size_t>(g.rel_extent) * 4 + b * g.n_head * 4;
    t += 2 * b * g.n_kv * 16;
    t += std::max<size_t>(b, 4) * g.n_head * 4 * 130 * 4;      // split-KV partials
    t += gu_cap * D * 2 + gu_cap * 2 * inter * 4 + gu_cap * D * 4 + 2 * gu_cap * 4;   // MoE per-expert scratch
    t += b * static_cast<size_t>(g.n_experts) * 4 + 2 * b * top_k * 4;
    t += b * top_k * inter * 2;
    t += (129 + 128) * 4;
    t += b * D + b * (D >> 4) * 4 + b * top_k * inter + b * top_k * (inter >> 4) * 4;   // int8 activations and scales
    t += 2 * b * top_k * 4 + b * top_k * D * 2 + b * top_k * D * 4;
    return t;
}

// Bytes of expert bodies a card may take: the card minus the runtime's reserve, the weights already in it, the K/V of every slot that will run (no
// cap: 32 clients need 32 slots) and the batch scratch, minus a margin. 0 when nothing is left (the experts then go to RAM).
inline size_t plan_expert_vram_budget(size_t card_bytes, size_t reserve_bytes, size_t resident_bytes, size_t kv_bytes_all_slots,
                                      size_t scratch_bytes, size_t margin_bytes) {
    const size_t overhead = reserve_bytes + resident_bytes + kv_bytes_all_slots + scratch_bytes + margin_bytes;
    return card_bytes > overhead ? card_bytes - overhead : 0;
}

// ---- Paged KV Cache for a single slot (on-demand 64-token page allocation -> tiny footprint for active slots!) ----
// Supports FP16, FP8_E4M3, K8V8 (per-64 INT8 K + INT8 V), and K8V4 (per-64 INT8 K + 4-bit asymmetric V)
struct SlotKvPages {
    static constexpr int kGroupSize = 64;
    KvDtype dtype = KvDtype::FP16;
    int kv_dim = 1024;
    int swa_win = 1024;
    int n_swa_visits = 40;
    int n_glob_visits = 8;
    int seq_len = 0;

    // Each page stores kKvPageTokens rows:
    //   FP16 / BF16: kv_dim * 2 B for K, kv_dim * 2 B for V (0 scales)
    //   FP8_E4M3:    kv_dim B for K, kv_dim B for V; 1 float scale/token (CPU stores 1 per token vs 8 heads on CUDA)
    //   K8V8:        kv_dim B int8 K, kv_dim B int8 V; (kv_dim/64) float scales/token (legacy CPU layout)
    //   K8V4:        kv_dim B int8 K, (kv_dim/2) B packed u4 V; (kv_dim/64) float scales for K, 2*(kv_dim/64) floats (scale, min) for V
    //   Q8:          kv_dim B int8 K, kv_dim B int8 V; (kv_dim/32) packed FP16 scales stored in (ng+1)/2 floats (2176 B/visit)
    //   Q4:          (kv_dim/2) B packed u4 K & V; (kv_dim/64) packed (FP16 step, FP16 min) pairs stored in ng floats (1152 B/visit)
    static_assert(sizeof(float) == 4, "SlotKvPages packed FP16 scale storage assumes 32-bit float");
    int max_swa_pages = 16;  // 1024 / 64 = 16
    std::vector<std::vector<uint8_t>> swa_k_pages;  // [n_swa_visits * max_swa_pages]
    std::vector<std::vector<uint8_t>> swa_v_pages;
    std::vector<std::vector<float>>   swa_k_scales;
    std::vector<std::vector<float>>   swa_v_scales;

    // Global pages: [n_glob_visits][num_alloc_pages] grown on demand!
    std::vector<std::vector<std::vector<uint8_t>>> glob_k_pages;
    std::vector<std::vector<std::vector<uint8_t>>> glob_v_pages;
    std::vector<std::vector<std::vector<float>>>   glob_k_scales;
    std::vector<std::vector<std::vector<float>>>   glob_v_scales;

    void init(int n_swa, int n_glob, int kv_d, int swa_w, KvDtype dt) {
        dtype = dt;
        kv_dim = kv_d;
        swa_win = swa_w;
        n_swa_visits = n_swa;
        n_glob_visits = n_glob;
        max_swa_pages = (swa_w + kKvPageTokens - 1) / kKvPageTokens;
        swa_k_pages.assign(static_cast<size_t>(n_swa) * max_swa_pages, {});
        swa_v_pages.assign(static_cast<size_t>(n_swa) * max_swa_pages, {});
        swa_k_scales.assign(static_cast<size_t>(n_swa) * max_swa_pages, {});
        swa_v_scales.assign(static_cast<size_t>(n_swa) * max_swa_pages, {});
        glob_k_pages.assign(n_glob, {});
        glob_v_pages.assign(n_glob, {});
        glob_k_scales.assign(n_glob, {});
        glob_v_scales.assign(n_glob, {});
        seq_len = 0;
    }

    void reset() { seq_len = 0; }

    int int_group_size() const noexcept {
        return (dtype == KvDtype::Q8) ? 32 : kGroupSize;
    }

    size_t k_row_bytes() const noexcept {
        if (kv_dtype_is_16bit(dtype)) return static_cast<size_t>(kv_dim) * 2u;
        if (dtype == KvDtype::Q4) return static_cast<size_t>(kv_dim) / 2u;
        return static_cast<size_t>(kv_dim);
    }
    size_t v_row_bytes() const noexcept {
        if (kv_dtype_is_16bit(dtype)) return static_cast<size_t>(kv_dim) * 2u;
        if (dtype == KvDtype::K8V4 || dtype == KvDtype::Q4) return static_cast<size_t>(kv_dim) / 2u;
        return static_cast<size_t>(kv_dim);
    }
    size_t k_scales_per_tok() const noexcept {
        if (kv_dtype_is_16bit(dtype)) return 0u;
        if (dtype == KvDtype::FP8_E4M3) return 1u;
        const int gs = int_group_size();
        const size_t ng = static_cast<size_t>((kv_dim + gs - 1) / gs);
        if (dtype == KvDtype::Q8) return (ng + 1u) / 2u;  // packed uint16_t FP16 scales
        if (dtype == KvDtype::Q4) return ng;              // packed (uint16_t step, uint16_t min) per group
        return ng;
    }
    size_t v_scales_per_tok() const noexcept {
        if (kv_dtype_is_16bit(dtype)) return 0u;
        if (dtype == KvDtype::FP8_E4M3) return 1u;
        const int gs = int_group_size();
        const size_t ng = static_cast<size_t>((kv_dim + gs - 1) / gs);
        if (dtype == KvDtype::Q8) return (ng + 1u) / 2u;
        if (dtype == KvDtype::Q4) return ng;
        return (dtype == KvDtype::K8V4) ? (2u * ng) : ng;
    }
    // Exact CPU allocated bytes per visit-position (data + scale vectors)
    size_t allocated_bytes_per_visit_pos() const noexcept {
        return k_row_bytes() + v_row_bytes() + (k_scales_per_tok() + v_scales_per_tok()) * sizeof(float);
    }

    static void store_packed_u16(float* base, size_t u16_index, uint16_t v) noexcept {
        uint8_t* p = reinterpret_cast<uint8_t*>(base) + u16_index * sizeof(uint16_t);
        std::memcpy(p, &v, sizeof(uint16_t));
    }
    static uint16_t load_packed_u16(const float* base, size_t u16_index) noexcept {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(base) + u16_index * sizeof(uint16_t);
        uint16_t v = 0;
        std::memcpy(&v, p, sizeof(uint16_t));
        return v;
    }

    // Group-64 asymmetric 4-bit KV (KvDtype::Q4): matches CUDA ink_kv_store_128_fmt<6>.
    // Scales and mins are stored as packed FP16 pairs (1152 B/visit for kv_dim=1024).
    // Policy on non-finite values: NaN is ignored in min/max and quantized to 0; +/-Inf clamps to +/-65504 step and 15/0.
    void write_q4_vec(uint8_t* page, float* scales, int slot_in_page, const float* src) const noexcept {
        const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
        float* sc_row = scales + static_cast<size_t>(slot_in_page) * static_cast<size_t>(ng);
        uint8_t* dst = page + static_cast<size_t>(slot_in_page) * (kv_dim / 2);
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * kGroupSize;
            const int i1 = std::min(kv_dim, i0 + kGroupSize);
            float vmin = 0.0f, vmax = 0.0f;
            bool has_val = false;
            for (int i = i0; i < i1; ++i) {
                const float x = src[i];
                if (std::isnan(x)) continue;
                if (!has_val) { vmin = vmax = x; has_val = true; }
                else {
                    if (x < vmin) vmin = x;
                    if (x > vmax) vmax = x;
                }
            }
            const uint16_t mn_h = f32_to_fp16(std::clamp(vmin, -65504.0f, 65504.0f));
            const float mn = fp16_to_f32(mn_h);
            const float span = (vmax > mn) ? (vmax - mn) : 0.0f;
            const float raw_sc = std::isinf(span) ? 65504.0f : std::min(span * (1.0f / 15.0f), 65504.0f);
            const uint16_t sc_h = f32_to_fp16(raw_sc);
            const float sc = fp16_to_f32(sc_h);
            store_packed_u16(sc_row, static_cast<size_t>(2 * g + 0), sc_h);
            store_packed_u16(sc_row, static_cast<size_t>(2 * g + 1), mn_h);
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            auto quant = [&](float x) noexcept -> int {
                float qf;
                if (std::isnan(x)) qf = 0.0f;
                else if (std::isinf(x)) qf = (x > 0.0f) ? 15.0f : 0.0f;
                else qf = std::clamp((x - mn) * inv, 0.0f, 15.0f);
                return static_cast<int>(std::nearbyintf(qf));
            };
            for (int i = i0; i < i1; i += 2) {
                const int q0 = quant(src[i]);
                const int q1 = (i + 1 < i1) ? quant(src[i + 1]) : 0;
                dst[i / 2] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }

    void read_q4_vec(const uint8_t* page, const float* scales, int slot_in_page, float* dst) const noexcept {
        const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
        const float* sc_row = scales + static_cast<size_t>(slot_in_page) * static_cast<size_t>(ng);
        const uint8_t* src = page + static_cast<size_t>(slot_in_page) * (kv_dim / 2);
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * kGroupSize;
            const int i1 = std::min(kv_dim, i0 + kGroupSize);
            const float sc = fp16_to_f32(load_packed_u16(sc_row, static_cast<size_t>(2 * g + 0)));
            const float mn = fp16_to_f32(load_packed_u16(sc_row, static_cast<size_t>(2 * g + 1)));
            for (int i = i0; i < i1; i += 2) {
                const uint8_t b = src[i / 2];
                dst[i] = static_cast<float>(b & 0x0Fu) * sc + mn;
                if (i + 1 < i1) dst[i + 1] = static_cast<float>((b >> 4) & 0x0Fu) * sc + mn;
            }
        }
    }

    // Group-32 symmetric INT8 KV (KvDtype::Q8): matches CUDA ink_kv_store_128_fmt<5>.
    // Scales are stored as packed FP16 values (2176 B/visit for kv_dim=1024).
    // Policy on non-finite values: NaN is ignored in amax and quantized to 0; +/-Inf clamps step to 65504 and value to +/-127.
    void write_q8_vec(uint8_t* page, float* scales, int slot_in_page, const float* src) const noexcept {
        constexpr int gs = 32;
        const int ng = (kv_dim + gs - 1) / gs;
        const size_t sc_stride = static_cast<size_t>((ng + 1) / 2);
        float* sc_row = scales + static_cast<size_t>(slot_in_page) * sc_stride;
        int8_t* dst = reinterpret_cast<int8_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * gs;
            const int i1 = std::min(kv_dim, i0 + gs);
            float amax = 0.0f;
            for (int i = i0; i < i1; ++i) {
                const float x = src[i];
                if (std::isnan(x)) continue;
                const float ax = std::fabs(x);
                if (ax > amax) amax = ax;
            }
            const float raw_sc = std::min(amax * (1.0f / 127.0f), 65504.0f);
            const uint16_t sc_h = f32_to_fp16(raw_sc);
            const float sc = fp16_to_f32(sc_h);
            store_packed_u16(sc_row, static_cast<size_t>(g), sc_h);
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int i = i0; i < i1; ++i) {
                const float x = src[i];
                float qf;
                if (std::isnan(x)) qf = 0.0f;
                else if (std::isinf(x)) qf = (x > 0.0f) ? 127.0f : -127.0f;
                else qf = std::clamp(x * inv, -127.0f, 127.0f);
                dst[i] = static_cast<int8_t>(static_cast<int>(std::nearbyintf(qf)));
            }
        }
    }

    void read_q8_vec(const uint8_t* page, const float* scales, int slot_in_page, float* dst) const noexcept {
        constexpr int gs = 32;
        const int ng = (kv_dim + gs - 1) / gs;
        const size_t sc_stride = static_cast<size_t>((ng + 1) / 2);
        const float* sc_row = scales + static_cast<size_t>(slot_in_page) * sc_stride;
        const int8_t* src = reinterpret_cast<const int8_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * gs;
            const int i1 = std::min(kv_dim, i0 + gs);
            const float sc = fp16_to_f32(load_packed_u16(sc_row, static_cast<size_t>(g)));
            for (int i = i0; i < i1; ++i) dst[i] = static_cast<float>(src[i]) * sc;
        }
    }

    // Legacy K8V4 V path (preserved formula: span = vmax - vmin from unrounded vmin, with float-domain clamping).
    void write_k8v4_v_vec(uint8_t* page, float* scales, int slot_in_page, const float* src) const noexcept {
        const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
        float* sc_row = scales + static_cast<size_t>(slot_in_page) * (2u * ng);
        uint8_t* dst = page + static_cast<size_t>(slot_in_page) * (kv_dim / 2);
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * kGroupSize;
            const int i1 = std::min(kv_dim, i0 + kGroupSize);
            float vmin = 0.0f, vmax = 0.0f;
            bool has_val = false;
            for (int i = i0; i < i1; ++i) {
                const float x = src[i];
                if (std::isnan(x)) continue;
                if (!has_val) { vmin = vmax = x; has_val = true; }
                else {
                    if (x < vmin) vmin = x;
                    if (x > vmax) vmax = x;
                }
            }
            const float span = vmax - vmin;
            const float raw_sc = std::isinf(span) ? 65504.0f : std::min(std::max(span, 0.0f) / 15.0f, 65504.0f);
            const float sc = fp16_to_f32(f32_to_fp16(raw_sc));
            const float mn = fp16_to_f32(f32_to_fp16(std::clamp(vmin, -65504.0f, 65504.0f)));
            sc_row[2 * g + 0] = sc;
            sc_row[2 * g + 1] = mn;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            auto quant = [&](float x) noexcept -> int {
                float qf;
                if (std::isnan(x)) qf = 0.0f;
                else if (std::isinf(x)) qf = (x > 0.0f) ? 15.0f : 0.0f;
                else qf = std::clamp((x - mn) * inv, 0.0f, 15.0f);
                return static_cast<int>(std::nearbyintf(qf));
            };
            for (int i = i0; i < i1; i += 2) {
                const int q0 = quant(src[i]);
                const int q1 = (i + 1 < i1) ? quant(src[i + 1]) : 0;
                dst[i / 2] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }

    void read_k8v4_v_vec(const uint8_t* page, const float* scales, int slot_in_page, float* dst) const noexcept {
        const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
        const float* sc_row = scales + static_cast<size_t>(slot_in_page) * (2u * ng);
        const uint8_t* src = page + static_cast<size_t>(slot_in_page) * (kv_dim / 2);
        for (int g = 0; g < ng; ++g) {
            const int i0 = g * kGroupSize;
            const int i1 = std::min(kv_dim, i0 + kGroupSize);
            const float sc = sc_row[2 * g + 0];
            const float mn = sc_row[2 * g + 1];
            for (int i = i0; i < i1; i += 2) {
                const uint8_t b = src[i / 2];
                dst[i] = static_cast<float>(b & 0x0Fu) * sc + mn;
                if (i + 1 < i1) dst[i + 1] = static_cast<float>((b >> 4) & 0x0Fu) * sc + mn;
            }
        }
    }

    void write_k_vec(uint8_t* page, float* scales, int slot_in_page, const float* src) const noexcept {
        if (dtype == KvDtype::FP16) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = f32_to_fp16(src[i]);
        } else if (dtype == KvDtype::BF16) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = f32_to_bf16(src[i]);
        } else if (dtype == KvDtype::FP8_E4M3) {
            float amax = 0.0f;
            for (int i = 0; i < kv_dim; ++i) {
                if (!std::isnan(src[i])) amax = std::max(amax, std::fabs(src[i]));
            }
            const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
            const float inv = 1.0f / sc;
            scales[slot_in_page] = sc;
            uint8_t* dst = page + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = f32_to_fp8_e4m3(src[i] * inv);
        } else if (dtype == KvDtype::Q4) {
            write_q4_vec(page, scales, slot_in_page, src);
        } else if (dtype == KvDtype::Q8) {
            write_q8_vec(page, scales, slot_in_page, src);
        } else {
            // Legacy K8V8 and K8V4 (K): per-64 symmetric INT8 with FP16-rounded scale
            const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
            float* sc_row = scales + static_cast<size_t>(slot_in_page) * ng;
            int8_t* dst = reinterpret_cast<int8_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int g = 0; g < ng; ++g) {
                const int i0 = g * kGroupSize;
                const int i1 = std::min(kv_dim, i0 + kGroupSize);
                float amax = 0.0f;
                for (int i = i0; i < i1; ++i) {
                    if (!std::isnan(src[i])) amax = std::max(amax, std::fabs(src[i]));
                }
                const float sc = fp16_to_f32(f32_to_fp16(std::min(amax / 127.0f, 65504.0f)));
                sc_row[g] = sc;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (int i = i0; i < i1; ++i) {
                    const float x = src[i];
                    float qf;
                    if (std::isnan(x)) qf = 0.0f;
                    else if (std::isinf(x)) qf = (x > 0.0f) ? 127.0f : -127.0f;
                    else qf = std::clamp(x * inv, -127.0f, 127.0f);
                    dst[i] = static_cast<int8_t>(static_cast<int>(std::nearbyintf(qf)));
                }
            }
        }
    }

    void write_v_vec(uint8_t* page, float* scales, int slot_in_page, const float* src) const noexcept {
        if (dtype == KvDtype::Q4) {
            write_q4_vec(page, scales, slot_in_page, src);
            return;
        }
        if (dtype == KvDtype::K8V4) {
            write_k8v4_v_vec(page, scales, slot_in_page, src);
            return;
        }
        write_k_vec(page, scales, slot_in_page, src);
    }

    void read_k_vec(const uint8_t* page, const float* scales, int slot_in_page, float* dst) const noexcept {
        if (dtype == KvDtype::FP16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = fp16_to_f32(src[i]);
        } else if (dtype == KvDtype::BF16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = bf16_to_f32(src[i]);
        } else if (dtype == KvDtype::FP8_E4M3) {
            const float sc = scales[slot_in_page];
            const uint8_t* src = page + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) dst[i] = fp8_e4m3_to_f32(src[i]) * sc;
        } else if (dtype == KvDtype::Q4) {
            read_q4_vec(page, scales, slot_in_page, dst);
        } else if (dtype == KvDtype::Q8) {
            read_q8_vec(page, scales, slot_in_page, dst);
        } else {
            const int ng = (kv_dim + kGroupSize - 1) / kGroupSize;
            const float* sc_row = scales + static_cast<size_t>(slot_in_page) * ng;
            const int8_t* src = reinterpret_cast<const int8_t*>(page) + static_cast<size_t>(slot_in_page) * kv_dim;
            for (int g = 0; g < ng; ++g) {
                const int i0 = g * kGroupSize;
                const int i1 = std::min(kv_dim, i0 + kGroupSize);
                const float sc = sc_row[g];
                for (int i = i0; i < i1; ++i) dst[i] = static_cast<float>(src[i]) * sc;
            }
        }
    }

    void read_v_vec(const uint8_t* page, const float* scales, int slot_in_page, float* dst) const noexcept {
        if (dtype == KvDtype::Q4) {
            read_q4_vec(page, scales, slot_in_page, dst);
            return;
        }
        if (dtype == KvDtype::K8V4) {
            read_k8v4_v_vec(page, scales, slot_in_page, dst);
            return;
        }
        read_k_vec(page, scales, slot_in_page, dst);
    }

    void store_swa(int swa_slot, int pos, const float* k, const float* v) {
        const int rpos = pos % swa_win;
        const int p_idx = swa_slot * max_swa_pages + (rpos / kKvPageTokens);
        const int off = rpos % kKvPageTokens;
        if (swa_k_pages[p_idx].empty()) {
            swa_k_pages[p_idx].resize(static_cast<size_t>(kKvPageTokens) * k_row_bytes());
            swa_v_pages[p_idx].resize(static_cast<size_t>(kKvPageTokens) * v_row_bytes());
            if (k_scales_per_tok() > 0) swa_k_scales[p_idx].assign(static_cast<size_t>(kKvPageTokens) * k_scales_per_tok(), 1.0f);
            if (v_scales_per_tok() > 0) swa_v_scales[p_idx].assign(static_cast<size_t>(kKvPageTokens) * v_scales_per_tok(), 1.0f);
        }
        write_k_vec(swa_k_pages[p_idx].data(), swa_k_scales[p_idx].empty() ? nullptr : swa_k_scales[p_idx].data(), off, k);
        write_v_vec(swa_v_pages[p_idx].data(), swa_v_scales[p_idx].empty() ? nullptr : swa_v_scales[p_idx].data(), off, v);
    }

    void load_swa(int swa_slot, int pos, float* k, float* v) const {
        const int rpos = pos % swa_win;
        const int p_idx = swa_slot * max_swa_pages + (rpos / kKvPageTokens);
        const int off = rpos % kKvPageTokens;
        read_k_vec(swa_k_pages[p_idx].data(), swa_k_scales[p_idx].empty() ? nullptr : swa_k_scales[p_idx].data(), off, k);
        read_v_vec(swa_v_pages[p_idx].data(), swa_v_scales[p_idx].empty() ? nullptr : swa_v_scales[p_idx].data(), off, v);
    }

    void store_global(int glob_slot, int pos, const float* k, const float* v) {
        const size_t pg = static_cast<size_t>(pos / kKvPageTokens);
        const int off = pos % kKvPageTokens;
        if (pg >= glob_k_pages[glob_slot].size()) {
            glob_k_pages[glob_slot].resize(pg + 1);
            glob_v_pages[glob_slot].resize(pg + 1);
            if (k_scales_per_tok() > 0) glob_k_scales[glob_slot].resize(pg + 1);
            if (v_scales_per_tok() > 0) glob_v_scales[glob_slot].resize(pg + 1);
        }
        if (glob_k_pages[glob_slot][pg].empty()) {
            glob_k_pages[glob_slot][pg].resize(static_cast<size_t>(kKvPageTokens) * k_row_bytes());
            glob_v_pages[glob_slot][pg].resize(static_cast<size_t>(kKvPageTokens) * v_row_bytes());
            if (k_scales_per_tok() > 0) glob_k_scales[glob_slot][pg].assign(static_cast<size_t>(kKvPageTokens) * k_scales_per_tok(), 1.0f);
            if (v_scales_per_tok() > 0) glob_v_scales[glob_slot][pg].assign(static_cast<size_t>(kKvPageTokens) * v_scales_per_tok(), 1.0f);
        }
        write_k_vec(glob_k_pages[glob_slot][pg].data(),
                    k_scales_per_tok() > 0 ? glob_k_scales[glob_slot][pg].data() : nullptr, off, k);
        write_v_vec(glob_v_pages[glob_slot][pg].data(),
                    v_scales_per_tok() > 0 ? glob_v_scales[glob_slot][pg].data() : nullptr, off, v);
    }

    void load_global(int glob_slot, int pos, float* k, float* v) const {
        const size_t pg = static_cast<size_t>(pos / kKvPageTokens);
        const int off = pos % kKvPageTokens;
        read_k_vec(glob_k_pages[glob_slot][pg].data(),
                   k_scales_per_tok() > 0 ? glob_k_scales[glob_slot][pg].data() : nullptr, off, k);
        read_v_vec(glob_v_pages[glob_slot][pg].data(),
                   v_scales_per_tok() > 0 ? glob_v_scales[glob_slot][pg].data() : nullptr, off, v);
    }
};

// ---- Compact 48-Visit 3-Lag ShortConv State Pool (3.83 MB/slot in BF16 -> 245 MB for all 64 slots!) ----
struct SlotShortConvState {
    int n_visits = 48;
    int kv_dim = 1024;
    int hidden = 2304;
    // Per visit: k[3, kv_dim], v[3, kv_dim], attn[3, hidden], mlp[3, hidden] stored in BF16 (compact!)
    // Snapshot ring for speculative rollback (up to 16 tokens)
    std::vector<uint16_t> k_hist;     // [n_visits * 3 * kv_dim]
    std::vector<uint16_t> v_hist;     // [n_visits * 3 * kv_dim]
    std::vector<uint16_t> attn_hist;  // [n_visits * 3 * hidden]
    std::vector<uint16_t> mlp_hist;   // [n_visits * 3 * hidden]

    void init(int nv, int kvd, int hid) {
        n_visits = nv;
        kv_dim = kvd;
        hidden = hid;
        k_hist.assign(static_cast<size_t>(nv) * 3 * kvd, 0);
        v_hist.assign(static_cast<size_t>(nv) * 3 * kvd, 0);
        attn_hist.assign(static_cast<size_t>(nv) * 3 * hid, 0);
        mlp_hist.assign(static_cast<size_t>(nv) * 3 * hid, 0);
    }

    void reset() {
        std::fill(k_hist.begin(), k_hist.end(), uint16_t(0));
        std::fill(v_hist.begin(), v_hist.end(), uint16_t(0));
        std::fill(attn_hist.begin(), attn_hist.end(), uint16_t(0));
        std::fill(mlp_hist.begin(), mlp_hist.end(), uint16_t(0));
    }

    size_t bytes() const noexcept {
        return (k_hist.size() + v_hist.size() + attn_hist.size() + mlp_hist.size()) * sizeof(uint16_t);
    }

    // Read 3 lags [3, C] into fp32 scratch, run step, write back BF16
    static void load_3lag(const uint16_t* src, float* dst, int C) noexcept {
        for (int i = 0; i < 3 * C; ++i) dst[i] = bf16_to_f32(src[i]);
    }
    static void store_3lag(const float* src, uint16_t* dst, int C) noexcept {
        for (int i = 0; i < 3 * C; ++i) dst[i] = f32_to_bf16(src[i]);
    }
};

// ---- Batched Step Descriptor (coalesces 1..64 active requests + chunked prefill + DSpark verify into one 48-visit pass!) ----
struct StepBatch {
    int n_tokens = 0;
    std::vector<int32_t> slot_ids;    // [n_tokens] slot index in [0..63]
    std::vector<int32_t> pos;         // [n_tokens] sequence position in slot
    std::vector<int32_t> token_ids;   // [n_tokens] input token id (ignored if img_embed_idx[i] >= 0)
    std::vector<int32_t> img_embed_idx; // [n_tokens] -1 for text token, else row index in img_embeds
    const float* img_embeds = nullptr;  // [n_img_rows, hidden] (bypasses embed_norm!)
    std::vector<uint8_t> want_logits; // [n_tokens] 1 if logits row should be written to logits_out
    bool capture_taps = false;        // 1 to capture DSpark taps [5, 23, 41, 48] into slot state
    // 1 when a wanted row belongs to a request that samples (temperature > 0, with top-k / top-p / min-p): its candidates must come from
    // the exact full-vocabulary logits. A backend with an approximate screen (HIP R9700 FAST: Q4 unembed screen) uses the screen only
    // for greedy rows (temperature 0) and for drafting. Set by the serve loop; every other backend ignores it.
    bool sampled_rows = false;

    void clear() {
        n_tokens = 0;
        slot_ids.clear();
        pos.clear();
        token_ids.clear();
        img_embed_idx.clear();
        want_logits.clear();
        img_embeds = nullptr;
        capture_taps = false;
        sampled_rows = false;
    }

    void push(int32_t slot, int32_t position, int32_t tok, bool logits, int32_t img_idx = -1) {
        slot_ids.push_back(slot);
        pos.push_back(position);
        token_ids.push_back(tok);
        img_embed_idx.push_back(img_idx);
        want_logits.push_back(logits ? 1 : 0);
        ++n_tokens;
    }

    int count_logits() const noexcept {
        int n = 0;
        for (uint8_t w : want_logits) n += (w != 0);
        return n;
    }
};

struct TapCapture {
    // Optional host capture of [4, n_tokens, hidden] for visits [5, 23, 41, 48]
    std::vector<float> taps[4];
};

}  // namespace ink2
