// MIT License
// Copyright (c) 2026 alesha-pro
// Planar Q8_0 (fmt 106) dense attention + unembed repacker and Q8_ROW controller helper for GGUF loading.
// Layout: int8 q[N * K] (256B-aligned start) followed by uint16 fp16 d[N * (K / 32)].
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

inline constexpr int kFmtQ8_0P_Load = 106;

// The front end has already checked single-device support. Only opt in
// automatically for an SM80/SM86/SM89 GSQ trunk; never compact unrelated GGUF files.
inline bool ampere_compact = false;
inline bool ampere_planar = false;
inline bool& keep_q8_0_dense();
inline constexpr bool ink_gsq_cc(int cc) { return cc == 80 || cc == 86 || cc == 89; }

// Legacy UD builds can mix IQ and NVFP4 experts. Do not extend the old
// SM86 heuristic to those builds on cards that normally use BF16 dense.
inline bool ink_gsq_experts(bool has_rco_type, bool has_nvfp4) {
    return has_rco_type && (!has_nvfp4 || !ampere_compact || keep_q8_0_dense());
}

template<class Config, class AutoSupported, class Supported>
inline bool compact_policy(const Config& cfg, AutoSupported auto_supported, Supported supported) {
    const bool explicit_dspark = cfg.draft_mode != "off" && cfg.draft_mode != "dflash2" && !cfg.bopts.dspark_path.empty();
    const bool named_dspark = cfg.draft_mode == "dspark";
    const char* q8e = std::getenv("STRATA_INK_Q8_0_DENSE");
    const bool dense_ok = !(q8e && q8e[0] == '0');
    ampere_compact = allow_prefold && dense_ok && auto_supported(cfg.bopts.gpu_index);
    if ((named_dspark || (ampere_compact && explicit_dspark)) && !std::getenv("STRATA_INK_DRAFTER")) {
#ifdef _WIN32
        _putenv_s("STRATA_INK_DRAFTER", "dspark");
#else
        setenv("STRATA_INK_DRAFTER", "dspark", 0);
#endif
    }
    // Read after updating the environment: do not retain a CRT pointer across _putenv_s.
    const char* e = std::getenv("STRATA_INK_GGUF_COMPACT");
    if (e && *e) return allow_prefold && !std::strcmp(e, "1") && supported(cfg.bopts.gpu_index);
    return ampere_compact;
}

// 0 = off, 1 = attn + unembed, 2 = attn only, 3 = unembed only.
inline int ink_planar_dense_mode() {
    if (!allow_prefold) return 0;
    const char* e = std::getenv("TUNDRA_INK_PLANAR_DENSE");
    if (!e || !*e) return ampere_planar ? 2 : 0;
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return 0;
    if (std::strcmp(e, "2") == 0 || std::strcmp(e, "attn") == 0) return 2;
    if (std::strcmp(e, "3") == 0 || std::strcmp(e, "unembed") == 0) return 3;
    return 1;
}

// Keep attn_sink_proj in exact BF16 by default (0) and fuse it into the M=1 QKV launch (zero KL penalty).
inline bool ink_planar_fuse_sink() {
    const char* e = std::getenv("TUNDRA_INK_PLANAR_SINK");
    return e && e[0] == '1';
}

// Optional Q8_ROW controller packing when planar dense mode is active (default 1 when planar_dense is 1/2, 0 to keep F32).
inline bool ink_planar_ctrl_on() {
    const int md = ink_planar_dense_mode();
    if (md != 1 && md != 2) return false;
    const char* e = std::getenv("TUNDRA_INK_PLANAR_CTRL");
    return !(e && e[0] == '0');
}

inline uint16_t ink_q8p_f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) {
        return (uint16_t)(sign | 0x7C00u | ((absx > 0x7F800000u) ? 0x0200u : 0u));
    }
    if (absx >= 0x47800000u) return (uint16_t)(sign | 0x7BFFu);
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return (uint16_t)sign;
        const int shift = 126 - (int)(absx >> 23);
        const uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        const uint32_t half_b = 1u << (shift - 1);
        const uint32_t r = (mant + half_b - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | r);
    }
    const uint32_t exp = ((absx >> 23) - 112u) << 10;
    const uint32_t mant = absx & 0x007FFFFFu;
    const uint32_t rounded = (mant + 0x00000FFFu + ((mant >> 13) & 1u)) >> 13;
    return (uint16_t)(sign | (exp + rounded));
}

inline float ink_q8p_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

template <class DeqFn, class RowBytesFn>
inline bool ink_pack_q8p_slice(
    uint32_t src_type,
    const uint8_t* src_ptr,
    int64_t rows,
    int64_t cols,
    int8_t* q_dst,
    uint16_t* d_dst,
    DeqFn deq_row,
    RowBytesFn row_bytes_fn) {
    if ((cols % 32) != 0) return false;
    const size_t nblk = static_cast<size_t>(cols / 32);
    const size_t rb = row_bytes_fn(src_type, cols);
    if (rb == 0) return false;

    auto worker = [&](int64_t r0, int64_t r1, bool& ok) {
        if (src_type == 8) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t* sr = src_ptr + static_cast<size_t>(r) * rb;
                int8_t*   qr = q_dst + static_cast<size_t>(r) * static_cast<size_t>(cols);
                uint16_t* dr = d_dst + static_cast<size_t>(r) * nblk;
                for (size_t b = 0; b < nblk; ++b) {
                    const uint8_t* blk = sr + b * 34u;
                    std::memcpy(dr + b, blk, 2);
                    std::memcpy(qr + b * 32u, blk + 2, 32);
                }
            }
            ok = true;
            return;
        }
        std::vector<float> rowf(static_cast<size_t>(cols));
        for (int64_t r = r0; r < r1; ++r) {
            if (!deq_row(src_type, src_ptr + static_cast<size_t>(r) * rb, rowf.data(), cols)) {
                ok = false;
                return;
            }
            int8_t*   qr = q_dst + static_cast<size_t>(r) * static_cast<size_t>(cols);
            uint16_t* dr = d_dst + static_cast<size_t>(r) * nblk;
            for (size_t b = 0; b < nblk; ++b) {
                const float* xb = rowf.data() + b * 32u;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float a = std::fabs(xb[i]);
                    if (a > amax) amax = a;
                }
                const uint16_t dh = ink_q8p_f32_to_f16(amax * (1.0f / 127.0f));
                const float dq = ink_q8p_f16_to_f32(dh);
                const float inv = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
                dr[b] = dh;
                int8_t* qb = qr + b * 32u;
                for (int i = 0; i < 32; ++i) {
                    long qi = std::lrintf(xb[i] * inv);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    qb[i] = static_cast<int8_t>(qi);
                }
            }
        }
        ok = true;
    };

    const unsigned hw = std::thread::hardware_concurrency();
    const int nth = (rows >= 8192 && hw > 1) ? static_cast<int>(std::min<unsigned>(hw, 16u)) : 1;
    if (nth <= 1) {
        bool ok = false;
        worker(0, rows, ok);
        return ok;
    }
    std::vector<std::thread> threads;
    std::vector<uint8_t> oks(static_cast<size_t>(nth), 0);
    threads.reserve(static_cast<size_t>(nth));
    for (int t = 0; t < nth; ++t) {
        const int64_t r0 = (rows * t) / nth;
        const int64_t r1 = (rows * (t + 1)) / nth;
        threads.emplace_back([&, t, r0, r1]() {
            bool ok = false;
            worker(r0, r1, ok);
            oks[static_cast<size_t>(t)] = ok ? 1 : 0;
        });
    }
    for (auto& th : threads) th.join();
    for (uint8_t v : oks) if (!v) return false;
    return true;
}

template <class TInfoT, class MapT, class FindFn, class DeqFn, class RowBytesFn>
inline bool ink_pack_planar_mat(
    MapT& trunk,
    std::vector<uint8_t>& arena,
    const std::string& canon_name,
    int64_t n_pad,
    int64_t cols,
    const std::vector<std::pair<std::string, int64_t>>& slices,
    FindFn find_tensor,
    DeqFn deq_row,
    RowBytesFn row_bytes_fn,
    std::string& err) {
    if ((cols % 32) != 0 || ((n_pad * cols) % 256) != 0) {
        err = "planar Q8_0: invalid shape for " + canon_name;
        return false;
    }
    const size_t nblk = static_cast<size_t>(cols / 32);
    const size_t q_bytes = static_cast<size_t>(n_pad) * static_cast<size_t>(cols);
    const size_t d_bytes = static_cast<size_t>(n_pad) * nblk * sizeof(uint16_t);
    const size_t nb = q_bytes + d_bytes;
    const size_t off = (arena.size() + 255u) & ~size_t(255u);
    arena.resize(off + nb, 0);
    int8_t*   q_base = reinterpret_cast<int8_t*>(arena.data() + off);
    uint16_t* d_base = reinterpret_cast<uint16_t*>(arena.data() + off + q_bytes);

    int64_t row_cur = 0;
    for (const auto& sl : slices) {
        uint32_t src_type = 0;
        const uint8_t* ptr = find_tensor(sl.first, src_type);
        if (!ptr) {
            err = "GGUF: missing tensor " + sl.first;
            return false;
        }
        if (row_cur + sl.second > n_pad) {
            err = "planar Q8_0: slice overflow for " + canon_name;
            return false;
        }
        if (!ink_pack_q8p_slice(src_type, ptr, sl.second, cols,
                                q_base + static_cast<size_t>(row_cur) * static_cast<size_t>(cols),
                                d_base + static_cast<size_t>(row_cur) * nblk,
                                deq_row, row_bytes_fn)) {
            err = "GGUF: planar Q8_0 pack failed for " + sl.first;
            return false;
        }
        row_cur += sl.second;
    }

    TInfoT ti;
    ti.name = canon_name;
    ti.fmt = kFmtQ8_0P_Load;
    ti.shape = {n_pad, cols};
    ti.off = off;
    ti.bytes = nb;
    trunk[canon_name] = std::move(ti);
    return true;
}

template <class TInfoT, class MapT, class FindFn, class DeqFn, class RowBytesFn>
inline int ink_try_planar_unembed(
    MapT& trunk, std::vector<uint8_t>& arena,
    int64_t vocab_padded, int64_t vocab_unpadded, int64_t D,
    FindFn find_tensor, DeqFn deq_row, RowBytesFn row_bytes_fn, std::string& err) {
    const int md = ink_planar_dense_mode();
    if (md != 1 && md != 3) return 0;
    const char* ue = std::getenv("TUNDRA_INK_PLANAR_UNEMBED");
    if (ue && ue[0] != 0) { if (ue[0] == '0') return 0; }
    else if (md == 1) { const char* ce = std::getenv("STRATA_INK_GGUF_COMPACT"); if (ce && ce[0] == '1') return 0; }
    const int64_t n_src = std::min<int64_t>(vocab_padded, vocab_unpadded);
    const int64_t n_pad = (vocab_unpadded + 15) & ~static_cast<int64_t>(15);
    return ink_pack_planar_mat<TInfoT>(
               trunk, arena, "model.llm.unembed.weight", n_pad, D,
               {{"output.weight", n_src}}, find_tensor, deq_row, row_bytes_fn, err)
               ? 1 : -1;
}

template <class TInfoT, class MapT, class FindFn, class DeqFn, class RowBytesFn, class CopyBf16Fn>
inline int ink_try_planar_attn(
    MapT& trunk, std::vector<uint8_t>& arena,
    const std::string& b, const std::string& p, const std::string& r_name,
    int64_t q_dim, int64_t kv_dim, int64_t r_dim, int64_t n_head, int64_t D,
    FindFn find_tensor, DeqFn deq_row, RowBytesFn row_bytes_fn, CopyBf16Fn copy_bf16, std::string& err) {
    const int md = ink_planar_dense_mode();
    if (md != 1 && md != 2) return 0;
    if (q_dim != 3072 || kv_dim != 1024 || r_dim != 384 || n_head != 24 || D != 2304) return 0;
    const bool fuse_sink = ink_planar_fuse_sink();
    std::vector<std::pair<std::string, int64_t>> qkv_sl = {
        {b + "attn_q.weight", q_dim}, {r_name, r_dim}, {b + "attn_gate.weight", q_dim},
        {b + "attn_k.weight", kv_dim}, {b + "attn_v.weight", kv_dim}};
    if (fuse_sink) {
        qkv_sl.push_back({b + "attn_sink_proj.weight", n_head});
    } else if (!copy_bf16(b + "attn_sink_proj.weight", p + "attn.attn_sink_proj.weight", n_head, D)) {
        return -1;
    }
    if (!ink_pack_planar_mat<TInfoT>(
            trunk, arena, p + "attn.wq_du.weight", fuse_sink ? 8608 : 8576, D,
            qkv_sl, find_tensor, deq_row, row_bytes_fn, err)) return -1;
    if (!ink_pack_planar_mat<TInfoT>(
            trunk, arena, p + "attn.wo_ud.weight", D, q_dim,
            {{b + "attn_output.weight", D}}, find_tensor, deq_row, row_bytes_fn, err)) return -1;
    return 1;
}

template <class CopyQ8RowFn>
inline int ink_try_planar_ctrl(
    const std::string& gp, const std::string& cp, int64_t gate_rank, int64_t D,
    CopyQ8RowFn copy_q8row) {
    if (!ink_planar_ctrl_on()) return 0;
    if (!copy_q8row(gp + "down.weight",   cp + "down_weight",   gate_rank, gate_rank, 2 * D)) return -1;
    if (!copy_q8row(gp + "gain.weight",   cp + "gain_weight",   D,         D,         gate_rank)) return -1;
    if (!copy_q8row(gp + "forget.weight", cp + "forget_weight", D,         D,         gate_rank)) return -1;
    return 1;
}
