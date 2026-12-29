// tests/cuda/unsloth_ud35_gpu_test.cpp - CUDA GPU parity and load tests for Unsloth UD3.5 support:
//   1. `native_expert_grouped_asym` and `iq_dequant_gu_f16_asym` vs cleanroom FP32 `dequant_row` reference across
//      IQ1_S/IQ2_XS, IQ1_M/IQ2_XS, IQ2_XXS/IQ2_XS, IQ2_S/IQ3_S at real MoE dimensions (D=2560, N=512).
//   2. `df2_select`, `df2_select_tree`, and `df2_select_tree16` for native Q8_0 and Q4_K selector codebooks
//      vs FP32 `dequant_row` reference.
//   3. Optional real `Dflash2Drafter::load` test on Unsloth `dflash-*.gguf` files passed via CLI args, plus
//      clean error rejection on non-dflash / truncated GGUFs.
// Exit 0 pass, 1 fail, 77 no CUDA device.
#include "strata/core/dflash2.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/iq_asym_kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace sk = strata::kernels;
namespace sq = strata::quant;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void check(bool ok, const std::string& what) {
    std::printf("  %-86s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

float fp16_bits_to_f32(uint16_t h) {
    __half_raw r{h};
    return __half2float(__half(r));
}

std::vector<uint8_t> make_valid_quant_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = sq::row_bytes(t, n);
    const sq::TypeInfo* ti = sq::type_info(t);
    const size_t bs = ti ? ti->bytes : 0;
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte_d(0, 255), ex_d(3, 7), man_d(0, 1023), sgn_d(0, 1);
    for (auto& b : w) b = (uint8_t) byte_d(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        const int e = (t == 12 || t == 13) ? (2 + ex_d(rng) % 4) : ex_d(rng);
        const uint16_t h = (uint16_t) ((sgn_d(rng) ? 0x8000u : 0u) | ((uint32_t) e << 10) | (uint32_t) man_d(rng));
        if (t == 29) {
            uint16_t sc[4];
            std::memcpy(sc, &w[o + 48], 8);
            sc[0] = (uint16_t) ((sc[0] & 0x0fffu) | ((h & 0x000fu) << 12));
            sc[1] = (uint16_t) ((sc[1] & 0x0fffu) | ((h & 0x00f0u) << 8));
            sc[2] = (uint16_t) ((sc[2] & 0x0fffu) | ((h & 0x0f00u) << 4));
            sc[3] = (uint16_t) ((sc[3] & 0x0fffu) | (h & 0xf000u));
            std::memcpy(&w[o + 48], sc, 8);
        } else {
            std::memcpy(&w[o], &h, 2);
            if (t == 12 || t == 13) {
                const uint16_t m = (uint16_t) ((sgn_d(rng) ? 0x8000u : 0u) | ((uint32_t) (2 + ex_d(rng) % 4) << 10) | (uint32_t) man_d(rng));
                std::memcpy(&w[o + 2], &m, 2);
            }
        }
    }
    return w;
}

std::vector<float> from_q8_1(const std::vector<uint8_t>& q, int64_t rows, int64_t n) {
    std::vector<float> out((size_t) rows * (size_t) n);
    const int64_t nb = n / 32;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = q.data() + ((size_t) r * (size_t) nb + (size_t) b) * 36u;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = fp16_bits_to_f32(dh);
            for (int i = 0; i < 32; ++i)
                out[(size_t) r * (size_t) n + (size_t) b * 32u + (size_t) i] = d * (float) (int8_t) blk[4 + i];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. GPU asymmetric MoE kernels: native_expert_grouped_asym & iq_dequant_gu_f16_asym
// ---------------------------------------------------------------------------
void test_gpu_asym_moe() {
    std::printf("[1] GPU asymmetric MoE parity (native_expert_grouped_asym + iq_dequant_gu_f16_asym)\n");
    constexpr int64_t D = 2560;
    constexpr int64_t N = 512;
    constexpr int64_t T = 4;
    constexpr int64_t E = 3;
    constexpr int64_t CAP_ENT = 6;

    std::mt19937 rng(20260418u);
    std::uniform_real_distribution<float> xd(-0.5f, 0.5f);
    std::vector<float> h_x((size_t) T * D);
    for (float& v : h_x) v = xd(rng);

    float* d_x = nullptr;
    uint8_t* d_xq = nullptr;
    const size_t xq_bytes = (size_t) T * (size_t) (D / 32) * 36u;
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_xq, xq_bytes), "malloc d_xq");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy d_x");
    sk::quantize_q8_1_rows(d_x, T, D, d_xq, nullptr);
    ck(cudaDeviceSynchronize(), "sync q8_1");

    std::vector<uint8_t> h_xq(xq_bytes);
    ck(cudaMemcpy(h_xq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost), "d2h xq");
    const std::vector<float> x_dec = from_q8_1(h_xq, T, D);

    // Grouping: E=3 experts handling 6 entries across T=4 tokens:
    //   expert 0: entries 0 (tok 0 -> dst 0), 1 (tok 2 -> dst 3)
    //   expert 1: entries 2 (tok 1 -> dst 1), 3 (tok 3 -> dst 4), 4 (tok 0 -> dst 5)
    //   expert 2: entry   5 (tok 2 -> dst 2)
    const int32_t h_grp_start[E + 1] = {0, 2, 5, 6};
    const int32_t h_n_groups = (int32_t) E;
    const int32_t h_ent_tok[CAP_ENT] = {0, 2, 1, 3, 0, 2};
    const int32_t h_ent_dst[CAP_ENT] = {0, 3, 1, 4, 5, 2};

    int32_t *d_gs = nullptr, *d_ng = nullptr, *d_et = nullptr, *d_ed = nullptr;
    unsigned long long* d_gp = nullptr;
    void* d_scratch = nullptr;
    float* d_out = nullptr;
    uint16_t* d_gu_f16 = nullptr;
    const size_t scratch_b = sk::native_expert_scratch_bytes(CAP_ENT, N);
    ck(cudaMalloc(&d_gs, sizeof(h_grp_start)), "malloc gs");
    ck(cudaMalloc(&d_ng, sizeof(int32_t)), "malloc ng");
    ck(cudaMalloc(&d_et, sizeof(h_ent_tok)), "malloc et");
    ck(cudaMalloc(&d_ed, sizeof(h_ent_dst)), "malloc ed");
    ck(cudaMalloc(&d_gp, E * sizeof(unsigned long long)), "malloc gp");
    ck(cudaMalloc(&d_scratch, scratch_b), "malloc scratch");
    ck(cudaMalloc(&d_out, (size_t) CAP_ENT * D * sizeof(float)), "malloc out");
    ck(cudaMalloc(&d_gu_f16, (size_t) (2 * N) * D * sizeof(uint16_t)), "malloc gu_f16");
    ck(cudaMemcpy(d_gs, h_grp_start, sizeof(h_grp_start), cudaMemcpyHostToDevice), "h2d gs");
    ck(cudaMemcpy(d_ng, &h_n_groups, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ng");
    ck(cudaMemcpy(d_et, h_ent_tok, sizeof(h_ent_tok), cudaMemcpyHostToDevice), "h2d et");
    ck(cudaMemcpy(d_ed, h_ent_dst, sizeof(h_ent_dst), cudaMemcpyHostToDevice), "h2d ed");

    struct Pair { int gt; int ut; int dt; const char* label; };
    const Pair pairs[] = {
        {19, 17, 17, "IQ1_S / IQ2_XS / IQ2_XS"},
        {29, 17, 17, "IQ1_M / IQ2_XS / IQ2_XS"},
        {16, 17, 17, "IQ2_XXS / IQ2_XS / IQ2_XS"},
        {22, 21, 21, "IQ2_S / IQ3_S / IQ3_S"},
    };

    for (const auto& p : pairs) {
        check(sk::native_expert_asym_supported(p.gt, p.ut, p.dt, D, N),
              std::string(p.label) + ": native_expert_asym_supported");
        const sk::NativeAsymLayout L = sk::native_expert_asym_layout(p.gt, p.ut, p.dt, D, N);
        check(L.bytes > 0 && L.up_off == L.gate_row * (size_t) N && L.down_off == (L.gate_row + L.up_row) * (size_t) N,
              std::string(p.label) + ": NativeAsymLayout byte offsets exact");

        std::vector<std::vector<uint8_t>> blobs(E);
        uint8_t* d_blobs = nullptr;
        ck(cudaMalloc(&d_blobs, (size_t) E * L.bytes), "malloc blobs");
        unsigned long long h_gp[E];
        for (int64_t e = 0; e < E; ++e) {
            auto wg = make_valid_quant_rows(p.gt, N, D, rng);
            auto wu = make_valid_quant_rows(p.ut, N, D, rng);
            auto wd = make_valid_quant_rows(p.dt, D, N, rng);
            blobs[(size_t) e].resize(L.bytes);
            std::memcpy(blobs[(size_t) e].data(), wg.data(), wg.size());
            std::memcpy(blobs[(size_t) e].data() + L.up_off, wu.data(), wu.size());
            std::memcpy(blobs[(size_t) e].data() + L.down_off, wd.data(), wd.size());
            ck(cudaMemcpy(d_blobs + (size_t) e * L.bytes, blobs[(size_t) e].data(), L.bytes, cudaMemcpyHostToDevice), "h2d blob");
            h_gp[e] = (unsigned long long) (uintptr_t) (d_blobs + (size_t) e * L.bytes);
        }
        ck(cudaMemcpy(d_gp, h_gp, sizeof(h_gp), cudaMemcpyHostToDevice), "h2d gp");

        // 1a. native_expert_grouped_asym vs FP32 dequant_row reference
        ck(cudaMemset(d_out, 0, (size_t) CAP_ENT * D * sizeof(float)), "zero out");
        sk::native_expert_grouped_asym(L, d_gp, d_gs, d_ng, d_ed, d_et, E, CAP_ENT, d_xq, d_scratch, d_out, nullptr);
        ck(cudaDeviceSynchronize(), "sync grouped_asym");
        std::vector<float> h_out((size_t) CAP_ENT * D);
        ck(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");

        double max_rel = 0.0;
        std::vector<float> row_d((size_t) D), row_n((size_t) N), h_ref((size_t) N);
        for (int64_t g = 0; g < E; ++g) {
            const uint8_t* blob = blobs[(size_t) g].data();
            // Pre-dequantize expert g's weights once for speed
            std::vector<float> Wg((size_t) N * D), Wu((size_t) N * D), Wd((size_t) D * N);
            for (int64_t r = 0; r < N; ++r) {
                sq::dequant_row((sq::Type) p.gt, blob + (size_t) r * L.gate_row, Wg.data() + (size_t) r * D, D);
                sq::dequant_row((sq::Type) p.ut, blob + L.up_off + (size_t) r * L.up_row, Wu.data() + (size_t) r * D, D);
            }
            for (int64_t r = 0; r < D; ++r)
                sq::dequant_row((sq::Type) p.dt, blob + L.down_off + (size_t) r * L.d_row, Wd.data() + (size_t) r * N, N);

            for (int32_t ei = h_grp_start[g]; ei < h_grp_start[g + 1]; ++ei) {
                const int32_t tok = h_ent_tok[ei];
                const int32_t dst = h_ent_dst[ei];
                const float* xv = x_dec.data() + (size_t) tok * D;
                for (int64_t r = 0; r < N; ++r) {
                    double gv = 0.0, uv = 0.0;
                    const float* rg = Wg.data() + (size_t) r * D;
                    const float* ru = Wu.data() + (size_t) r * D;
                    for (int64_t j = 0; j < D; ++j) {
                        gv += (double) rg[j] * (double) xv[j];
                        uv += (double) ru[j] * (double) xv[j];
                    }
                    h_ref[(size_t) r] = (float) ((gv / (1.0 + std::exp(-gv))) * uv);
                }
                double err2 = 0.0, ref2 = 0.0;
                const float* got = h_out.data() + (size_t) dst * D;
                for (int64_t r = 0; r < D; ++r) {
                    double yv = 0.0;
                    const float* rd = Wd.data() + (size_t) r * N;
                    for (int64_t j = 0; j < N; ++j) yv += (double) rd[j] * (double) h_ref[(size_t) j];
                    const double diff = (double) got[(size_t) r] - yv;
                    err2 += diff * diff;
                    ref2 += yv * yv;
                }
                max_rel = (std::max)(max_rel, std::sqrt(err2 / (std::max)(ref2, 1e-12)));
            }

            // 1b. iq_dequant_gu_f16_asym on expert 0 vs Wg/Wu
            if (g == 0) {
                sk::iq_dequant_gu_f16_asym(p.gt, p.ut, d_blobs, d_blobs + L.up_off, N, D, d_gu_f16, nullptr);
                ck(cudaDeviceSynchronize(), "sync dequant_gu_f16_asym");
                std::vector<uint16_t> h_gu((size_t) (2 * N) * D);
                ck(cudaMemcpy(h_gu.data(), d_gu_f16, h_gu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h gu_f16");
                double dq_max = 0.0;
                for (int64_t r = 0; r < N; ++r) {
                    for (int64_t j = 0; j < D; ++j) {
                        const float g_got = fp16_bits_to_f32(h_gu[(size_t) (2 * r) * D + (size_t) j]);
                        const float u_got = fp16_bits_to_f32(h_gu[(size_t) (2 * r + 1) * D + (size_t) j]);
                        const float g_ref = __half2float(__float2half(Wg[(size_t) r * D + (size_t) j]));
                        const float u_ref = __half2float(__float2half(Wu[(size_t) r * D + (size_t) j]));
                        dq_max = (std::max)(dq_max, (double) std::abs(g_got - g_ref));
                        dq_max = (std::max)(dq_max, (double) std::abs(u_got - u_ref));
                    }
                }
                check(std::isfinite(dq_max) && dq_max <= 1e-3,
                      std::string(p.label) + ": iq_dequant_gu_f16_asym max_abs_err=" + std::to_string(dq_max));
            }
        }
        check(std::isfinite(max_rel) && max_rel < 0.02,
              std::string(p.label) + ": native_expert_grouped_asym max_rel_err=" + std::to_string(max_rel));
        ck(cudaFree(d_blobs), "free blobs");
    }

    ck(cudaFree(d_x), "free d_x");
    ck(cudaFree(d_xq), "free d_xq");
    ck(cudaFree(d_gs), "free gs");
    ck(cudaFree(d_ng), "free ng");
    ck(cudaFree(d_et), "free et");
    ck(cudaFree(d_ed), "free ed");
    ck(cudaFree(d_gp), "free gp");
    ck(cudaFree(d_scratch), "free scratch");
    ck(cudaFree(d_out), "free out");
    ck(cudaFree(d_gu_f16), "free gu_f16");
}

// ---------------------------------------------------------------------------
// 2. DFlash2 selector kernels (df2_select, df2_select_tree, df2_select_tree16)
//    with native Q8_0 and Q4_K codebooks vs BF16 reference dequantized from the same rows
// ---------------------------------------------------------------------------
uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

void test_gpu_dflash2_selectors() {
    std::printf("[2] GPU DFlash2 selector codebook parity (Q8_0 & Q4_K vs BF16 reference)\n");
    constexpr int RANK = 256;
    constexpr int V = 256;
    constexpr int ROWS = 5;
    constexpr int TOPK = 16;

    std::mt19937 rng(20260419u);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    std::uniform_int_distribution<int> id_d(0, V - 1);

    std::vector<float> h_hp((size_t) ROWS * RANK), h_unary((size_t) ROWS * TOPK);
    std::vector<int32_t> h_tok((size_t) ROWS * TOPK);
    for (float& v : h_hp) v = ud(rng);
    for (float& v : h_unary) v = ud(rng);
    for (int r = 0; r < ROWS; ++r) {
        for (int k = 0; k < TOPK; ++k) h_tok[r * TOPK + k] = (r * 17 + k * 7) % V;
    }
    const int32_t h_anchor = 42;

    float *d_hp = nullptr, *d_unary = nullptr, *d_prob_q = nullptr, *d_prob_b = nullptr;
    int32_t *d_tok = nullptr, *d_anc = nullptr, *d_out_q = nullptr, *d_out_b = nullptr;
    int32_t *d_par_q = nullptr, *d_par_b = nullptr, *d_dep_q = nullptr, *d_dep_b = nullptr;
    uint32_t *d_am_q = nullptr, *d_am_b = nullptr;
    float *d_rch_q = nullptr, *d_rch_b = nullptr;
    ck(cudaMalloc(&d_hp, h_hp.size() * 4), "hp");
    ck(cudaMalloc(&d_unary, h_unary.size() * 4), "unary");
    ck(cudaMalloc(&d_tok, h_tok.size() * 4), "tok");
    ck(cudaMalloc(&d_anc, 4), "anc");
    ck(cudaMalloc(&d_out_q, 16 * 4), "oq");
    ck(cudaMalloc(&d_out_b, 16 * 4), "ob");
    ck(cudaMalloc(&d_prob_q, 16 * 4), "pq");
    ck(cudaMalloc(&d_prob_b, 16 * 4), "pb");
    ck(cudaMalloc(&d_par_q, 16 * 4), "parq");
    ck(cudaMalloc(&d_par_b, 16 * 4), "parb");
    ck(cudaMalloc(&d_dep_q, 16 * 4), "depq");
    ck(cudaMalloc(&d_dep_b, 16 * 4), "depb");
    ck(cudaMalloc(&d_am_q, 16 * 4), "amq");
    ck(cudaMalloc(&d_am_b, 16 * 4), "amb");
    ck(cudaMalloc(&d_rch_q, 16 * 4), "rchq");
    ck(cudaMalloc(&d_rch_b, 16 * 4), "rchb");
    ck(cudaMemcpy(d_hp, h_hp.data(), h_hp.size() * 4, cudaMemcpyHostToDevice), "h2d hp");
    ck(cudaMemcpy(d_unary, h_unary.data(), h_unary.size() * 4, cudaMemcpyHostToDevice), "h2d unary");
    ck(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice), "h2d tok");
    ck(cudaMemcpy(d_anc, &h_anchor, 4, cudaMemcpyHostToDevice), "h2d anc");

    struct CbCase { int gtype; sk::Df2CbFmt fmt; const char* name; };
    const CbCase cases[] = {
        {8, sk::Df2CbFmt::Q8_0, "Q8_0"},
        {12, sk::Df2CbFmt::Q4_K, "Q4_K"},
        {2, sk::Df2CbFmt::Q4_0, "Q4_0"},
    };

    for (const auto& c : cases) {
        auto pred_q = make_valid_quant_rows(c.gtype, V, RANK, rng);
        auto succ_q = make_valid_quant_rows(c.gtype, V, RANK, rng);
        const size_t rb = sq::row_bytes(c.gtype, RANK);
        std::vector<uint16_t> pred_bf((size_t) V * RANK), succ_bf((size_t) V * RANK);
        std::vector<float> tmp(RANK);
        for (int v = 0; v < V; ++v) {
            sq::dequant_row((sq::Type) c.gtype, pred_q.data() + (size_t) v * rb, tmp.data(), RANK);
            for (int i = 0; i < RANK; ++i) pred_bf[(size_t) v * RANK + i] = f32_to_bf16_rn(tmp[i]);
            sq::dequant_row((sq::Type) c.gtype, succ_q.data() + (size_t) v * rb, tmp.data(), RANK);
            for (int i = 0; i < RANK; ++i) succ_bf[(size_t) v * RANK + i] = f32_to_bf16_rn(tmp[i]);
        }

        void *d_pq = nullptr, *d_sq = nullptr;
        uint16_t *d_pb = nullptr, *d_sb = nullptr;
        ck(cudaMalloc(&d_pq, pred_q.size()), "pq");
        ck(cudaMalloc(&d_sq, succ_q.size()), "sq");
        ck(cudaMalloc(&d_pb, pred_bf.size() * 2), "pb");
        ck(cudaMalloc(&d_sb, succ_bf.size() * 2), "sb");
        ck(cudaMemcpy(d_pq, pred_q.data(), pred_q.size(), cudaMemcpyHostToDevice), "h2d pq");
        ck(cudaMemcpy(d_sq, succ_q.data(), succ_q.size(), cudaMemcpyHostToDevice), "h2d sq");
        ck(cudaMemcpy(d_pb, pred_bf.data(), pred_bf.size() * 2, cudaMemcpyHostToDevice), "h2d pb");
        ck(cudaMemcpy(d_sb, succ_bf.data(), succ_bf.size() * 2, cudaMemcpyHostToDevice), "h2d sb");

        // 2a. df2_select
        sk::df2_select(d_hp, d_unary, d_tok, (const uint16_t*) d_pq, (const uint16_t*) d_sq, RANK, ROWS,
                       d_anc, d_out_q, d_prob_q, nullptr, c.fmt);
        sk::df2_select(d_hp, d_unary, d_tok, d_pb, d_sb, RANK, ROWS,
                       d_anc, d_out_b, d_prob_b, nullptr, sk::Df2CbFmt::Bf16);
        ck(cudaDeviceSynchronize(), "sync df2_select");
        std::vector<int32_t> oq(ROWS), ob(ROWS);
        std::vector<float> pq(ROWS), pb(ROWS);
        ck(cudaMemcpy(oq.data(), d_out_q, ROWS * 4, cudaMemcpyDeviceToHost), "d2h oq");
        ck(cudaMemcpy(ob.data(), d_out_b, ROWS * 4, cudaMemcpyDeviceToHost), "d2h ob");
        ck(cudaMemcpy(pq.data(), d_prob_q, ROWS * 4, cudaMemcpyDeviceToHost), "d2h pq");
        ck(cudaMemcpy(pb.data(), d_prob_b, ROWS * 4, cudaMemcpyDeviceToHost), "d2h pb");
        float max_p = 0.0f;
        for (int i = 0; i < ROWS; ++i) max_p = (std::max)(max_p, std::abs(pq[i] - pb[i]));
        check(oq == ob && max_p < 5e-3f,
              std::string(c.name) + ": df2_select exact token match, max_prob_diff=" + std::to_string(max_p));

        // 2b. df2_select_tree
        sk::df2_select_tree(d_hp, d_unary, d_tok, (const uint16_t*) d_pq, (const uint16_t*) d_sq, RANK, ROWS,
                            d_anc, d_out_q, d_par_q, d_dep_q, d_am_q, d_rch_q, nullptr, nullptr, nullptr, c.fmt);
        sk::df2_select_tree(d_hp, d_unary, d_tok, d_pb, d_sb, RANK, ROWS,
                            d_anc, d_out_b, d_par_b, d_dep_b, d_am_b, d_rch_b, nullptr, nullptr, nullptr, sk::Df2CbFmt::Bf16);
        ck(cudaDeviceSynchronize(), "sync df2_select_tree");
        std::vector<int32_t> tq(ROWS + 1), tb(ROWS + 1), prq(ROWS + 1), prb(ROWS + 1);
        ck(cudaMemcpy(tq.data(), d_out_q, (ROWS + 1) * 4, cudaMemcpyDeviceToHost), "d2h tq");
        ck(cudaMemcpy(tb.data(), d_out_b, (ROWS + 1) * 4, cudaMemcpyDeviceToHost), "d2h tb");
        ck(cudaMemcpy(prq.data(), d_par_q, (ROWS + 1) * 4, cudaMemcpyDeviceToHost), "d2h prq");
        ck(cudaMemcpy(prb.data(), d_par_b, (ROWS + 1) * 4, cudaMemcpyDeviceToHost), "d2h prb");
        check(tq == tb && prq == prb, std::string(c.name) + ": df2_select_tree exact tree match vs BF16");

        // 2c. df2_select_tree16
        constexpr int MAX_N = 8;
        sk::df2_select_tree16(d_hp, d_unary, d_tok, (const uint16_t*) d_pq, (const uint16_t*) d_sq, RANK, ROWS, MAX_N,
                              d_anc, d_out_q, d_par_q, d_dep_q, d_am_q, d_rch_q, nullptr, c.fmt);
        sk::df2_select_tree16(d_hp, d_unary, d_tok, d_pb, d_sb, RANK, ROWS, MAX_N,
                              d_anc, d_out_b, d_par_b, d_dep_b, d_am_b, d_rch_b, nullptr, sk::Df2CbFmt::Bf16);
        ck(cudaDeviceSynchronize(), "sync df2_select_tree16");
        std::vector<int32_t> t16q(MAX_N), t16b(MAX_N), p16q(MAX_N), p16b(MAX_N);
        ck(cudaMemcpy(t16q.data(), d_out_q, MAX_N * 4, cudaMemcpyDeviceToHost), "d2h t16q");
        ck(cudaMemcpy(t16b.data(), d_out_b, MAX_N * 4, cudaMemcpyDeviceToHost), "d2h t16b");
        ck(cudaMemcpy(p16q.data(), d_par_q, MAX_N * 4, cudaMemcpyDeviceToHost), "d2h p16q");
        ck(cudaMemcpy(p16b.data(), d_par_b, MAX_N * 4, cudaMemcpyDeviceToHost), "d2h p16b");
        check(t16q == t16b && p16q == p16b, std::string(c.name) + ": df2_select_tree16 exact tree match vs BF16");

        ck(cudaFree(d_pq), "free pq");
        ck(cudaFree(d_sq), "free sq");
        ck(cudaFree(d_pb), "free pb");
        ck(cudaFree(d_sb), "free sb");
    }

    ck(cudaFree(d_hp), "hp"); ck(cudaFree(d_unary), "unary"); ck(cudaFree(d_tok), "tok"); ck(cudaFree(d_anc), "anc");
    ck(cudaFree(d_out_q), "oq"); ck(cudaFree(d_out_b), "ob"); ck(cudaFree(d_prob_q), "pq"); ck(cudaFree(d_prob_b), "pb");
    ck(cudaFree(d_par_q), "parq"); ck(cudaFree(d_par_b), "parb"); ck(cudaFree(d_dep_q), "depq"); ck(cudaFree(d_dep_b), "depb");
    ck(cudaFree(d_am_q), "amq"); ck(cudaFree(d_am_b), "amb"); ck(cudaFree(d_rch_q), "rchq"); ck(cudaFree(d_rch_b), "rchb");
}

// ---------------------------------------------------------------------------
// 3. Optional real Unsloth GGUF load test (CLI args)
// ---------------------------------------------------------------------------
void test_real_dflash_gguf_loads(int argc, char** argv) {
    if (argc <= 1) return;
    std::printf("[3] Real Dflash2Drafter::load on CLI GGUF paths\n");
    const std::vector<int> want_taps = {19, 23, 27, 31, 35};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--reject=", 0) == 0) {
            const std::string p = arg.substr(9);
            strata::core::Dflash2Drafter dr;
            std::string err;
            const bool ok = dr.load(p, 0, err);
            check(!ok && !err.empty() && dr.vram_bytes() == 0,
                  "reject invalid GGUF " + p + " (vram=0, err=" + err + ")");
        } else {
            strata::core::Dflash2Drafter dr;
            std::string err;
            const bool ok = dr.load(arg, 0, err);
            check(ok && dr.n_embd() == 2048 && dr.n_layers() == 5 &&
                  dr.tap_layers() == want_taps && dr.pack_tap() == "block-input" &&
                  dr.mask_token() == 248077,
                  "load real dflash GGUF " + arg +
                  (ok ? (" (vram=" + std::to_string(dr.vram_bytes() >> 20) + " MiB, mask=" +
                         std::to_string(dr.mask_token()) + ")") : (": " + err)));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("unsloth_ud35_gpu_test: no CUDA device, skipping\n");
        return 77;
    }
    test_gpu_asym_moe();
    test_gpu_dflash2_selectors();
    test_real_dflash_gguf_loads(argc, argv);
    std::printf("\nunsloth_ud35_gpu_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
