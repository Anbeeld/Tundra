// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Tundra contributors.
//
// Row-wise RMSNorm and fused residual-add+RMSNorm batch-invariance regression test
// across all four active verify families on CUDA (and host CPU):
//   1. Qwen4-35B-A3B / Qwen3.8-Flash-Next (strata_kernels + strata_prefill)
//   2. Muse-Glimmer-1.5-30B (glimmer_kernels.cuh + glimmer/sm86)
//   3. Inkling-2-Mini (ink_kernels.cuh + downstream/inkling/residual.cuh)
//   4. Mistral-5-Nano-95B (nemochonk_core + ncx_gdp_prefill.cuh)
//
// Verifies exact 0-ULP bitwise identity for every row t in [0..T-1] at
// T in {2, 3, 4, 6, 7, 8, 15, 16} against T = 1 under realistic, ill-conditioned,
// subnormal, and long-context stress distributions.
//
// Options:
//   --report-all  Print full per-kernel table even when failures occur (default on).
//   --bench       Run CUDA event microbenchmarks at T in {1, 6, 8, 15, 16}.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#define STRATA_RMSNORM_TEST_EMBED_HOST
#include "../core/rmsnorm_batch_invariance_host_test.cpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/verify_kernels.hpp"
#ifdef STRATA_BUILD_HC_BIGBLK
#include "hc_q8_bigblk.hpp"
#endif
#ifdef STRATA_RMSNORM_TEST_HAS_PREFILL
#include "strata/prefill/kernels.hpp"
#endif

#include "glimmer_kernels.cuh"
#ifdef STRATA_RMSNORM_TEST_HAS_GLIMMER86
#include "glimmer/kernels/attn_prep.cuh"
#include "glimmer/kernels/gguf.cuh"
#endif

#include "ink_kernels.cuh"

#ifdef STRATA_RMSNORM_TEST_HAS_NEMOCHONK
#include "../../src/nemochonk/nc_kernels.cuh"
#include "../../src/nemochonk/ncx/ncx_kernels.hpp"
#include "../../src/nemochonk/ncx/ncx_gdp_prefill.cuh"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using strata::rmsnorm_inv_test::StressPattern;
using strata::rmsnorm_inv_test::f32_bits;
using strata::rmsnorm_inv_test::fill_stress_rows;
using strata::rmsnorm_inv_test::fill_weights;
using strata::rmsnorm_inv_test::pattern_name;
using strata::rmsnorm_inv_test::ulp_diff_f32;
using strata::rmsnorm_inv_test::uniform_sym;

static constexpr int kVerifyWidths[] = {2, 3, 4, 6, 7, 8, 15, 16};
static constexpr StressPattern kPatterns[] = {
    StressPattern::Realistic,
    StressPattern::IllConditioned,
    StressPattern::Subnormals,
    StressPattern::LongContext,
    StressPattern::HalfAsym,
};

[[maybe_unused]] static void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

#define CK_CUDA(call)                                                                           \
    do {                                                                                        \
        cudaError_t _e = (call);                                                                \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__,  \
                         __LINE__);                                                             \
            std::exit(2);                                                                       \
        }                                                                                       \
    } while (0)

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) { alloc(n); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }

    void alloc(size_t n) {
        reset();
        count = n;
        if (n > 0) CK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
    }

    void upload(const std::vector<T>& src) {
        if (src.size() > count) alloc(src.size());
        if (!src.empty()) CK_CUDA(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    void zero() {
        if (ptr && count > 0) CK_CUDA(cudaMemset(ptr, 0, count * sizeof(T)));
    }

    void download(std::vector<T>& dst, size_t n) const {
        dst.resize(n);
        if (n > 0) CK_CUDA(cudaMemcpy(dst.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

struct KernelStats {
    std::string family;
    std::string name;
    size_t total_mismatches = 0;
    uint64_t max_ulp = 0;
    int first_bad_T = 0;
    std::string first_bad_pat;
    std::string per_t_summary;
    bool passed() const { return total_mismatches == 0; }
};

struct DiffRes {
    size_t mismatches = 0;
    uint64_t max_ulp = 0;
};

static DiffRes compare_f32(const std::vector<float>& ref, const std::vector<float>& got, size_t n) {
    DiffRes r{};
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            ++r.mismatches;
            r.max_ulp = std::max<uint64_t>(r.max_ulp, 0xFFFFFFFFULL);
            continue;
        }
        if (f32_bits(ref[i]) != f32_bits(got[i])) {
            ++r.mismatches;
            const uint64_t u = ulp_diff_f32(ref[i], got[i]);
            if (u > r.max_ulp) r.max_ulp = u;
        }
    }
    return r;
}

static uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

static uint64_t ulp_diff_bf16(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    if ((a & 0x7FFFu) > 0x7F80u || (b & 0x7FFFu) > 0x7F80u) return 0xFFFFu;
    auto ord = [](uint16_t u) -> uint16_t {
        return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u ^ 0x8000u);
    };
    const uint16_t oa = ord(a);
    const uint16_t ob = ord(b);
    return (oa >= ob) ? static_cast<uint64_t>(oa - ob) : static_cast<uint64_t>(ob - oa);
}

static DiffRes compare_bf16(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, size_t n) {
    DiffRes r{};
    for (size_t i = 0; i < n; ++i) {
        if ((ref[i] & 0x7F80u) == 0x7F80u || (got[i] & 0x7F80u) == 0x7F80u) {
            ++r.mismatches;
            r.max_ulp = std::max<uint64_t>(r.max_ulp, 0xFFFFu);
            continue;
        }
        if (ref[i] != got[i]) {
            ++r.mismatches;
            const uint64_t u = ulp_diff_bf16(ref[i], got[i]);
            if (u > r.max_ulp) r.max_ulp = u;
        }
    }
    return r;
}

static DiffRes compare_bytes(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got, size_t n) {
    DiffRes r{};
    for (size_t i = 0; i < n; ++i) {
        if (ref[i] != got[i]) {
            ++r.mismatches;
            r.max_ulp = std::max<uint64_t>(r.max_ulp, 1);
        }
    }
    return r;
}

static std::vector<uint16_t> to_bf16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = f32_to_bf16_bits(src[i]);
    return out;
}

static void record_diff(KernelStats& st, int T, StressPattern pat, DiffRes d) {
    if (d.mismatches == 0) return;
    st.total_mismatches += d.mismatches;
    if (d.max_ulp > st.max_ulp) st.max_ulp = d.max_ulp;
    if (st.first_bad_T == 0) {
        st.first_bad_T = T;
        st.first_bad_pat = pattern_name(pat);
    }
}

static void print_stats(const KernelStats& st) {
    if (st.passed()) {
        std::printf("[PASS] %-14s | %-44s | 0 ULP (0 mismatches)\n", st.family.c_str(), st.name.c_str());
    } else {
        std::printf("[FAIL] %-14s | %-44s | max_ulp=%llu mismatches=%zu first_T=%d (%s)%s\n",
                    st.family.c_str(), st.name.c_str(),
                    static_cast<unsigned long long>(st.max_ulp), st.total_mismatches,
                    st.first_bad_T, st.first_bad_pat.c_str(),
                    st.per_t_summary.empty() ? "" : (" " + st.per_t_summary).c_str());
    }
}

template <typename Fn>
static double bench_cuda_us(cudaStream_t stream, Fn&& fn, int warmup = 40, int iters = 200) {
    for (int i = 0; i < warmup; ++i) fn();
    CK_CUDA(cudaStreamSynchronize(stream));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK_CUDA(cudaEventCreate(&ev0));
    CK_CUDA(cudaEventCreate(&ev1));
    std::vector<float> samples;
    samples.reserve(5);
    for (int rep = 0; rep < 5; ++rep) {
        CK_CUDA(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CK_CUDA(cudaEventRecord(ev1, stream));
        CK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(ms * 1000.0f / static_cast<float>(iters));
    }
    CK_CUDA(cudaEventDestroy(ev0));
    CK_CUDA(cudaEventDestroy(ev1));
    std::sort(samples.begin(), samples.end());
    return static_cast<double>(samples[samples.size() / 2]);
}

// ============================================================================
// Family 1: Qwen4-35B-A3B (q4_lite) / Qwen3.8-Flash-Next (flash_next)
// ============================================================================

static void run_family1_tests(cudaStream_t stream, std::vector<KernelStats>& all) {
    namespace K = strata::kernels;
    constexpr int kMaxT = 16;

    // 1.1 elementwise::rms_norm_weighted (head_dim=256, idx_dim=128, hidden=2048, hidden=2560)
    for (int cols : {128, 256, 2048, 2560}) {
        KernelStats st{"Qwen4/F1", "elementwise::rms_norm_weighted(D=" + std::to_string(cols) + ")"};
        const int rows_per_tok = (cols <= 256) ? 4 : 1;
        std::vector<float> hw;
        fill_weights(hw, cols, 0x1001ULL + cols);
        DevBuf<float> dw(cols), dx(kMaxT * rows_per_tok * cols);
        dw.upload(hw);
        for (StressPattern pat : kPatterns) {
            std::vector<float> hx;
            fill_stress_rows(hx, kMaxT * rows_per_tok, cols, pat, 0x2001ULL + cols);
            std::vector<float> ref(hx.size());
            for (int t = 0; t < kMaxT; ++t) {
                const size_t n1 = static_cast<size_t>(rows_per_tok) * cols;
                const size_t off = static_cast<size_t>(t) * n1;
                CK_CUDA(cudaMemcpyAsync(dx.ptr, hx.data() + off, n1 * 4, cudaMemcpyHostToDevice, stream));
                K::rms_norm_weighted(dx.ptr, dw.ptr, rows_per_tok, cols, 1e-6f, stream);
                CK_CUDA(cudaMemcpyAsync(ref.data() + off, dx.ptr, n1 * 4, cudaMemcpyDeviceToHost, stream));
            }
            CK_CUDA(cudaStreamSynchronize(stream));
            for (int T : kVerifyWidths) {
                const size_t nT = static_cast<size_t>(T) * rows_per_tok * cols;
                CK_CUDA(cudaMemcpyAsync(dx.ptr, hx.data(), nT * 4, cudaMemcpyHostToDevice, stream));
                K::rms_norm_weighted(dx.ptr, dw.ptr, T * rows_per_tok, cols, 1e-6f, stream);
                std::vector<float> got(nT);
                CK_CUDA(cudaMemcpyAsync(got.data(), dx.ptr, nT * 4, cudaMemcpyDeviceToHost, stream));
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st, T, pat, compare_f32(ref, got, nT));
            }
        }
        all.push_back(st);
    }

    // 1.2 native_gr_rms_norm_weighted (T=1) vs native_gr_rms_norm_weighted_multi (T=2..16)
    for (int cols : {2048, 2560}) {
        constexpr int HC = 4;
        KernelStats st{"Qwen4/F1", "native_gr_rms_norm_weighted_multi(N=" + std::to_string(cols) + ")"};
        std::vector<float> hw;
        fill_weights(hw, HC * cols, 0x1010ULL + cols);
        DevBuf<float> dw(HC * cols), dx(kMaxT * HC * cols), dy(kMaxT * HC * cols);
        dw.upload(hw);
        for (StressPattern pat : kPatterns) {
            std::vector<float> hx;
            fill_stress_rows(hx, kMaxT * HC, cols, pat, 0x2010ULL + cols);
            std::vector<float> ref(hx.size());
            for (int t = 0; t < kMaxT; ++t) {
                const size_t n1 = static_cast<size_t>(HC) * cols;
                const size_t off = static_cast<size_t>(t) * n1;
                CK_CUDA(cudaMemcpyAsync(dx.ptr, hx.data() + off, n1 * 4, cudaMemcpyHostToDevice, stream));
                K::native_gr_rms_norm_weighted(dx.ptr, dw.ptr, dy.ptr, cols, HC, 1e-6f, stream);
                CK_CUDA(cudaMemcpyAsync(ref.data() + off, dy.ptr, n1 * 4, cudaMemcpyDeviceToHost, stream));
            }
            CK_CUDA(cudaStreamSynchronize(stream));
            for (int T : kVerifyWidths) {
                const size_t nT = static_cast<size_t>(T) * HC * cols;
                CK_CUDA(cudaMemcpyAsync(dx.ptr, hx.data(), nT * 4, cudaMemcpyHostToDevice, stream));
                K::native_gr_rms_norm_weighted_multi(dx.ptr, dw.ptr, dy.ptr, cols, HC, T, 1e-6f, stream);
                std::vector<float> got(nT);
                CK_CUDA(cudaMemcpyAsync(got.data(), dy.ptr, nT * 4, cudaMemcpyDeviceToHost, stream));
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st, T, pat, compare_f32(ref, got, nT));
            }
        }
        all.push_back(st);
    }

    // 1.3 native_qsa_rms_norm_weighted + native_qsa_rms_norm_rope (head_dim=256, idx_dim=128)
    for (int hd : {128, 256}) {
        constexpr int NH = 4;
        KernelStats st_norm{"Qwen4/F1", "native_qsa_rms_norm_weighted(HD=" + std::to_string(hd) + ")"};
        KernelStats st_rope{"Qwen4/F1", "native_qsa_rms_norm_rope(HD=" + std::to_string(hd) + ")"};
        std::vector<float> hw;
        fill_weights(hw, hd, 0x1020ULL + hd);
        std::vector<int> hpos(kMaxT * NH);
        for (int t = 0; t < kMaxT; ++t) {
            for (int h = 0; h < NH; ++h) hpos[t * NH + h] = 4096 + t;
        }
        DevBuf<float> dw(hd), dx(kMaxT * NH * hd), dy(kMaxT * NH * hd);
        DevBuf<int> dpos(kMaxT * NH);
        dw.upload(hw);
        dpos.upload(hpos);
        K::RopeScaling rsc{};
        for (StressPattern pat : kPatterns) {
            std::vector<float> hx;
            fill_stress_rows(hx, kMaxT * NH, hd, pat, 0x2020ULL + hd);
            std::vector<float> ref_n(hx.size()), ref_r(hx.size());
            for (int t = 0; t < kMaxT; ++t) {
                const size_t n1 = static_cast<size_t>(NH) * hd;
                const size_t off = static_cast<size_t>(t) * n1;
                CK_CUDA(cudaMemcpyAsync(dx.ptr, hx.data() + off, n1 * 4, cudaMemcpyHostToDevice, stream));
                K::native_qsa_rms_norm_weighted(dx.ptr, dw.ptr, dy.ptr, hd, NH, 1e-6f, stream);
                CK_CUDA(cudaMemcpyAsync(ref_n.data() + off, dy.ptr, n1 * 4, cudaMemcpyDeviceToHost, stream));
                K::native_qsa_rms_norm_rope(dx.ptr, hd, dw.ptr, dy.ptr, NH, hd, 64, 1e-6f, rsc,
                                            dpos.ptr + t * NH, stream);
                CK_CUDA(cudaMemcpyAsync(ref_r.data() + off, dy.ptr, n1 * 4, cudaMemcpyDeviceToHost, stream));
            }
            CK_CUDA(cudaStreamSynchronize(stream));
            for (int T : kVerifyWidths) {
                const size_t nT = static_cast<size_t>(T) * NH * hd;
                CK_CUDA(cudaMemcpyAsync(dx.ptr, hx.data(), nT * 4, cudaMemcpyHostToDevice, stream));
                K::native_qsa_rms_norm_weighted(dx.ptr, dw.ptr, dy.ptr, hd, T * NH, 1e-6f, stream);
                std::vector<float> got_n(nT), got_r(nT);
                CK_CUDA(cudaMemcpyAsync(got_n.data(), dy.ptr, nT * 4, cudaMemcpyDeviceToHost, stream));
                K::native_qsa_rms_norm_rope(dx.ptr, hd, dw.ptr, dy.ptr, T * NH, hd, 64, 1e-6f, rsc,
                                            dpos.ptr, stream);
                CK_CUDA(cudaMemcpyAsync(got_r.data(), dy.ptr, nT * 4, cudaMemcpyDeviceToHost, stream));
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st_norm, T, pat, compare_f32(ref_n, got_n, nT));
                record_diff(st_rope, T, pat, compare_f32(ref_r, got_r, nT));
            }
        }
        all.push_back(st_norm);
        all.push_back(st_rope);
    }

    // 1.4 native_gdn_out_norm (S=128, h_v=32)
    {
        constexpr int S = 128, HV = 32;
        KernelStats st{"Qwen4/F1", "native_gdn_out_norm(S=128,HV=32)"};
        std::vector<float> hw;
        fill_weights(hw, S, 0x1030ULL);
        DevBuf<float> dw(S), do_(kMaxT * HV * S), dz(kMaxT * HV * S), dy(kMaxT * HV * S);
        dw.upload(hw);
        for (StressPattern pat : kPatterns) {
            std::vector<float> ho, hz;
            fill_stress_rows(ho, kMaxT * HV, S, pat, 0x2030ULL);
            fill_stress_rows(hz, kMaxT * HV, S, StressPattern::Realistic, 0x2031ULL);
            std::vector<float> ref(ho.size());
            for (int t = 0; t < kMaxT; ++t) {
                const size_t n1 = static_cast<size_t>(HV) * S;
                const size_t off = static_cast<size_t>(t) * n1;
                CK_CUDA(cudaMemcpyAsync(do_.ptr, ho.data() + off, n1 * 4, cudaMemcpyHostToDevice, stream));
                CK_CUDA(cudaMemcpyAsync(dz.ptr, hz.data() + off, n1 * 4, cudaMemcpyHostToDevice, stream));
                K::native_gdn_out_norm(do_.ptr, dz.ptr, dw.ptr, dy.ptr, HV, S, 1e-6f, stream);
                CK_CUDA(cudaMemcpyAsync(ref.data() + off, dy.ptr, n1 * 4, cudaMemcpyDeviceToHost, stream));
            }
            CK_CUDA(cudaStreamSynchronize(stream));
            for (int T : kVerifyWidths) {
                const size_t nT = static_cast<size_t>(T) * HV * S;
                CK_CUDA(cudaMemcpyAsync(do_.ptr, ho.data(), nT * 4, cudaMemcpyHostToDevice, stream));
                CK_CUDA(cudaMemcpyAsync(dz.ptr, hz.data(), nT * 4, cudaMemcpyHostToDevice, stream));
                K::native_gdn_out_norm(do_.ptr, dz.ptr, dw.ptr, dy.ptr, T * HV, S, 1e-6f, stream);
                std::vector<float> got(nT);
                CK_CUDA(cudaMemcpyAsync(got.data(), dy.ptr, nT * 4, cudaMemcpyDeviceToHost, stream));
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st, T, pat, compare_f32(ref, got, nT));
            }
        }
        all.push_back(st);
    }

    // 1.5 fused_gdn_step_norm (T=1 sequential) vs gdn_step_norm_multi (T=2..16 verify path)
    {
        constexpr int S = 128;
        constexpr int HK = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);
        constexpr int HV = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);
        constexpr int QK = HK * S;
        constexpr int VD = HV * S;
        constexpr int C = 2 * QK + VD;
        KernelStats st{"Qwen4/F1", "fused_gdn_step_norm vs gdn_step_norm_multi"};
        std::vector<float> hgam, hstate0, hgate, hbeta;
        fill_weights(hgam, S, 0x1040ULL);
        fill_stress_rows(hstate0, S * HV, S, StressPattern::Realistic, 0x1041ULL);
        for (float& x : hstate0) x *= 0.05f;
        hgate.resize(kMaxT * HV);
        hbeta.resize(kMaxT * HV);
        uint64_t rng = 0x1042ULL;
        for (int i = 0; i < kMaxT * HV; ++i) {
            hgate[i] = -0.15f - 0.15f * std::fabs(uniform_sym(rng));
            hbeta[i] = 0.05f + 0.10f * std::fabs(uniform_sym(rng));
        }

        DevBuf<float> dstate(S * HV * S), dh(kMaxT * C), dgate(kMaxT * HV), dbeta(kMaxT * HV);
        DevBuf<float> dz(kMaxT * VD), dgam(S), dy(kMaxT * VD);
        dgam.upload(hgam);
        dgate.upload(hgate);
        dbeta.upload(hbeta);

        for (StressPattern pat : kPatterns) {
            std::vector<float> hh, hz;
            fill_stress_rows(hh, kMaxT, C, pat, 0x2040ULL);
            if (pat == StressPattern::IllConditioned || pat == StressPattern::LongContext) {
                for (float& x : hh) x *= 0.01f;  // keep recurrence finite while stressing norm
            }
            fill_stress_rows(hz, kMaxT * HV, S, StressPattern::Realistic, 0x2041ULL);
            dh.upload(hh);
            dz.upload(hz);

            // Reference: T=1 fused_gdn_step_norm stepped sequentially for t=0..kMaxT-1
            dstate.upload(hstate0);
            std::vector<float> ref(kMaxT * VD);
            for (int t = 0; t < kMaxT; ++t) {
                const float* ht = dh.ptr + static_cast<size_t>(t) * C;
                K::fused_gdn_step_norm(dstate.ptr, ht, ht + QK, ht + 2 * QK,
                                       dgate.ptr + t * HV, dbeta.ptr + t * HV,
                                       dz.ptr + static_cast<size_t>(t) * VD, dgam.ptr,
                                       1e-6f, dy.ptr + static_cast<size_t>(t) * VD, HK, HV, stream);
            }
            dy.download(ref, kMaxT * VD);
            CK_CUDA(cudaStreamSynchronize(stream));

            for (int T : kVerifyWidths) {
                dstate.upload(hstate0);
                dy.zero();
                K::gdn_step_norm_multi(dstate.ptr, dh.ptr, C, dgate.ptr, dbeta.ptr,
                                       dz.ptr, dgam.ptr, 1e-6f, dy.ptr, HK, HV, T, nullptr, stream);
                std::vector<float> got;
                dy.download(got, static_cast<size_t>(T) * VD);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st, T, pat, compare_f32(ref, got, static_cast<size_t>(T) * VD));
            }
        }
        all.push_back(st);
    }

    // 1.6 fused_gr_read_multi & hc_q8_read (BF16 weights AND Q8_0 weights, apply=true/false,
    //     full Q8_1 tail, q8_cnt==nullptr, q8_mixed==nullptr, both nullptr, BIGBLK=0/1,
    //     full compiled window up to kFusedGrWideT including T=15,16 on window-16 builds).
    {
        constexpr int N = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
        constexpr int HC = static_cast<int>(strata::core::kCompiledGeometry.hc);
        constexpr int LR = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);
        constexpr int D = HC * N;
        constexpr size_t kQ8RowBytes = static_cast<size_t>(N / 32) * 36u;
        constexpr bool kHasBigBlkGeo = (N == 2048 && HC == 4 && LR == 256);

        std::vector<float> hwn, hwd_f, hwu_f, hwi_f;
        fill_weights(hwn, D, 0x3001ULL);
        fill_stress_rows(hwd_f, LR, D, StressPattern::Realistic, 0x3002ULL);
        fill_stress_rows(hwu_f, D, LR, StressPattern::Realistic, 0x3003ULL);
        fill_stress_rows(hwi_f, HC, D, StressPattern::Realistic, 0x3004ULL);
        for (float& x : hwd_f) x *= 0.02f;
        for (float& x : hwu_f) x *= 0.05f;
        for (float& x : hwi_f) x *= 0.02f;

        DevBuf<float> dwn(D);
        DevBuf<uint16_t> dwd(LR * D), dwu(D * LR), dwi(HC * D);
        dwn.upload(hwn);
        dwd.upload(to_bf16_vec(hwd_f));
        dwu.upload(to_bf16_vec(hwu_f));
        dwi.upload(to_bf16_vec(hwi_f));

        DevBuf<uint8_t> dq8_down((static_cast<size_t>(LR) * D / 32) * 34);
        DevBuf<uint8_t> dq8_up((static_cast<size_t>(D) * LR / 32) * 34);
        DevBuf<uint8_t> dq8_inj((static_cast<size_t>(HC) * D / 32) * 34);
        K::fused_gr_quantize_q8_0(dwd.ptr, dq8_down.ptr, static_cast<int64_t>(LR) * D / 32, stream);
        K::fused_gr_quantize_q8_0(dwu.ptr, dq8_up.ptr, static_cast<int64_t>(D) * LR / 32, stream);
        K::fused_gr_quantize_q8_0(dwi.ptr, dq8_inj.ptr, static_cast<int64_t>(HC) * D / 32, stream);
        CK_CUDA(cudaStreamSynchronize(stream));

        DevBuf<float> dR(kMaxT * D), dbo(kMaxT * N), dinj(kMaxT * HC), dxn(kMaxT * D);
        DevBuf<float> dlo(kMaxT * LR), drs(kMaxT * HC), dio(kMaxT * HC), dmix(kMaxT * N);
        DevBuf<uint8_t> dq8m(kMaxT * kQ8RowBytes);
        DevBuf<unsigned> dq8cnt(N / 32);

        struct HcModeSpec {
            std::string label;
            bool use_q8;
            bool apply;
            bool pass_q8m;
            bool pass_q8cnt;
            bool bigblk_env;
        };
        std::vector<HcModeSpec> modes;
        modes.push_back({"fused_gr_read_multi(BF16,apply=1)", false, true, false, false, false});
        modes.push_back({"hc_q8_read(Q8,apply=0,full,BIGBLK=0)", true, false, true, true, false});
        modes.push_back({"hc_q8_read(Q8,apply=1,full,BIGBLK=0)", true, true, true, true, false});
        modes.push_back({"hc_q8_read(Q8,apply=0,no_cnt,BIGBLK=0)", true, false, true, false, false});
        modes.push_back({"hc_q8_read(Q8,apply=1,no_cnt,BIGBLK=0)", true, true, true, false, false});
        modes.push_back({"hc_q8_read(Q8,apply=1,no_q8m,BIGBLK=0)", true, true, false, true, false});
        modes.push_back({"hc_q8_read(Q8,apply=1,no_tail,BIGBLK=0)", true, true, false, false, false});
#ifdef STRATA_BUILD_HC_BIGBLK
        if constexpr (kHasBigBlkGeo) {
            modes.push_back({"hc_q8_read(Q8,apply=1,full,BIGBLK=1)", true, true, true, true, true});
            modes.push_back({"hc_q8_read(Q8,apply=1,no_cnt,BIGBLK=1)", true, true, true, false, true});
            modes.push_back({"hc_q8_read(Q8,apply=1,no_tail,BIGBLK=1)", true, true, false, false, true});
        }
#endif

        // Report compiled HC window scope explicitly (tested vs skipped widths).
        {
            std::string tested_s, skipped_s;
            for (int T : kVerifyWidths) {
                if (T <= K::kFusedGrWideT) {
                    if (!tested_s.empty()) tested_s += ",";
                    tested_s += std::to_string(T);
                } else {
                    if (!skipped_s.empty()) skipped_s += ",";
                    skipped_s += std::to_string(T);
                }
            }
            std::printf("HC Q8 window scope: geometry=%dx%d/%d, kFusedGrMaxT=%d, kFusedGrWideT=%d, tested_T={1,%s}, skipped_T={%s}\n",
                        N, HC, LR, K::kFusedGrMaxT, K::kFusedGrWideT,
                        tested_s.c_str(), skipped_s.empty() ? "none" : skipped_s.c_str());
        }

        const std::vector<uint8_t> kQ8Sentinel(kMaxT * kQ8RowBytes, 0xA5u);

        for (size_t mi = 0; mi < modes.size(); ++mi) {
            const HcModeSpec& ms = modes[mi];
            const bool expect_q8 = ms.use_q8 && ms.pass_q8m && ms.pass_q8cnt;
            KernelStats st_rs{"Qwen4/F1", ms.label + " [rs]"};
            KernelStats st_out{"Qwen4/F1", ms.label + " [R+mix+inj+q8]"};

#ifdef STRATA_BUILD_HC_BIGBLK
            set_env_var("STRATA_HC_Q8_BIGBLK", ms.bigblk_env ? "1" : "0");
#endif
            std::string per_t_rs, per_t_out;
            uint64_t worst_ulp_by_t_rs[9] = {};   // index 0 = T=1 vs stock T=1, 1..8 = kVerifyWidths
            uint64_t worst_ulp_by_t_out[9] = {};
            long long total_fallbacks = 0;
            long long total_inv_slices = 0;
            long long total_bigblk_slices = 0;

            for (StressPattern pat : kPatterns) {
                std::vector<float> hR, hbo, hinj;
                fill_stress_rows(hR, kMaxT * HC, N, pat, 0x4001ULL + mi);
                fill_stress_rows(hbo, kMaxT, N, pat, 0x4002ULL + mi);
                if (pat == StressPattern::Realistic) {
                    for (float& x : hbo) x *= 0.5f;
                }
                fill_stress_rows(hinj, kMaxT, HC, StressPattern::Realistic, 0x4003ULL + mi);
                dbo.upload(hbo);
                dinj.upload(hinj);

                auto make_args = [&](int T, int base_t) {
                    std::vector<K::FusedGrArgs> args(T);
                    for (int k = 0; k < T; ++k) {
                        const int tk = base_t + k;
                        args[k] = K::FusedGrArgs{};
                        args[k].R = dR.ptr + static_cast<size_t>(tk) * D;
                        args[k].R_out = dR.ptr + static_cast<size_t>(tk) * D;
                        args[k].apply = ms.apply;
                        args[k].bo_prev = dbo.ptr + static_cast<size_t>(tk) * N;
                        args[k].inj_prev = dinj.ptr + static_cast<size_t>(tk) * HC;
                        args[k].w_norm = dwn.ptr;
                        args[k].w_down = ms.use_q8 ? nullptr : dwd.ptr;
                        args[k].w_up = ms.use_q8 ? nullptr : dwu.ptr;
                        args[k].w_inject = ms.use_q8 ? nullptr : dwi.ptr;
                        args[k].q8_down = ms.use_q8 ? dq8_down.ptr : nullptr;
                        args[k].q8_up = ms.use_q8 ? dq8_up.ptr : nullptr;
                        args[k].q8_inject = ms.use_q8 ? dq8_inj.ptr : nullptr;
                        args[k].eps = 1e-6f;
                        args[k].lo = dlo.ptr + static_cast<size_t>(tk) * LR;
                        args[k].rs = drs.ptr + static_cast<size_t>(tk) * HC;
                        args[k].inject_out = dio.ptr + static_cast<size_t>(tk) * HC;
                        args[k].mixed = dmix.ptr + static_cast<size_t>(tk) * N;
                        args[k].q8_mixed = ms.pass_q8m ? (dq8m.ptr + static_cast<size_t>(tk) * kQ8RowBytes) : nullptr;
                        args[k].q8_cnt = ms.pass_q8cnt ? dq8cnt.ptr : nullptr;
                    }
                    return args;
                };

                // Reference: unmodified stock fused_gr_read_multi at T=1 for every row t=0..kMaxT-1
                dR.upload(hR);
                drs.zero();
                dio.zero();
                dmix.zero();
                dq8m.upload(kQ8Sentinel);
                for (int t = 0; t < kMaxT; ++t) {
                    if (ms.pass_q8cnt) dq8cnt.zero();
                    auto a1 = make_args(1, t);
                    const bool ref_wrote_q8 = K::fused_gr_read_multi(a1.data(), 1, dxn.ptr, stream);
                    if (ms.use_q8 && ref_wrote_q8 != expect_q8) {
                        record_diff(st_out, 1, pat, DiffRes{1, 1});
                    }
                }
                std::vector<float> ref_rs, ref_R, ref_mix, ref_inj;
                std::vector<uint8_t> ref_q8m;
                drs.download(ref_rs, kMaxT * HC);
                dR.download(ref_R, kMaxT * D);
                dmix.download(ref_mix, kMaxT * N);
                dio.download(ref_inj, kMaxT * HC);
                dq8m.download(ref_q8m, kMaxT * kQ8RowBytes);
                CK_CUDA(cudaStreamSynchronize(stream));

                auto check_width = [&](int T, int slot_idx) {
                    dR.upload(hR);
                    drs.zero();
                    dio.zero();
                    dmix.zero();
                    dq8m.upload(kQ8Sentinel);
                    if (ms.pass_q8cnt) dq8cnt.zero();
                    auto aT = make_args(T, 0);
                    if (ms.use_q8) {
#ifdef STRATA_BUILD_HC_BIGBLK
                        const long long inv0 = K::bigblk::inv_reads();
                        const long long big0 = K::bigblk::reads();
                        bool wrote_q8 = !expect_q8;
                        const bool ran = K::bigblk::try_read(aT.data(), T, dxn.ptr, stream, nullptr, 0, &wrote_q8);
                        const long long dinv = K::bigblk::inv_reads() - inv0;
                        const long long dbig = K::bigblk::reads() - big0;
                        const long long expected_slices = (T + K::kFusedGrMaxT - 1) / K::kFusedGrMaxT;
                        total_inv_slices += dinv;
                        total_bigblk_slices += dbig;
                        if (!ran) {
                            ++total_fallbacks;
                            wrote_q8 = K::fused_gr_read_multi(aT.data(), T, dxn.ptr, stream);
                            record_diff(st_out, T, pat, DiffRes{1, 1});
                        }
                        if (wrote_q8 != expect_q8) {
                            record_diff(st_out, T, pat, DiffRes{1, 1});
                        }
                        if (ms.bigblk_env) {
                            if (dbig != expected_slices || dinv != 0) record_diff(st_out, T, pat, DiffRes{1, 1});
                        } else {
                            if (dinv != expected_slices || dbig != 0) record_diff(st_out, T, pat, DiffRes{1, 1});
                        }
#else
                        K::fused_gr_read_multi(aT.data(), T, dxn.ptr, stream);
#endif
                    } else {
                        K::fused_gr_read_multi(aT.data(), T, dxn.ptr, stream);
                    }
                    std::vector<float> got_rs, got_R, got_mix, got_inj;
                    std::vector<uint8_t> got_q8m;
                    drs.download(got_rs, static_cast<size_t>(T) * HC);
                    dR.download(got_R, static_cast<size_t>(T) * D);
                    dmix.download(got_mix, static_cast<size_t>(T) * N);
                    dio.download(got_inj, static_cast<size_t>(T) * HC);
                    dq8m.download(got_q8m, static_cast<size_t>(T) * kQ8RowBytes);
                    CK_CUDA(cudaStreamSynchronize(stream));

                    DiffRes dr = compare_f32(ref_rs, got_rs, static_cast<size_t>(T) * HC);
                    DiffRes dR_ = compare_f32(ref_R, got_R, static_cast<size_t>(T) * D);
                    DiffRes dm = compare_f32(ref_mix, got_mix, static_cast<size_t>(T) * N);
                    DiffRes di = compare_f32(ref_inj, got_inj, static_cast<size_t>(T) * HC);
                    DiffRes dq{};
                    if (ms.use_q8) {
                        if (expect_q8) {
                            dq = compare_bytes(ref_q8m, got_q8m, static_cast<size_t>(T) * kQ8RowBytes);
                        } else {
                            // Verify q8_mixed buffer was never modified when Q8_1 tail was disabled.
                            dq = compare_bytes(kQ8Sentinel, got_q8m, static_cast<size_t>(T) * kQ8RowBytes);
                        }
                    }
                    DiffRes dcomb{
                        dR_.mismatches + dm.mismatches + di.mismatches + dq.mismatches,
                        std::max(std::max(dR_.max_ulp, dm.max_ulp), std::max(di.max_ulp, dq.max_ulp))};
                    record_diff(st_rs, T, pat, dr);
                    record_diff(st_out, T, pat, dcomb);
                    worst_ulp_by_t_rs[slot_idx] = std::max(worst_ulp_by_t_rs[slot_idx], dr.max_ulp);
                    worst_ulp_by_t_out[slot_idx] = std::max(worst_ulp_by_t_out[slot_idx], dcomb.max_ulp);
                };

                if (ms.use_q8) check_width(1, 0);
                for (int wi = 0; wi < 8; ++wi) {
                    const int T = kVerifyWidths[wi];
                    if (T > K::kFusedGrWideT) continue;
                    check_width(T, wi + 1);
                }
            }
            if (worst_ulp_by_t_rs[0] > 0) per_t_rs += " T1=" + std::to_string(worst_ulp_by_t_rs[0]) + "ulp";
            if (worst_ulp_by_t_out[0] > 0) per_t_out += " T1=" + std::to_string(worst_ulp_by_t_out[0]) + "ulp";
            for (int wi = 0; wi < 8; ++wi) {
                if (worst_ulp_by_t_rs[wi + 1] > 0) {
                    per_t_rs += " T" + std::to_string(kVerifyWidths[wi]) + "=" + std::to_string(worst_ulp_by_t_rs[wi + 1]) + "ulp";
                }
                if (worst_ulp_by_t_out[wi + 1] > 0) {
                    per_t_out += " T" + std::to_string(kVerifyWidths[wi]) + "=" + std::to_string(worst_ulp_by_t_out[wi + 1]) + "ulp";
                }
            }
            if (ms.use_q8 && total_fallbacks > 0) {
                per_t_out += " fallbacks=" + std::to_string(total_fallbacks);
            }
            if (ms.use_q8) {
                std::printf("  path %-42s -> inv_slices=%lld bigblk_slices=%lld fallbacks=%lld\n",
                            ms.label.c_str(), total_inv_slices, total_bigblk_slices, total_fallbacks);
            }
            st_rs.per_t_summary = per_t_rs;
            st_out.per_t_summary = per_t_out;
            all.push_back(st_rs);
            all.push_back(st_out);
        }

#ifdef STRATA_BUILD_HC_BIGBLK
        // Contract check: legacy 6-arg try_read must reject q8_cnt==nullptr without mutating R_out
        // (zero residual double-apply risk), and must accept full windows up to kFusedGrWideT.
        {
            set_env_var("STRATA_HC_Q8_BIGBLK", "0");
            KernelStats st_contract{"Qwen4/F1", "hc_q8_try_read_contract(no_double_apply)"};
            const int T_chk = (K::kFusedGrWideT < kMaxT) ? K::kFusedGrWideT : kMaxT;
            std::vector<float> hR, hbo, hinj;
            fill_stress_rows(hR, T_chk * HC, N, StressPattern::Realistic, 0x4991ULL);
            fill_stress_rows(hbo, T_chk, N, StressPattern::Realistic, 0x4992ULL);
            fill_stress_rows(hinj, T_chk, HC, StressPattern::Realistic, 0x4993ULL);
            dbo.upload(hbo);
            dinj.upload(hinj);
            dR.upload(hR);
            drs.zero(); dio.zero(); dmix.zero(); dq8cnt.zero();
            dq8m.upload(kQ8Sentinel);

            std::vector<K::FusedGrArgs> a(T_chk);
            for (int k = 0; k < T_chk; ++k) {
                a[k].R = dR.ptr + static_cast<size_t>(k) * D;
                a[k].R_out = dR.ptr + static_cast<size_t>(k) * D;
                a[k].apply = true;
                a[k].bo_prev = dbo.ptr + static_cast<size_t>(k) * N;
                a[k].inj_prev = dinj.ptr + static_cast<size_t>(k) * HC;
                a[k].w_norm = dwn.ptr;
                a[k].q8_down = dq8_down.ptr;
                a[k].q8_up = dq8_up.ptr;
                a[k].q8_inject = dq8_inj.ptr;
                a[k].eps = 1e-6f;
                a[k].lo = dlo.ptr + static_cast<size_t>(k) * LR;
                a[k].rs = drs.ptr + static_cast<size_t>(k) * HC;
                a[k].inject_out = dio.ptr + static_cast<size_t>(k) * HC;
                a[k].mixed = dmix.ptr + static_cast<size_t>(k) * N;
                a[k].q8_mixed = dq8m.ptr + static_cast<size_t>(k) * kQ8RowBytes;
                a[k].q8_cnt = nullptr;
            }
            const long long inv0 = K::bigblk::inv_reads();
            const long long big0 = K::bigblk::reads();
            const bool legacy_ok = K::bigblk::try_read(a.data(), T_chk, dxn.ptr, stream);
            std::vector<float> R_after;
            dR.download(R_after, static_cast<size_t>(T_chk) * D);
            CK_CUDA(cudaStreamSynchronize(stream));
            if (legacy_ok || K::bigblk::inv_reads() != inv0 || K::bigblk::reads() != big0) {
                record_diff(st_contract, T_chk, StressPattern::Realistic, DiffRes{1, 1});
            }
            record_diff(st_contract, T_chk, StressPattern::Realistic, compare_f32(hR, R_after, static_cast<size_t>(T_chk) * D));

            // bigblk::read with q8_cnt==nullptr must execute invariant path ONCE, return false, and match stock T=1.
            dR.upload(hR);
            const bool read_q8 = K::bigblk::read(a.data(), T_chk, dxn.ptr, stream);
            std::vector<float> got_R, got_mix;
            dR.download(got_R, static_cast<size_t>(T_chk) * D);
            dmix.download(got_mix, static_cast<size_t>(T_chk) * N);
            CK_CUDA(cudaStreamSynchronize(stream));
            const long long exp_slices = (T_chk + K::kFusedGrMaxT - 1) / K::kFusedGrMaxT;
            if (read_q8 || K::bigblk::inv_reads() != inv0 + exp_slices) {
                record_diff(st_contract, T_chk, StressPattern::Realistic, DiffRes{1, 1});
            }
            // Reference stock T=1
            dR.upload(hR);
            dmix.zero();
            for (int t = 0; t < T_chk; ++t) {
                K::FusedGrArgs a1 = a[t];
                K::fused_gr_read_multi(&a1, 1, dxn.ptr, stream);
            }
            std::vector<float> ref_R, ref_mix;
            dR.download(ref_R, static_cast<size_t>(T_chk) * D);
            dmix.download(ref_mix, static_cast<size_t>(T_chk) * N);
            CK_CUDA(cudaStreamSynchronize(stream));
            record_diff(st_contract, T_chk, StressPattern::Realistic, compare_f32(ref_R, got_R, static_cast<size_t>(T_chk) * D));
            record_diff(st_contract, T_chk, StressPattern::Realistic, compare_f32(ref_mix, got_mix, static_cast<size_t>(T_chk) * N));

            // Legacy 6-arg try_read with full Q8_1 contract across full T_chk window must succeed and return true.
            dR.upload(hR);
            dq8cnt.zero();
            for (int k = 0; k < T_chk; ++k) a[k].q8_cnt = dq8cnt.ptr;
            const bool legacy_full_ok = K::bigblk::try_read(a.data(), T_chk, dxn.ptr, stream);
            dR.download(got_R, static_cast<size_t>(T_chk) * D);
            CK_CUDA(cudaStreamSynchronize(stream));
            if (!legacy_full_ok) {
                record_diff(st_contract, T_chk, StressPattern::Realistic, DiffRes{1, 1});
            }
            record_diff(st_contract, T_chk, StressPattern::Realistic, compare_f32(ref_R, got_R, static_cast<size_t>(T_chk) * D));
            all.push_back(st_contract);
        }
        set_env_var("STRATA_HC_Q8_BIGBLK", "0");
#endif
    }

    // 1.7 native_ple_postops (T=1) vs native_ple_postops_batch & batch_snap (T=2..16)
    {
        constexpr int N = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
        constexpr int HC = static_cast<int>(strata::core::kCompiledGeometry.hc);
        constexpr int D = HC * N;
        constexpr int HIST = 9;
        KernelStats st_batch{"Qwen4/F1", "native_ple_postops_batch(N=" + std::to_string(N) + ")"};
        KernelStats st_snap{"Qwen4/F1", "native_ple_postops_batch_snap(N=" + std::to_string(N) + ")"};

        std::vector<float> hnk, hnq, hnc, hc_f32;
        fill_weights(hnk, D, 0x5001ULL);
        fill_weights(hnq, D, 0x5002ULL);
        fill_weights(hnc, D, 0x5003ULL);
        fill_stress_rows(hc_f32, 4, D, StressPattern::Realistic, 0x5004ULL);
        std::vector<uint16_t> hc_f16(4 * D);
        for (size_t i = 0; i < hc_f16.size(); ++i) {
            hc_f16[i] = __half_as_ushort(__float2half_rn(hc_f32[i] * 0.25f));
        }
        DevBuf<float> dnk(D), dnq(D), dnc(D);
        DevBuf<uint16_t> dconv_w(4 * D);
        dnk.upload(hnk); dnq.upload(hnq); dnc.upload(hnc); dconv_w.upload(hc_f16);
        K::PleWeights pw{};
        pw.norm_key = dnk.ptr;
        pw.norm_query = dnq.ptr;
        pw.norm_conv = dnc.ptr;
        pw.conv1d_f16 = dconv_w.ptr;

        DevBuf<float> dkey_in(kMaxT * D), dhid_in(kMaxT * D), dval(kMaxT * N);
        DevBuf<float> dhist(HIST * D), dqnorm(kMaxT * D), dgated(kMaxT * D), dgate(kMaxT * HC);
        DevBuf<float> dconv(D), dsnap(kMaxT * HIST * D);
        DevBuf<float> dkey_ref(D), dhid_ref(D);

        for (StressPattern pat : kPatterns) {
            std::vector<float> hkey, hhid, hval, hhist0;
            fill_stress_rows(hkey, kMaxT * HC, N, pat, 0x5101ULL);
            fill_stress_rows(hhid, kMaxT * HC, N, pat, 0x5102ULL);
            fill_stress_rows(hval, kMaxT, N, pat, 0x5103ULL);
            fill_stress_rows(hhist0, HIST, D, StressPattern::Realistic, 0x5104ULL);
            if (pat == StressPattern::LongContext || pat == StressPattern::IllConditioned) {
                for (float& x : hhist0) x *= 0.1f;
            }
            dval.upload(hval);

            // Reference: T=1 native_ple_postops stepped sequentially with history shift
            dhist.upload(hhist0);
            std::vector<float> ref_key(kMaxT * D), ref_hid(kMaxT * D);
            for (int t = 0; t < kMaxT; ++t) {
                CK_CUDA(cudaMemcpyAsync(dkey_in.ptr, hkey.data() + static_cast<size_t>(t) * D, D * 4, cudaMemcpyHostToDevice, stream));
                CK_CUDA(cudaMemcpyAsync(dhid_in.ptr, hhid.data() + static_cast<size_t>(t) * D, D * 4, cudaMemcpyHostToDevice, stream));
                K::NativePlePostopsBuffers b{};
                b.key = dkey_ref.ptr;
                b.query = dqnorm.ptr;
                b.gate = dgate.ptr;
                b.gated = dgated.ptr;
                b.normalized = dqnorm.ptr;
                b.conv = dconv.ptr;
                b.result = dhid_ref.ptr;
                K::native_ple_postops(dkey_in.ptr, dhid_in.ptr, dval.ptr + static_cast<size_t>(t) * N,
                                      dhist.ptr, pw, b, stream);
                CK_CUDA(cudaMemcpyAsync(ref_key.data() + static_cast<size_t>(t) * D, dkey_ref.ptr, D * 4, cudaMemcpyDeviceToHost, stream));
                CK_CUDA(cudaMemcpyAsync(ref_hid.data() + static_cast<size_t>(t) * D, dhid_ref.ptr, D * 4, cudaMemcpyDeviceToHost, stream));
                // Advance history [9, D] -> shift rows 1..8 down to 0..7, copy normalized to row 8
                // Note: native_ple_postops_batch history layout is [D, 9] (channel-major); check norm keys directly via key_out!
                // Comparing normalized `key` output directly isolates rms_rep_kernel vs native_gr_rms_norm_weighted
                // without any history layout dependence!
            }
            CK_CUDA(cudaStreamSynchronize(stream));

            for (int T : kVerifyWidths) {
                dkey_in.upload(hkey);
                dhid_in.upload(hhid);
                dhist.upload(hhist0);
                K::native_ple_postops_batch(dkey_in.ptr, dhid_in.ptr, dval.ptr, dhist.ptr, pw,
                                            dqnorm.ptr, dgated.ptr, dgate.ptr, T, stream);
                std::vector<float> got_key;
                dkey_in.download(got_key, static_cast<size_t>(T) * D);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st_batch, T, pat, compare_f32(ref_key, got_key, static_cast<size_t>(T) * D));

                dkey_in.upload(hkey);
                dhid_in.upload(hhid);
                dhist.upload(hhist0);
                K::native_ple_postops_batch_snap(dkey_in.ptr, dhid_in.ptr, dval.ptr, dhist.ptr, pw,
                                                 dqnorm.ptr, dgated.ptr, dgate.ptr, T, dsnap.ptr, stream);
                dkey_in.download(got_key, static_cast<size_t>(T) * D);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st_snap, T, pat, compare_f32(ref_key, got_key, static_cast<size_t>(T) * D));
            }
        }
        all.push_back(st_batch);
        all.push_back(st_snap);
    }

#ifdef STRATA_RMSNORM_TEST_HAS_PREFILL
    // 1.8 prefill::gr_norm & prefill::gr_norm_rs
    {
        constexpr int N = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
        constexpr int HC = static_cast<int>(strata::core::kCompiledGeometry.hc);
        constexpr int D = HC * N;
        KernelStats st_gn{"Qwen4/F1", "prefill::gr_norm(N=" + std::to_string(N) + ")"};
        KernelStats st_rs{"Qwen4/F1", "prefill::gr_norm_rs(N=" + std::to_string(N) + ")"};
        std::vector<float> hw;
        fill_weights(hw, D, 0x6001ULL);
        DevBuf<float> dw(D), dR(kMaxT * D), dxn(kMaxT * D), drs(kMaxT * HC);
        DevBuf<uint16_t> dxn16(kMaxT * D);
        dw.upload(hw);
        for (StressPattern pat : kPatterns) {
            std::vector<float> hR;
            fill_stress_rows(hR, kMaxT * HC, N, pat, 0x6002ULL);
            dR.upload(hR);
            std::vector<float> ref_xn(kMaxT * D), ref_rs(kMaxT * HC);
            std::vector<uint16_t> ref_x16(kMaxT * D);
            for (int t = 0; t < kMaxT; ++t) {
                strata::prefill::gr_norm(dR.ptr + static_cast<size_t>(t) * D, dw.ptr, 1e-6f,
                                         dxn.ptr + static_cast<size_t>(t) * D,
                                         dxn16.ptr + static_cast<size_t>(t) * D, 1, stream);
                strata::prefill::gr_norm_rs(dR.ptr + static_cast<size_t>(t) * D, dw.ptr, 1e-6f,
                                            drs.ptr + static_cast<size_t>(t) * HC,
                                            dxn16.ptr + static_cast<size_t>(t) * D, 1, stream);
            }
            dxn.download(ref_xn, kMaxT * D);
            drs.download(ref_rs, kMaxT * HC);
            dxn16.download(ref_x16, kMaxT * D);
            CK_CUDA(cudaStreamSynchronize(stream));
            for (int T : kVerifyWidths) {
                dxn.zero(); dxn16.zero(); drs.zero();
                strata::prefill::gr_norm(dR.ptr, dw.ptr, 1e-6f, dxn.ptr, dxn16.ptr, T, stream);
                std::vector<float> got_xn, got_rs;
                std::vector<uint16_t> got_x16;
                dxn.download(got_xn, static_cast<size_t>(T) * D);
                strata::prefill::gr_norm_rs(dR.ptr, dw.ptr, 1e-6f, drs.ptr, dxn16.ptr, T, stream);
                drs.download(got_rs, static_cast<size_t>(T) * HC);
                dxn16.download(got_x16, static_cast<size_t>(T) * D);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st_gn, T, pat, compare_f32(ref_xn, got_xn, static_cast<size_t>(T) * D));
                DiffRes d1 = compare_f32(ref_rs, got_rs, static_cast<size_t>(T) * HC);
                DiffRes d2 = compare_bf16(ref_x16, got_x16, static_cast<size_t>(T) * D);
                record_diff(st_rs, T, pat, DiffRes{d1.mismatches + d2.mismatches, std::max(d1.max_ulp, d2.max_ulp)});
            }
        }
        all.push_back(st_gn);
        all.push_back(st_rs);
    }
#endif
}

// ============================================================================
// Family 2: Muse-Glimmer-1.5-30B (glimmer_kernels.cuh + glimmer/sm86)
// ============================================================================

static void run_family2_tests(cudaStream_t stream, std::vector<KernelStats>& all) {
    namespace GK = strata::glimmer::kernels;
    constexpr int kMaxT = 16;

    // 2.1 launch_rmsnorm & launch_rmsnorm_q8_1 (including T=1 q8_1 vs T=2..16 fp32 dispatch!)
    for (int H : {3072, 6656}) {
        KernelStats st_fp{"Glimmer/F2", "launch_rmsnorm(H=" + std::to_string(H) + ")"};
        KernelStats st_q8{"Glimmer/F2", "launch_rmsnorm_q8_1(H=" + std::to_string(H) + ")"};
        KernelStats st_x{"Glimmer/F2", "rmsnorm_q8_1(T=1) vs rmsnorm(T=2..16,H=" + std::to_string(H) + ")"};

        std::vector<float> hw;
        fill_weights(hw, H, 0x7001ULL + H);
        DevBuf<float> dw(H), dx(kMaxT * H), dy(kMaxT * H);
        DevBuf<GK::Q81BlockRaw> dq8(static_cast<size_t>(kMaxT) * (H / 32));
        dw.upload(hw);

        for (StressPattern pat : kPatterns) {
            std::vector<float> hx;
            fill_stress_rows(hx, kMaxT, H, pat, 0x7101ULL + H);
            dx.upload(hx);

            std::vector<float> ref_fp(kMaxT * H), ref_q8_fp(kMaxT * H);
            std::vector<uint8_t> ref_q8_bytes(static_cast<size_t>(kMaxT) * (H / 32) * sizeof(GK::Q81BlockRaw));
            for (int t = 0; t < kMaxT; ++t) {
                GK::launch_rmsnorm(dx.ptr + static_cast<size_t>(t) * H, dw.ptr,
                                   dy.ptr + static_cast<size_t>(t) * H, 1, H, 1e-5f, stream);
            }
            dy.download(ref_fp, kMaxT * H);
            for (int t = 0; t < kMaxT; ++t) {
                GK::launch_rmsnorm_q8_1(dx.ptr + static_cast<size_t>(t) * H, dw.ptr,
                                        dy.ptr + static_cast<size_t>(t) * H,
                                        dq8.ptr + static_cast<size_t>(t) * (H / 32), 1, H, 1e-5f, stream);
            }
            dy.download(ref_q8_fp, kMaxT * H);
            CK_CUDA(cudaMemcpyAsync(ref_q8_bytes.data(), dq8.ptr, ref_q8_bytes.size(), cudaMemcpyDeviceToHost, stream));
            CK_CUDA(cudaStreamSynchronize(stream));

            for (int T : kVerifyWidths) {
                const size_t nT = static_cast<size_t>(T) * H;
                dy.zero();
                GK::launch_rmsnorm(dx.ptr, dw.ptr, dy.ptr, T, H, 1e-5f, stream);
                std::vector<float> got_fp;
                dy.download(got_fp, nT);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st_fp, T, pat, compare_f32(ref_fp, got_fp, nT));
                record_diff(st_x, T, pat, compare_f32(ref_q8_fp, got_fp, nT));

                dy.zero(); dq8.zero();
                GK::launch_rmsnorm_q8_1(dx.ptr, dw.ptr, dy.ptr, dq8.ptr, T, H, 1e-5f, stream);
                std::vector<float> got_q8_fp;
                const size_t qb = static_cast<size_t>(T) * (H / 32) * sizeof(GK::Q81BlockRaw);
                std::vector<uint8_t> got_q8_bytes(qb);
                dy.download(got_q8_fp, nT);
                CK_CUDA(cudaMemcpyAsync(got_q8_bytes.data(), dq8.ptr, qb, cudaMemcpyDeviceToHost, stream));
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes df = compare_f32(ref_q8_fp, got_q8_fp, nT);
                DiffRes db = compare_bytes(ref_q8_bytes, got_q8_bytes, qb);
                record_diff(st_q8, T, pat, DiffRes{df.mismatches + db.mismatches, std::max(df.max_ulp, db.max_ulp)});
            }
        }
        all.push_back(st_fp);
        all.push_back(st_q8);
        all.push_back(st_x);
    }

    // 2.2 launch_residual_rmsnorm & launch_residual_rmsnorm_q8_1 (and cross-path T=1 q8_1 vs T=2..16 fp32!)
    {
        constexpr int H = 6656;
        KernelStats st_fp{"Glimmer/F2", "launch_residual_rmsnorm(H=6656)"};
        KernelStats st_q8{"Glimmer/F2", "launch_residual_rmsnorm_q8_1(H=6656)"};
        KernelStats st_x{"Glimmer/F2", "res_rmsnorm_q8_1(T=1) vs res_rmsnorm(T=2..16)"};
        std::vector<float> hpw, hnw;
        fill_weights(hpw, H, 0x7201ULL);
        fill_weights(hnw, H, 0x7202ULL);
        DevBuf<float> dpw(H), dnw(H), dres(kMaxT * H), dbr(kMaxT * H), dy(kMaxT * H);
        DevBuf<GK::Q81BlockRaw> dq8(static_cast<size_t>(kMaxT) * (H / 32));
        dpw.upload(hpw);
        dnw.upload(hnw);

        for (StressPattern pat : kPatterns) {
            std::vector<float> hres, hbr;
            fill_stress_rows(hres, kMaxT, H, pat, 0x7203ULL);
            fill_stress_rows(hbr, kMaxT, H, pat, 0x7204ULL);
            dbr.upload(hbr);

            // T=1 fp32 ref
            dres.upload(hres);
            for (int t = 0; t < kMaxT; ++t) {
                GK::launch_residual_rmsnorm(dres.ptr + static_cast<size_t>(t) * H,
                                            dbr.ptr + static_cast<size_t>(t) * H,
                                            dpw.ptr, dnw.ptr, dy.ptr + static_cast<size_t>(t) * H,
                                            1, H, 1e-8f, 1e-5f, stream);
            }
            std::vector<float> ref_fp_res, ref_fp_y;
            dres.download(ref_fp_res, kMaxT * H);
            dy.download(ref_fp_y, kMaxT * H);

            // T=1 q8_1 ref
            dres.upload(hres);
            for (int t = 0; t < kMaxT; ++t) {
                GK::launch_residual_rmsnorm_q8_1(dres.ptr + static_cast<size_t>(t) * H,
                                                 dbr.ptr + static_cast<size_t>(t) * H,
                                                 dpw.ptr, dnw.ptr, dy.ptr + static_cast<size_t>(t) * H,
                                                 dq8.ptr + static_cast<size_t>(t) * (H / 32),
                                                 1, H, 1e-8f, 1e-5f, stream);
            }
            std::vector<float> ref_q8_res, ref_q8_y;
            dres.download(ref_q8_res, kMaxT * H);
            dy.download(ref_q8_y, kMaxT * H);
            std::vector<uint8_t> ref_q8_b(static_cast<size_t>(kMaxT) * (H / 32) * sizeof(GK::Q81BlockRaw));
            CK_CUDA(cudaMemcpyAsync(ref_q8_b.data(), dq8.ptr, ref_q8_b.size(), cudaMemcpyDeviceToHost, stream));
            CK_CUDA(cudaStreamSynchronize(stream));

            for (int T : kVerifyWidths) {
                const size_t nT = static_cast<size_t>(T) * H;
                dres.upload(hres); dy.zero();
                GK::launch_residual_rmsnorm(dres.ptr, dbr.ptr, dpw.ptr, dnw.ptr, dy.ptr,
                                            T, H, 1e-8f, 1e-5f, stream);
                std::vector<float> got_res, got_y;
                dres.download(got_res, nT);
                dy.download(got_y, nT);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes d1 = compare_f32(ref_fp_res, got_res, nT);
                DiffRes d2 = compare_f32(ref_fp_y, got_y, nT);
                record_diff(st_fp, T, pat, DiffRes{d1.mismatches + d2.mismatches, std::max(d1.max_ulp, d2.max_ulp)});
                DiffRes dx1 = compare_f32(ref_q8_res, got_res, nT);
                DiffRes dx2 = compare_f32(ref_q8_y, got_y, nT);
                record_diff(st_x, T, pat, DiffRes{dx1.mismatches + dx2.mismatches, std::max(dx1.max_ulp, dx2.max_ulp)});

                dres.upload(hres); dy.zero(); dq8.zero();
                GK::launch_residual_rmsnorm_q8_1(dres.ptr, dbr.ptr, dpw.ptr, dnw.ptr, dy.ptr, dq8.ptr,
                                                 T, H, 1e-8f, 1e-5f, stream);
                dres.download(got_res, nT);
                dy.download(got_y, nT);
                const size_t qb = static_cast<size_t>(T) * (H / 32) * sizeof(GK::Q81BlockRaw);
                std::vector<uint8_t> got_b(qb);
                CK_CUDA(cudaMemcpyAsync(got_b.data(), dq8.ptr, qb, cudaMemcpyDeviceToHost, stream));
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes dq1 = compare_f32(ref_q8_res, got_res, nT);
                DiffRes dq2 = compare_f32(ref_q8_y, got_y, nT);
                DiffRes dq3 = compare_bytes(ref_q8_b, got_b, qb);
                record_diff(st_q8, T, pat, DiffRes{dq1.mismatches + dq2.mismatches + dq3.mismatches,
                                                   std::max({dq1.max_ulp, dq2.max_ulp, dq3.max_ulp})});
            }
        }
        all.push_back(st_fp);
        all.push_back(st_q8);
        all.push_back(st_x);
    }

    // 2.3 launch_dflash_conv_add_rmsnorm_q8_1 (H=3072)
    //     2-tap causal conv uses branch[b - 1], so compare prefix [0..T-1] across T in {1,2,3,4,6,7,8,15}
    //     against the full T=16 launch (same causal predecessor for every row b).
    {
        constexpr int H = 3072;
        KernelStats st{"Glimmer/F2", "launch_dflash_conv_add_rmsnorm_q8_1(H=3072)"};
        std::vector<float> hbase, hnw;
        fill_weights(hbase, 4 * H, 0x7301ULL);
        fill_weights(hnw, H, 0x7302ULL);
        DevBuf<float> dbase(4 * H), dnw(H), dx(kMaxT * H), dbr(kMaxT * H), ddel(kMaxT * 1664), dy(kMaxT * H);
        dbase.upload(hbase); dnw.upload(hnw);
        static constexpr int kPrefixT[] = {1, 2, 3, 4, 6, 7, 8, 15};
        for (StressPattern pat : kPatterns) {
            std::vector<float> hx, hbr, hdel;
            fill_stress_rows(hx, kMaxT, H, pat, 0x7303ULL);
            fill_stress_rows(hbr, kMaxT, H, pat, 0x7304ULL);
            fill_stress_rows(hdel, kMaxT, 1664, StressPattern::Realistic, 0x7305ULL);
            dbr.upload(hbr); ddel.upload(hdel);
            dx.upload(hx); dy.zero();
            GK::launch_dflash_conv_add_rmsnorm_q8_1(dx.ptr, dbr.ptr, ddel.ptr, dbase.ptr, dnw.ptr,
                                                    dy.ptr, nullptr, kMaxT, H, 1, 1e-5f, stream, 0);
            std::vector<float> ref_x, ref_y;
            dx.download(ref_x, kMaxT * H);
            dy.download(ref_y, kMaxT * H);
            CK_CUDA(cudaStreamSynchronize(stream));
            for (int T : kPrefixT) {
                const size_t nT = static_cast<size_t>(T) * H;
                dx.upload(hx); dy.zero();
                GK::launch_dflash_conv_add_rmsnorm_q8_1(dx.ptr, dbr.ptr, ddel.ptr, dbase.ptr, dnw.ptr,
                                                        dy.ptr, nullptr, T, H, 1, 1e-5f, stream, 0);
                std::vector<float> got_x, got_y;
                dx.download(got_x, nT);
                dy.download(got_y, nT);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes d1 = compare_f32(ref_x, got_x, nT);
                DiffRes d2 = compare_f32(ref_y, got_y, nT);
                record_diff(st, T, pat, DiffRes{d1.mismatches + d2.mismatches, std::max(d1.max_ulp, d2.max_ulp)});
            }
        }
        all.push_back(st);
    }

#ifdef STRATA_RMSNORM_TEST_HAS_GLIMMER86
    // 2.4 glimmer/sm86: glimmer::target::norm (float_norm & residual_norm<false,true>) + glimmer::gguf::Compute::norm
    {
        constexpr int H = 6656;
        constexpr int GROUPS = H / 256;
        KernelStats st_flt{"Glimmer86/F2", "glimmer::target::norm(float_norm,H=6656)"};
        KernelStats st_qnt{"Glimmer86/F2", "glimmer::target::norm(quant_res,H=6656)"};
        KernelStats st_gguf{"Glimmer86/F2", "glimmer::gguf::Compute::norm(H=6656)"};

        std::vector<float> hpost_f, hpre_f;
        fill_weights(hpost_f, H, 0x7401ULL);
        fill_weights(hpre_f, H, 0x7402ULL);
        DevBuf<uint16_t> dpost(H), dpre(H), dres(kMaxT * H), dbr(kMaxT * H), dout(kMaxT * H);
        dpost.upload(to_bf16_vec(hpost_f));
        dpre.upload(to_bf16_vec(hpre_f));
        DevBuf<signed char> dqa(kMaxT * H);
        DevBuf<half> dqsc(kMaxT);
        DevBuf<int> dqsum(kMaxT * GROUPS);
        DevBuf<uint8_t> dgg_scr(4 * 1024 * 1024);
        glimmer::gguf::Compute gg_comp(stream);

        for (StressPattern pat : kPatterns) {
            std::vector<float> hres_f, hbr_f;
            fill_stress_rows(hres_f, kMaxT, H, pat, 0x7403ULL);
            fill_stress_rows(hbr_f, kMaxT, H, pat, 0x7404ULL);
            auto hres = to_bf16_vec(hres_f);
            auto hbr = to_bf16_vec(hbr_f);
            dbr.upload(hbr);

            // (a) float_norm path
            glimmer::target::Quant q_none{nullptr, nullptr, nullptr, nullptr, 0};
            dres.upload(hres); dout.zero();
            for (int t = 0; t < kMaxT; ++t) {
                glimmer::target::norm(1, reinterpret_cast<__nv_bfloat16*>(dres.ptr) + static_cast<size_t>(t) * H,
                                      reinterpret_cast<const __nv_bfloat16*>(dbr.ptr) + static_cast<size_t>(t) * H,
                                      reinterpret_cast<const __nv_bfloat16*>(dpost.ptr),
                                      reinterpret_cast<const __nv_bfloat16*>(dpre.ptr),
                                      reinterpret_cast<__nv_bfloat16*>(dout.ptr) + static_cast<size_t>(t) * H,
                                      q_none, false, stream);
            }
            std::vector<uint16_t> ref_f_res, ref_f_out;
            dres.download(ref_f_res, kMaxT * H);
            dout.download(ref_f_out, kMaxT * H);

            // (b) quantized residual_norm<false,true> path
            dres.upload(hres); dout.zero(); dqa.zero(); dqsc.zero(); dqsum.zero();
            for (int t = 0; t < kMaxT; ++t) {
                glimmer::target::Quant q1{dqa.ptr + static_cast<size_t>(t) * H,
                                          dqsc.ptr + t,
                                          dqsum.ptr + static_cast<size_t>(t) * GROUPS,
                                          nullptr, 0};
                glimmer::target::norm(1, reinterpret_cast<__nv_bfloat16*>(dres.ptr) + static_cast<size_t>(t) * H,
                                      reinterpret_cast<const __nv_bfloat16*>(dbr.ptr) + static_cast<size_t>(t) * H,
                                      reinterpret_cast<const __nv_bfloat16*>(dpost.ptr),
                                      reinterpret_cast<const __nv_bfloat16*>(dpre.ptr),
                                      reinterpret_cast<__nv_bfloat16*>(dout.ptr) + static_cast<size_t>(t) * H,
                                      q1, false, stream);
            }
            std::vector<uint16_t> ref_q_res, ref_q_out;
            std::vector<signed char> ref_qa;
            dres.download(ref_q_res, kMaxT * H);
            dout.download(ref_q_out, kMaxT * H);
            dqa.download(ref_qa, kMaxT * H);

            // (c) gguf::Compute::norm
            dres.upload(hres); dout.zero();
            for (int t = 0; t < kMaxT; ++t) {
                gg_comp.norm(1, reinterpret_cast<__nv_bfloat16*>(dres.ptr) + static_cast<size_t>(t) * H,
                             reinterpret_cast<const __nv_bfloat16*>(dbr.ptr) + static_cast<size_t>(t) * H,
                             reinterpret_cast<const __nv_bfloat16*>(dpost.ptr),
                             reinterpret_cast<const __nv_bfloat16*>(dpre.ptr),
                             reinterpret_cast<__nv_bfloat16*>(dout.ptr) + static_cast<size_t>(t) * H,
                             false, dgg_scr.ptr, stream);
            }
            std::vector<uint16_t> ref_g_res, ref_g_out;
            dres.download(ref_g_res, kMaxT * H);
            dout.download(ref_g_out, kMaxT * H);
            CK_CUDA(cudaStreamSynchronize(stream));

            for (int T : kVerifyWidths) {
                const size_t nT = static_cast<size_t>(T) * H;
                // float_norm
                dres.upload(hres); dout.zero();
                glimmer::target::norm(T, reinterpret_cast<__nv_bfloat16*>(dres.ptr),
                                      reinterpret_cast<const __nv_bfloat16*>(dbr.ptr),
                                      reinterpret_cast<const __nv_bfloat16*>(dpost.ptr),
                                      reinterpret_cast<const __nv_bfloat16*>(dpre.ptr),
                                      reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                                      q_none, false, stream);
                std::vector<uint16_t> got_res, got_out;
                dres.download(got_res, nT); dout.download(got_out, nT);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes df1 = compare_bf16(ref_f_res, got_res, nT);
                DiffRes df2 = compare_bf16(ref_f_out, got_out, nT);
                record_diff(st_flt, T, pat, DiffRes{df1.mismatches + df2.mismatches, std::max(df1.max_ulp, df2.max_ulp)});

                // quant_res
                dres.upload(hres); dout.zero(); dqa.zero(); dqsc.zero(); dqsum.zero();
                glimmer::target::Quant qT{dqa.ptr, dqsc.ptr, dqsum.ptr, nullptr, 0};
                glimmer::target::norm(T, reinterpret_cast<__nv_bfloat16*>(dres.ptr),
                                      reinterpret_cast<const __nv_bfloat16*>(dbr.ptr),
                                      reinterpret_cast<const __nv_bfloat16*>(dpost.ptr),
                                      reinterpret_cast<const __nv_bfloat16*>(dpre.ptr),
                                      reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                                      qT, false, stream);
                std::vector<signed char> got_qa;
                dres.download(got_res, nT); dout.download(got_out, nT); dqa.download(got_qa, nT);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes dq1 = compare_bf16(ref_q_res, got_res, nT);
                DiffRes dq2 = compare_bf16(ref_q_out, got_out, nT);
                size_t qa_mm = 0;
                for (size_t i = 0; i < nT; ++i) if (ref_qa[i] != got_qa[i]) ++qa_mm;
                record_diff(st_qnt, T, pat, DiffRes{dq1.mismatches + dq2.mismatches + qa_mm,
                                                    std::max<uint64_t>({dq1.max_ulp, dq2.max_ulp, qa_mm ? 1ULL : 0ULL})});

                // gguf::Compute::norm (by contract only supports m=1 and m=16)
                if (T == 16) {
                    dres.upload(hres); dout.zero();
                    gg_comp.norm(T, reinterpret_cast<__nv_bfloat16*>(dres.ptr),
                                 reinterpret_cast<const __nv_bfloat16*>(dbr.ptr),
                                 reinterpret_cast<const __nv_bfloat16*>(dpost.ptr),
                                 reinterpret_cast<const __nv_bfloat16*>(dpre.ptr),
                                 reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                                 false, dgg_scr.ptr, stream);
                    dres.download(got_res, nT); dout.download(got_out, nT);
                    CK_CUDA(cudaStreamSynchronize(stream));
                    DiffRes dg1 = compare_bf16(ref_g_res, got_res, nT);
                    DiffRes dg2 = compare_bf16(ref_g_out, got_out, nT);
                    record_diff(st_gguf, T, pat, DiffRes{dg1.mismatches + dg2.mismatches, std::max(dg1.max_ulp, dg2.max_ulp)});
                }
            }
        }
        all.push_back(st_flt);
        all.push_back(st_qnt);
        all.push_back(st_gguf);
    }
#endif
}

// ============================================================================
// Family 3: Inkling-2-Mini (ink_kernels.cuh + downstream/inkling/residual.cuh)
// ============================================================================

static void run_family3_tests(cudaStream_t stream, std::vector<KernelStats>& all) {
    namespace IK = strata::ink;
    constexpr int kMaxT = 16;
    constexpr int D = IK::kInkHidden;  // 2304

    // 3.1 k_ink_embed_norm (F32 & BF16) + k_ink_rms_norm + k_ink_rms_norm_3x + k_ink_ctrl_cat_rms
    {
        KernelStats st_emb{"Inkling2/F3", "k_ink_embed_norm(D=2304,F32)"};
        KernelStats st_rms{"Inkling2/F3", "k_ink_rms_norm(D=2304)"};
        KernelStats st_3x{"Inkling2/F3", "k_ink_rms_norm_3x(D=2304)"};
        KernelStats st_cat{"Inkling2/F3", "k_ink_ctrl_cat_rms(D=2304)"};

        std::vector<float> hw0, hw1, hw2;
        fill_weights(hw0, D, 0x8001ULL);
        fill_weights(hw1, D, 0x8002ULL);
        fill_weights(hw2, D, 0x8003ULL);
        std::vector<int32_t> hids(kMaxT);
        for (int t = 0; t < kMaxT; ++t) hids[t] = t;

        DevBuf<float> dw0(D), dw1(D), dw2(D), dx0(kMaxT * D), dx1(kMaxT * D), dx2(kMaxT * D);
        DevBuf<float> dy(kMaxT * D), dcat(kMaxT * 2 * D);
        DevBuf<int32_t> dids(kMaxT);
        dw0.upload(hw0); dw1.upload(hw1); dw2.upload(hw2); dids.upload(hids);

        for (StressPattern pat : kPatterns) {
            std::vector<float> hx0, hx1, hx2;
            fill_stress_rows(hx0, kMaxT, D, pat, 0x8101ULL);
            fill_stress_rows(hx1, kMaxT, D, pat, 0x8102ULL);
            fill_stress_rows(hx2, kMaxT, D, pat, 0x8103ULL);

            // embed_norm T=1 ref
            dx0.upload(hx0); dy.zero();
            for (int t = 0; t < kMaxT; ++t) {
                IK::k_ink_embed_norm<<<1, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(dx0.ptr), IK::FMT_F32, dw0.ptr,
                    dids.ptr + t, nullptr, nullptr, dy.ptr + static_cast<size_t>(t) * D, 1, D);
            }
            std::vector<float> ref_emb;
            dy.download(ref_emb, kMaxT * D);

            // k_ink_rms_norm T=1 ref
            dy.zero();
            for (int t = 0; t < kMaxT; ++t) {
                IK::k_ink_rms_norm<<<1, 256, 0, stream>>>(
                    dx0.ptr + static_cast<size_t>(t) * D, dw0.ptr,
                    dy.ptr + static_cast<size_t>(t) * D, nullptr, 1, D);
            }
            std::vector<float> ref_rms;
            dy.download(ref_rms, kMaxT * D);

            // k_ink_rms_norm_3x T=1 ref
            dx0.upload(hx0); dx1.upload(hx1); dx2.upload(hx2);
            for (int t = 0; t < kMaxT; ++t) {
                IK::k_ink_rms_norm_3x<<<dim3(1, 3), 256, 0, stream>>>(
                    dx0.ptr + static_cast<size_t>(t) * D,
                    dx1.ptr + static_cast<size_t>(t) * D,
                    dx2.ptr + static_cast<size_t>(t) * D,
                    dw0.ptr, dw1.ptr, dw2.ptr, 1, D);
            }
            std::vector<float> ref_3x0, ref_3x1, ref_3x2;
            dx0.download(ref_3x0, kMaxT * D);
            dx1.download(ref_3x1, kMaxT * D);
            dx2.download(ref_3x2, kMaxT * D);

            // k_ink_ctrl_cat_rms T=1 ref
            dx0.upload(hx0); dx1.upload(hx1); dcat.zero();
            for (int t = 0; t < kMaxT; ++t) {
                IK::k_ink_ctrl_cat_rms<<<1, 256, 0, stream>>>(
                    dx0.ptr + static_cast<size_t>(t) * D,
                    dx1.ptr + static_cast<size_t>(t) * D,
                    dcat.ptr + static_cast<size_t>(t) * 2 * D, 1, D);
            }
            std::vector<float> ref_cat;
            dcat.download(ref_cat, kMaxT * 2 * D);
            CK_CUDA(cudaStreamSynchronize(stream));

            for (int T : kVerifyWidths) {
                const size_t nT = static_cast<size_t>(T) * D;
                dx0.upload(hx0); dy.zero();
                IK::k_ink_embed_norm<<<T, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(dx0.ptr), IK::FMT_F32, dw0.ptr,
                    dids.ptr, nullptr, nullptr, dy.ptr, T, D);
                std::vector<float> got;
                dy.download(got, nT);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st_emb, T, pat, compare_f32(ref_emb, got, nT));

                dy.zero();
                IK::k_ink_rms_norm<<<T, 256, 0, stream>>>(dx0.ptr, dw0.ptr, dy.ptr, nullptr, T, D);
                dy.download(got, nT);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st_rms, T, pat, compare_f32(ref_rms, got, nT));

                dx0.upload(hx0); dx1.upload(hx1); dx2.upload(hx2);
                IK::k_ink_rms_norm_3x<<<dim3(T, 3), 256, 0, stream>>>(
                    dx0.ptr, dx1.ptr, dx2.ptr, dw0.ptr, dw1.ptr, dw2.ptr, T, D);
                std::vector<float> g0, g1, g2;
                dx0.download(g0, nT); dx1.download(g1, nT); dx2.download(g2, nT);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes a0 = compare_f32(ref_3x0, g0, nT);
                DiffRes a1 = compare_f32(ref_3x1, g1, nT);
                DiffRes a2 = compare_f32(ref_3x2, g2, nT);
                record_diff(st_3x, T, pat, DiffRes{a0.mismatches + a1.mismatches + a2.mismatches,
                                                   std::max({a0.max_ulp, a1.max_ulp, a2.max_ulp})});

                dx0.upload(hx0); dx1.upload(hx1); dcat.zero();
                IK::k_ink_ctrl_cat_rms<<<T, 256, 0, stream>>>(dx0.ptr, dx1.ptr, dcat.ptr, T, D);
                dcat.download(got, nT * 2);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st_cat, T, pat, compare_f32(ref_cat, got, nT * 2));
            }
        }
        all.push_back(st_emb);
        all.push_back(st_rms);
        all.push_back(st_3x);
        all.push_back(st_cat);
    }

    // 3.2 k_ink_attn_res_mix, k_ink_attn_res_3x_cat_rms, k_ink_mlp_res_cat_rms (exercises downstream/inkling/residual.cuh!)
    {
        constexpr int S_CNT = 4;
        KernelStats st_mix{"Inkling2/F3", "k_ink_attn_res_mix(D=2304,S=4)"};
        KernelStats st_3xc{"Inkling2/F3", "k_ink_attn_res_3x_cat_rms(D=2304,S=4)"};
        KernelStats st_mlp{"Inkling2/F3", "k_ink_mlp_res_cat_rms(D=2304,S=4)"};

        std::vector<float> hq3, hqm4, hnw0, hnw1, hnw2;
        fill_stress_rows(hq3, 3, D, StressPattern::Realistic, 0x8201ULL);
        fill_stress_rows(hqm4, 4, D, StressPattern::Realistic, 0x8202ULL);
        fill_weights(hnw0, D, 0x8203ULL);
        fill_weights(hnw1, D, 0x8204ULL);
        fill_weights(hnw2, D, 0x8205ULL);

        DevBuf<float> dq3(3 * D), dqm4(4 * D), dnw0(D), dnw1(D), dnw2(D);
        dq3.upload(hq3); dqm4.upload(hqm4); dnw0.upload(hnw0); dnw1.upload(hnw1); dnw2.upload(hnw2);
        DevBuf<float> dst[S_CNT];
        for (int s = 0; s < S_CNT; ++s) dst[s].alloc(kMaxT * D);
        DevBuf<float> dmixed(3 * kMaxT * D), dmsgs(4 * kMaxT * D), dcat3(3 * kMaxT * 2 * D);
        DevBuf<float> dmoe_in(kMaxT * D), dcat1(kMaxT * 2 * D);

        for (StressPattern pat : kPatterns) {
            for (int s = 0; s < S_CNT; ++s) {
                std::vector<float> hs;
                fill_stress_rows(hs, kMaxT, D, pat, 0x8300ULL + s);
                dst[s].upload(hs);
            }
            auto make_ptrs = [&](int t_off) {
                IK::DepthStatePtrs dp{};
                dp.count = S_CNT;
                for (int s = 0; s < S_CNT; ++s) dp.p[s] = dst[s].ptr + static_cast<size_t>(t_off) * D;
                return dp;
            };

            // Ref T=1 for k_ink_attn_res_mix (n_q=3: out[q * M * D + m * D])
            std::vector<float> ref_mix(3 * kMaxT * D);
            for (int t = 0; t < kMaxT; ++t) {
                auto dp = make_ptrs(t);
                IK::k_ink_attn_res_mix<<<1, 256, 0, stream>>>(dp, dq3.ptr, dmixed.ptr, 3, 1, D, dnw0.ptr, dnw1.ptr, dnw2.ptr);
                std::vector<float> tmp;
                dmixed.download(tmp, 3 * D);
                for (int q = 0; q < 3; ++q) {
                    std::memcpy(ref_mix.data() + (static_cast<size_t>(q) * kMaxT + t) * D,
                                tmp.data() + static_cast<size_t>(q) * D, D * 4);
                }
            }

            // Ref T=1 for k_ink_attn_res_3x_cat_rms
            std::vector<float> ref_3xm(3 * kMaxT * D), ref_3xc(3 * kMaxT * 2 * D);
            for (int t = 0; t < kMaxT; ++t) {
                auto dp = make_ptrs(t);
                IK::k_ink_attn_res_3x_cat_rms<<<dim3(1, 4), 256, 0, stream>>>(
                    dp, dq3.ptr, false, dp, dqm4.ptr, dmixed.ptr, dmsgs.ptr, dcat3.ptr, 1, D);
                std::vector<float> tm, tc;
                dmixed.download(tm, 3 * D);
                dcat3.download(tc, 3 * 2 * D);
                for (int q = 0; q < 3; ++q) {
                    std::memcpy(ref_3xm.data() + (static_cast<size_t>(q) * kMaxT + t) * D,
                                tm.data() + static_cast<size_t>(q) * D, D * 4);
                    std::memcpy(ref_3xc.data() + (static_cast<size_t>(q) * kMaxT + t) * 2 * D,
                                tc.data() + static_cast<size_t>(q) * 2 * D, 2 * D * 4);
                }
            }

            // Ref T=1 for k_ink_mlp_res_cat_rms
            std::vector<float> hmsg_m;
            fill_stress_rows(hmsg_m, kMaxT, D, pat, 0x8399ULL);
            dmsgs.upload(hmsg_m);
            std::vector<float> ref_mlp_m(kMaxT * D), ref_mlp_c(kMaxT * 2 * D);
            for (int t = 0; t < kMaxT; ++t) {
                auto dp = make_ptrs(t);
                IK::k_ink_mlp_res_cat_rms<<<1, 256, 0, stream>>>(
                    dp, dq3.ptr, dmsgs.ptr + static_cast<size_t>(t) * D,
                    dmoe_in.ptr + static_cast<size_t>(t) * D,
                    dcat1.ptr + static_cast<size_t>(t) * 2 * D, 1, D);
            }
            dmoe_in.download(ref_mlp_m, kMaxT * D);
            dcat1.download(ref_mlp_c, kMaxT * 2 * D);
            CK_CUDA(cudaStreamSynchronize(stream));

            for (int T : kVerifyWidths) {
                auto dp = make_ptrs(0);
                // attn_res_mix
                dmixed.zero();
                IK::k_ink_attn_res_mix<<<T, 256, 0, stream>>>(dp, dq3.ptr, dmixed.ptr, 3, T, D, dnw0.ptr, dnw1.ptr, dnw2.ptr);
                std::vector<float> gm;
                dmixed.download(gm, 3 * static_cast<size_t>(T) * D);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes dm{};
                for (int q = 0; q < 3; ++q) {
                    for (int t = 0; t < T; ++t) {
                        const float* rp = ref_mix.data() + (static_cast<size_t>(q) * kMaxT + t) * D;
                        const float* gp = gm.data() + (static_cast<size_t>(q) * T + t) * D;
                        for (int c = 0; c < D; ++c) {
                            if (f32_bits(rp[c]) != f32_bits(gp[c])) {
                                ++dm.mismatches;
                                dm.max_ulp = std::max(dm.max_ulp, ulp_diff_f32(rp[c], gp[c]));
                            }
                        }
                    }
                }
                record_diff(st_mix, T, pat, dm);

                // attn_res_3x_cat_rms
                dmixed.zero(); dmsgs.zero(); dcat3.zero();
                IK::k_ink_attn_res_3x_cat_rms<<<dim3(T, 4), 256, 0, stream>>>(
                    dp, dq3.ptr, false, dp, dqm4.ptr, dmixed.ptr, dmsgs.ptr, dcat3.ptr, T, D);
                std::vector<float> gc;
                dmixed.download(gm, 3 * static_cast<size_t>(T) * D);
                dcat3.download(gc, 3 * static_cast<size_t>(T) * 2 * D);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes d3{};
                for (int q = 0; q < 3; ++q) {
                    for (int t = 0; t < T; ++t) {
                        const float* rp = ref_3xc.data() + (static_cast<size_t>(q) * kMaxT + t) * 2 * D;
                        const float* gp = gc.data() + (static_cast<size_t>(q) * T + t) * 2 * D;
                        for (int c = 0; c < 2 * D; ++c) {
                            if (f32_bits(rp[c]) != f32_bits(gp[c])) {
                                ++d3.mismatches;
                                d3.max_ulp = std::max(d3.max_ulp, ulp_diff_f32(rp[c], gp[c]));
                            }
                        }
                    }
                }
                record_diff(st_3xc, T, pat, d3);

                // mlp_res_cat_rms
                dmsgs.upload(hmsg_m);
                dmoe_in.zero(); dcat1.zero();
                IK::k_ink_mlp_res_cat_rms<<<T, 256, 0, stream>>>(dp, dq3.ptr, dmsgs.ptr, dmoe_in.ptr, dcat1.ptr, T, D);
                std::vector<float> gmm, gmc;
                dmoe_in.download(gmm, static_cast<size_t>(T) * D);
                dcat1.download(gmc, static_cast<size_t>(T) * 2 * D);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes dml1 = compare_f32(ref_mlp_m, gmm, static_cast<size_t>(T) * D);
                DiffRes dml2 = compare_f32(ref_mlp_c, gmc, static_cast<size_t>(T) * 2 * D);
                record_diff(st_mlp, T, pat, DiffRes{dml1.mismatches + dml2.mismatches, std::max(dml1.max_ulp, dml2.max_ulp)});
            }
        }
        all.push_back(st_mix);
        all.push_back(st_3xc);
        all.push_back(st_mlp);
    }

    // 3.3 k_ink_qkvr_clip_tau (V head parameterless RMSNorm, head_dim=128)
    {
        KernelStats st{"Inkling2/F3", "k_ink_qkvr_clip_tau(V-RMSNorm,HD=128)"};
        std::vector<int32_t> hpos(kMaxT);
        for (int t = 0; t < kMaxT; ++t) hpos[t] = 1024 + t;
        DevBuf<int32_t> dpos(kMaxT);
        dpos.upload(hpos);
        DevBuf<float> dq(kMaxT * IK::kInkQDim), dk(kMaxT * IK::kInkKVDim), dv(kMaxT * IK::kInkKVDim);
        DevBuf<float> dr(kMaxT * IK::kInkHeads * IK::kInkDRel);
        for (StressPattern pat : kPatterns) {
            std::vector<float> hq, hk, hv, hr;
            fill_stress_rows(hq, kMaxT, IK::kInkQDim, pat, 0x8401ULL);
            fill_stress_rows(hk, kMaxT, IK::kInkKVDim, pat, 0x8402ULL);
            fill_stress_rows(hv, kMaxT, IK::kInkKVDim, pat, 0x8403ULL);
            fill_stress_rows(hr, kMaxT, IK::kInkHeads * IK::kInkDRel, StressPattern::Realistic, 0x8404ULL);
            dq.upload(hq); dk.upload(hk); dv.upload(hv); dr.upload(hr);
            for (int t = 0; t < kMaxT; ++t) {
                IK::k_ink_qkvr_clip_tau<<<dim3(64, 1), 128, 0, stream>>>(
                    dq.ptr + static_cast<size_t>(t) * IK::kInkQDim, nullptr, 0,
                    dk.ptr + static_cast<size_t>(t) * IK::kInkKVDim,
                    dv.ptr + static_cast<size_t>(t) * IK::kInkKVDim,
                    dr.ptr + static_cast<size_t>(t) * IK::kInkHeads * IK::kInkDRel,
                    nullptr, 0, dpos.ptr + t, true, 1);
            }
            std::vector<float> ref_v;
            dv.download(ref_v, kMaxT * IK::kInkKVDim);
            CK_CUDA(cudaStreamSynchronize(stream));
            for (int T : kVerifyWidths) {
                dq.upload(hq); dk.upload(hk); dv.upload(hv); dr.upload(hr);
                IK::k_ink_qkvr_clip_tau<<<dim3(64, T), 128, 0, stream>>>(
                    dq.ptr, nullptr, 0, dk.ptr, dv.ptr, dr.ptr, nullptr, 0, dpos.ptr, true, T);
                std::vector<float> got_v;
                dv.download(got_v, static_cast<size_t>(T) * IK::kInkKVDim);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st, T, pat, compare_f32(ref_v, got_v, static_cast<size_t>(T) * IK::kInkKVDim));
            }
        }
        all.push_back(st);
    }
}

// ============================================================================
// Family 4: Mistral-5-Nano-95B (nemochonk_core + ncx_gdp_prefill.cuh)
// ============================================================================

#ifdef STRATA_RMSNORM_TEST_HAS_NEMOCHONK
static void run_family4_tests(cudaStream_t stream, std::vector<KernelStats>& all) {
    namespace NC = strata::nemochonk;
    constexpr int kMaxT = 16;

    // 4.1 nc_wide_read_rmsnorm (H=3072, R=3 and H=4096, R=3)
    for (int H : {3072, 4096}) {
        constexpr int R = 3;
        KernelStats st{"Nano95B/F4", "nc_wide_read_rmsnorm(H=" + std::to_string(H) + ",R=3)"};
        std::vector<float> hrp = {0.2f, -0.35f, 0.5f};
        std::vector<float> hw_f;
        fill_weights(hw_f, H, 0x9001ULL + H);
        DevBuf<float> drp(R), dstr(kMaxT * R * H);
        DevBuf<uint16_t> dw(H), dout(kMaxT * H);
        drp.upload(hrp);
        dw.upload(to_bf16_vec(hw_f));

        for (StressPattern pat : kPatterns) {
            std::vector<float> hstr;
            fill_stress_rows(hstr, kMaxT * R, H, pat, 0x9101ULL + H);
            dstr.upload(hstr);

            dout.zero();
            for (int t = 0; t < kMaxT; ++t) {
                NC::nc_wide_read_rmsnorm(dstr.ptr + static_cast<size_t>(t) * R * H, drp.ptr,
                                         reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                                         reinterpret_cast<__nv_bfloat16*>(dout.ptr) + static_cast<size_t>(t) * H,
                                         1, H, R, 1e-6f, stream);
            }
            std::vector<uint16_t> ref;
            dout.download(ref, kMaxT * H);
            CK_CUDA(cudaStreamSynchronize(stream));

            for (int T : kVerifyWidths) {
                dout.zero();
                NC::nc_wide_read_rmsnorm(dstr.ptr, drp.ptr,
                                         reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                                         reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                                         T, H, R, 1e-6f, stream);
                std::vector<uint16_t> got;
                dout.download(got, static_cast<size_t>(T) * H);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st, T, pat, compare_bf16(ref, got, static_cast<size_t>(T) * H));
            }
        }
        all.push_back(st);
    }

    // 4.2 nc_rmsnorm_bf16 (H=3072, H=768, H=256, H=128) & nc_rmsnorm_f32_to_bf16 (H=3072)
    for (int H : {128, 256, 768, 3072}) {
        KernelStats st{"Nano95B/F4", "nc_rmsnorm_bf16(H=" + std::to_string(H) + ")"};
        std::vector<float> hw_f;
        fill_weights(hw_f, H, 0x9201ULL + H);
        DevBuf<uint16_t> dw(H), din(kMaxT * H), dout(kMaxT * H);
        dw.upload(to_bf16_vec(hw_f));
        for (StressPattern pat : kPatterns) {
            std::vector<float> hin_f;
            fill_stress_rows(hin_f, kMaxT, H, pat, 0x9210ULL + H);
            din.upload(to_bf16_vec(hin_f));
            dout.zero();
            for (int t = 0; t < kMaxT; ++t) {
                NC::nc_rmsnorm_bf16(reinterpret_cast<const __nv_bfloat16*>(din.ptr) + static_cast<size_t>(t) * H,
                                    reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                                    reinterpret_cast<__nv_bfloat16*>(dout.ptr) + static_cast<size_t>(t) * H,
                                    1, H, 1e-6f, stream);
            }
            std::vector<uint16_t> ref;
            dout.download(ref, kMaxT * H);
            CK_CUDA(cudaStreamSynchronize(stream));
            for (int T : kVerifyWidths) {
                dout.zero();
                NC::nc_rmsnorm_bf16(reinterpret_cast<const __nv_bfloat16*>(din.ptr),
                                    reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                                    reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                                    T, H, 1e-6f, stream);
                std::vector<uint16_t> got;
                dout.download(got, static_cast<size_t>(T) * H);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st, T, pat, compare_bf16(ref, got, static_cast<size_t>(T) * H));
            }
        }
        all.push_back(st);
    }

    {
        constexpr int H = 3072;
        KernelStats st{"Nano95B/F4", "nc_rmsnorm_f32_to_bf16(H=3072)"};
        std::vector<float> hw_f;
        fill_weights(hw_f, H, 0x9301ULL);
        DevBuf<uint16_t> dw(H), dout(kMaxT * H);
        DevBuf<float> din(kMaxT * H);
        dw.upload(to_bf16_vec(hw_f));
        for (StressPattern pat : kPatterns) {
            std::vector<float> hin;
            fill_stress_rows(hin, kMaxT, H, pat, 0x9302ULL);
            din.upload(hin);
            dout.zero();
            for (int t = 0; t < kMaxT; ++t) {
                NC::nc_rmsnorm_f32_to_bf16(din.ptr + static_cast<size_t>(t) * H,
                                           reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                                           reinterpret_cast<__nv_bfloat16*>(dout.ptr) + static_cast<size_t>(t) * H,
                                           1, H, 1e-6f, stream);
            }
            std::vector<uint16_t> ref;
            dout.download(ref, kMaxT * H);
            CK_CUDA(cudaStreamSynchronize(stream));
            for (int T : kVerifyWidths) {
                dout.zero();
                NC::nc_rmsnorm_f32_to_bf16(din.ptr, reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                                           reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                                           T, H, 1e-6f, stream);
                std::vector<uint16_t> got;
                dout.download(got, static_cast<size_t>(T) * H);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st, T, pat, compare_bf16(ref, got, static_cast<size_t>(T) * H));
            }
        }
        all.push_back(st);
    }

    // 4.3 nc_gdp_o_norm_gated (n_heads=64, dv=64): T=1..15 (k_gdp_o_norm_gated) vs T=16 (k_gdp_o_norm_gated_warp64)!
    // 4.4 ncx::gdppp::k_gdp_onorm_gated_strided vs nc_gdp_o_norm_gated(T=1) & k_gdp_onorm_gated_strided_exact!
    {
        constexpr int NH = 24;  // Nano-95B GDP has 24 v-heads (1536 / 64 = 24); also test 64 heads for nc_gdp_o_norm_gated
        constexpr int NH_FULL = 64;
        constexpr int DV = 64;

        KernelStats st_nc{"Nano95B/F4", "nc_gdp_o_norm_gated(NH=64,dv=64)"};
        KernelStats st_strided{"Nano95B/F4", "ncx::k_gdp_onorm_gated_strided vs T=1"};
        KernelStats st_exact{"Nano95B/F4", "ncx::k_gdp_onorm_gated_strided_exact vs T=1"};

        std::vector<float> hw_f;
        fill_weights(hw_f, NH_FULL * DV, 0x9401ULL);
        DevBuf<uint16_t> dw(NH_FULL * DV), dx(kMaxT * NH_FULL * DV), dz(kMaxT * NH_FULL * DV), dout(kMaxT * NH_FULL * DV);
        DevBuf<uint16_t> dfused(kMaxT * ncx::gdppp::FUSED_STRIDE);
        dw.upload(to_bf16_vec(hw_f));

        uint64_t worst_nc[8] = {}, worst_str[8] = {};
        for (StressPattern pat : kPatterns) {
            std::vector<float> hx_f, hz_f;
            fill_stress_rows(hx_f, kMaxT * NH_FULL, DV, pat, 0x9402ULL);
            fill_stress_rows(hz_f, kMaxT * NH_FULL, DV, StressPattern::Realistic, 0x9403ULL);
            auto hx = to_bf16_vec(hx_f);
            auto hz = to_bf16_vec(hz_f);
            dx.upload(hx);
            dz.upload(hz);

            // Pack strided fused buffer for NH=24 (DG=1536 at G_OFF=16896)
            std::vector<uint16_t> hfused(kMaxT * ncx::gdppp::FUSED_STRIDE, 0);
            for (int t = 0; t < kMaxT; ++t) {
                std::memcpy(hfused.data() + static_cast<size_t>(t) * ncx::gdppp::FUSED_STRIDE + ncx::gdppp::G_OFF,
                            hz.data() + static_cast<size_t>(t) * NH * DV,
                            static_cast<size_t>(NH) * DV * sizeof(uint16_t));
            }
            dfused.upload(hfused);

            // Reference T=1 nc_gdp_o_norm_gated (NH=64)
            dout.zero();
            for (int t = 0; t < kMaxT; ++t) {
                NC::nc_gdp_o_norm_gated(
                    reinterpret_cast<const __nv_bfloat16*>(dx.ptr) + static_cast<size_t>(t) * NH_FULL * DV,
                    reinterpret_cast<const __nv_bfloat16*>(dz.ptr) + static_cast<size_t>(t) * NH_FULL * DV,
                    reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(dout.ptr) + static_cast<size_t>(t) * NH_FULL * DV,
                    1, NH_FULL, DV, 1e-6f, stream);
            }
            std::vector<uint16_t> ref_nc;
            dout.download(ref_nc, kMaxT * NH_FULL * DV);

            // Reference T=1 nc_gdp_o_norm_gated (NH=24, matching ncx FUSED_STRIDE)
            dout.zero();
            for (int t = 0; t < kMaxT; ++t) {
                NC::nc_gdp_o_norm_gated(
                    reinterpret_cast<const __nv_bfloat16*>(dx.ptr) + static_cast<size_t>(t) * NH * DV,
                    reinterpret_cast<const __nv_bfloat16*>(dz.ptr) + static_cast<size_t>(t) * NH * DV,
                    reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(dout.ptr) + static_cast<size_t>(t) * NH * DV,
                    1, NH, DV, 1e-6f, stream);
            }
            std::vector<uint16_t> ref_nc24;
            dout.download(ref_nc24, kMaxT * NH * DV);
            CK_CUDA(cudaStreamSynchronize(stream));

            for (int wi = 0; wi < 8; ++wi) {
                const int T = kVerifyWidths[wi];
                // nc_gdp_o_norm_gated (NH=64)
                dout.zero();
                NC::nc_gdp_o_norm_gated(
                    reinterpret_cast<const __nv_bfloat16*>(dx.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(dz.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                    T, NH_FULL, DV, 1e-6f, stream);
                std::vector<uint16_t> got_nc;
                dout.download(got_nc, static_cast<size_t>(T) * NH_FULL * DV);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes dnc = compare_bf16(ref_nc, got_nc, static_cast<size_t>(T) * NH_FULL * DV);
                record_diff(st_nc, T, pat, dnc);
                worst_nc[wi] = std::max(worst_nc[wi], dnc.max_ulp);

                // ncx::gdppp::k_gdp_onorm_gated_strided (NH=24)
                dout.zero();
                const int total_h = T * NH;
                ncx::gdppp::k_gdp_onorm_gated_strided<<<(total_h + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(dx.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(dfused.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                    total_h, NH, 1e-6f);
                std::vector<uint16_t> got_str;
                dout.download(got_str, static_cast<size_t>(T) * NH * DV);
                CK_CUDA(cudaStreamSynchronize(stream));
                DiffRes dstr = compare_bf16(ref_nc24, got_str, static_cast<size_t>(T) * NH * DV);
                record_diff(st_strided, T, pat, dstr);
                worst_str[wi] = std::max(worst_str[wi], dstr.max_ulp);

                // ncx::gdppp::k_gdp_onorm_gated_strided_exact (NH=24)
                dout.zero();
                ncx::gdppp::k_gdp_onorm_gated_strided_exact<<<total_h, 64, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(dx.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(dfused.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                    NH, 1e-6f);
                std::vector<uint16_t> got_ex;
                dout.download(got_ex, static_cast<size_t>(T) * NH * DV);
                CK_CUDA(cudaStreamSynchronize(stream));
                record_diff(st_exact, T, pat, compare_bf16(ref_nc24, got_ex, static_cast<size_t>(T) * NH * DV));
            }
        }
        for (int wi = 0; wi < 8; ++wi) {
            if (worst_nc[wi] > 0)
                st_nc.per_t_summary += " T" + std::to_string(kVerifyWidths[wi]) + "=" + std::to_string(worst_nc[wi]) + "ulp";
            if (worst_str[wi] > 0)
                st_strided.per_t_summary += " T" + std::to_string(kVerifyWidths[wi]) + "=" + std::to_string(worst_str[wi]) + "ulp";
        }
        all.push_back(st_nc);
        all.push_back(st_strided);
        all.push_back(st_exact);
    }
}
#endif

// ============================================================================
// CUDA Events Microbenchmark (--bench)
// ============================================================================

static void run_microbench(cudaStream_t stream) {
    static constexpr int kBenchT[] = {1, 6, 8, 15, 16};
    std::printf("\n=== CUDA Events Microbenchmark (median us/launch, 5x200 iters) ===\n");

    // 1. Qwen4 fused_gr_read_multi (Q8, apply=true, q8_mixed=true)
    {
        namespace K = strata::kernels;
        constexpr int N = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
        constexpr int HC = static_cast<int>(strata::core::kCompiledGeometry.hc);
        constexpr int LR = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);
        constexpr int D = HC * N;
        constexpr size_t kQ8RowBytes = static_cast<size_t>(N / 32) * 36u;
        constexpr int kMaxT = 16;

        std::vector<float> hwn, hR, hbo, hinj, hwd, hwu, hwi;
        fill_weights(hwn, D, 0xB001ULL);
        fill_stress_rows(hR, kMaxT * HC, N, StressPattern::Realistic, 0xB002ULL);
        fill_stress_rows(hbo, kMaxT, N, StressPattern::Realistic, 0xB003ULL);
        fill_stress_rows(hinj, kMaxT, HC, StressPattern::Realistic, 0xB004ULL);
        fill_stress_rows(hwd, LR, D, StressPattern::Realistic, 0xB005ULL);
        fill_stress_rows(hwu, D, LR, StressPattern::Realistic, 0xB006ULL);
        fill_stress_rows(hwi, HC, D, StressPattern::Realistic, 0xB007ULL);
        DevBuf<float> dwn(D), dR(kMaxT * D), dbo(kMaxT * N), dinj(kMaxT * HC), dxn(kMaxT * D);
        DevBuf<float> dlo(kMaxT * LR), drs(kMaxT * HC), dio(kMaxT * HC), dmix(kMaxT * N);
        DevBuf<uint16_t> dwd(LR * D), dwu(D * LR), dwi(HC * D);
        DevBuf<uint8_t> dq8d((static_cast<size_t>(LR) * D / 32) * 34);
        DevBuf<uint8_t> dq8u((static_cast<size_t>(D) * LR / 32) * 34);
        DevBuf<uint8_t> dq8i((static_cast<size_t>(HC) * D / 32) * 34);
        DevBuf<uint8_t> dq8m(kMaxT * kQ8RowBytes);
        DevBuf<unsigned> dq8cnt(N / 32);
        dwn.upload(hwn); dR.upload(hR); dbo.upload(hbo); dinj.upload(hinj);
        dwd.upload(to_bf16_vec(hwd)); dwu.upload(to_bf16_vec(hwu)); dwi.upload(to_bf16_vec(hwi));
        dq8cnt.zero();
        K::fused_gr_quantize_q8_0(dwd.ptr, dq8d.ptr, static_cast<int64_t>(LR) * D / 32, stream);
        K::fused_gr_quantize_q8_0(dwu.ptr, dq8u.ptr, static_cast<int64_t>(D) * LR / 32, stream);
        K::fused_gr_quantize_q8_0(dwi.ptr, dq8i.ptr, static_cast<int64_t>(HC) * D / 32, stream);
        CK_CUDA(cudaStreamSynchronize(stream));

        auto bench_q8 = [&](const char* title, const char* bigblk_env, bool with_cnt) {
#ifdef STRATA_BUILD_HC_BIGBLK
            set_env_var("STRATA_HC_Q8_BIGBLK", bigblk_env);
#else
            (void) bigblk_env;
#endif
            std::printf("  %-44s", title);
            for (int T : kBenchT) {
                if (T > K::kFusedGrWideT) {
                    std::printf("  T=%2d:   n/a  ", T);
                    continue;
                }
                std::vector<K::FusedGrArgs> a(T);
                for (int k = 0; k < T; ++k) {
                    a[k].R = dR.ptr + static_cast<size_t>(k) * D;
                    a[k].R_out = dR.ptr + static_cast<size_t>(k) * D;
                    a[k].apply = true;
                    a[k].bo_prev = dbo.ptr + static_cast<size_t>(k) * N;
                    a[k].inj_prev = dinj.ptr + static_cast<size_t>(k) * HC;
                    a[k].w_norm = dwn.ptr;
                    a[k].q8_down = dq8d.ptr;
                    a[k].q8_up = dq8u.ptr;
                    a[k].q8_inject = dq8i.ptr;
                    a[k].eps = 1e-6f;
                    a[k].lo = dlo.ptr + static_cast<size_t>(k) * LR;
                    a[k].rs = drs.ptr + static_cast<size_t>(k) * HC;
                    a[k].inject_out = dio.ptr + static_cast<size_t>(k) * HC;
                    a[k].mixed = dmix.ptr + static_cast<size_t>(k) * N;
                    a[k].q8_mixed = dq8m.ptr + static_cast<size_t>(k) * kQ8RowBytes;
                    a[k].q8_cnt = with_cnt ? dq8cnt.ptr : nullptr;
                }
                const double us = bench_cuda_us(stream, [&] {
#ifdef STRATA_BUILD_HC_BIGBLK
                    K::bigblk::read(a.data(), T, dxn.ptr, stream);
#else
                    K::fused_gr_read_multi(a.data(), T, dxn.ptr, stream);
#endif
                });
                std::printf("  T=%2d: %6.2f us", T, us);
            }
            std::printf("\n");
        };
        bench_q8("Qwen4 hc_q8_read(Q8,apply=1,BIGBLK=0)", "0", true);
        bench_q8("Qwen4 hc_q8_read(Q8,apply=1,no_cnt,B=0)", "0", false);
#ifdef STRATA_BUILD_HC_BIGBLK
        if constexpr (N == 2048 && HC == 4 && LR == 256) {
            bench_q8("Qwen4 hc_q8_read(Q8,apply=1,BIGBLK=1)", "1", true);
        }
        set_env_var("STRATA_HC_Q8_BIGBLK", "0");
#endif
    }

    // 2. Muse-Glimmer launch_residual_rmsnorm & launch_residual_rmsnorm_q8_1 (H=6656)
    {
        namespace GK = strata::glimmer::kernels;
        constexpr int H = 6656, kMaxT = 16;
        std::vector<float> hpw, hnw, hres, hbr;
        fill_weights(hpw, H, 0xB101ULL);
        fill_weights(hnw, H, 0xB102ULL);
        fill_stress_rows(hres, kMaxT, H, StressPattern::Realistic, 0xB103ULL);
        fill_stress_rows(hbr, kMaxT, H, StressPattern::Realistic, 0xB104ULL);
        DevBuf<float> dpw(H), dnw(H), dres(kMaxT * H), dbr(kMaxT * H), dy(kMaxT * H);
        DevBuf<GK::Q81BlockRaw> dq8(static_cast<size_t>(kMaxT) * (H / 32));
        dpw.upload(hpw); dnw.upload(hnw); dres.upload(hres); dbr.upload(hbr);

        std::printf("  %-44s", "Glimmer launch_residual_rmsnorm(H=6656)");
        for (int T : kBenchT) {
            const double us = bench_cuda_us(stream, [&] {
                GK::launch_residual_rmsnorm(dres.ptr, dbr.ptr, dpw.ptr, dnw.ptr, dy.ptr,
                                            T, H, 1e-8f, 1e-5f, stream);
            });
            std::printf("  T=%2d: %6.2f us", T, us);
        }
        std::printf("\n");
        std::printf("  %-44s", "Glimmer launch_residual_rmsnorm_q8_1(H=6656)");
        for (int T : kBenchT) {
            const double us = bench_cuda_us(stream, [&] {
                GK::launch_residual_rmsnorm_q8_1(dres.ptr, dbr.ptr, dpw.ptr, dnw.ptr, dy.ptr, dq8.ptr,
                                                 T, H, 1e-8f, 1e-5f, stream);
            });
            std::printf("  T=%2d: %6.2f us", T, us);
        }
        std::printf("\n");
    }

#ifdef STRATA_RMSNORM_TEST_HAS_NEMOCHONK
    // 3. Mistral-5-Nano nc_gdp_o_norm_gated & ncx::k_gdp_onorm_gated_strided
    {
        namespace NC = strata::nemochonk;
        constexpr int NH = 64, NH24 = 24, DV = 64, kMaxT = 16;
        std::vector<float> hx, hz, hw;
        fill_stress_rows(hx, kMaxT * NH, DV, StressPattern::Realistic, 0xB201ULL);
        fill_stress_rows(hz, kMaxT * NH, DV, StressPattern::Realistic, 0xB202ULL);
        fill_weights(hw, NH * DV, 0xB203ULL);
        DevBuf<uint16_t> dx(kMaxT * NH * DV), dz(kMaxT * NH * DV), dw(NH * DV), dout(kMaxT * NH * DV);
        DevBuf<uint16_t> dfused(kMaxT * ncx::gdppp::FUSED_STRIDE);
        dx.upload(to_bf16_vec(hx)); dz.upload(to_bf16_vec(hz)); dw.upload(to_bf16_vec(hw)); dfused.zero();

        std::printf("  %-44s", "Nano95B nc_gdp_o_norm_gated(NH=64,dv=64)");
        for (int T : kBenchT) {
            const double us = bench_cuda_us(stream, [&] {
                NC::nc_gdp_o_norm_gated(reinterpret_cast<const __nv_bfloat16*>(dx.ptr),
                                        reinterpret_cast<const __nv_bfloat16*>(dz.ptr),
                                        reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                                        reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                                        T, NH, DV, 1e-6f, stream);
            });
            std::printf("  T=%2d: %6.2f us", T, us);
        }
        std::printf("\n");

        std::printf("  %-44s", "Nano95B ncx::k_gdp_onorm_gated_strided(24)");
        for (int T : kBenchT) {
            const int th = T * NH24;
            const double us = bench_cuda_us(stream, [&] {
                ncx::gdppp::k_gdp_onorm_gated_strided<<<(th + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(dx.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(dfused.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(dw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(dout.ptr),
                    th, NH24, 1e-6f);
            });
            std::printf("  T=%2d: %6.2f us", T, us);
        }
        std::printf("\n");
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    int failures = strata::rmsnorm_inv_test::run_host_rmsnorm_invariance_tests();

    int dev_count = 0;
    const cudaError_t qerr = cudaGetDeviceCount(&dev_count);
    if (qerr != cudaSuccess || dev_count <= 0) {
        std::printf("SKIPPED: rmsnorm_batch_invariance_test CUDA suite (no CUDA device detected)\n");
        return failures == 0 ? 77 : 1;
    }

    int dev = 0;
    CK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU %d: %s (sm_%d%d, geometry n_embd=%lld hc=%lld hc_lr=%lld, kFusedGrWideT=%d)\n",
                dev, prop.name, prop.major, prop.minor,
                static_cast<long long>(strata::core::kCompiledGeometry.n_embd),
                static_cast<long long>(strata::core::kCompiledGeometry.hc),
                static_cast<long long>(strata::core::kCompiledGeometry.hc_lr),
                strata::kernels::kFusedGrWideT);

    cudaStream_t stream = nullptr;
    CK_CUDA(cudaStreamCreate(&stream));

    std::vector<KernelStats> all;
    run_family1_tests(stream, all);
    run_family2_tests(stream, all);
    run_family3_tests(stream, all);
#ifdef STRATA_RMSNORM_TEST_HAS_NEMOCHONK
    run_family4_tests(stream, all);
#endif

    std::printf("\n=== RMSNorm Batch Invariance Audit (T in {2,3,4,6,7,8,15,16} vs T=1, 5 stress patterns) ===\n");
    int gpu_fail = 0;
    for (const auto& st : all) {
        print_stats(st);
        if (!st.passed()) ++gpu_fail;
    }
    std::printf("Summary: %zu CUDA kernel checks, %d passed, %d failed\n",
                all.size(), static_cast<int>(all.size()) - gpu_fail, gpu_fail);

    if (do_bench) {
        run_microbench(stream);
    }

    CK_CUDA(cudaStreamDestroy(stream));
    return (failures + gpu_fail) == 0 ? 0 : 1;
}
