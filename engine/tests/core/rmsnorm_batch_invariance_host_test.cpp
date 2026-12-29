// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Tundra contributors.
//
// Host/CPU row-wise RMSNorm and fused residual-add+RMSNorm batch-invariance test
// covering T in {2, 3, 4, 6, 7, 8, 15, 16} vs T = 1 across the hidden_size and
// head_dim shapes of Qwen4 / Flash-Next, Muse-Glimmer-1.5, Inkling-2-Mini, and
// Mistral-5-Nano under normal, ill-conditioned, subnormal, and long-context inputs.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::rmsnorm_inv_test {

enum class StressPattern : int {
    Realistic = 0,
    IllConditioned = 1,
    Subnormals = 2,
    LongContext = 3,
    HalfAsym = 4,
};

inline const char* pattern_name(StressPattern p) {
    switch (p) {
        case StressPattern::Realistic: return "realistic";
        case StressPattern::IllConditioned: return "ill_conditioned";
        case StressPattern::Subnormals: return "subnormals";
        case StressPattern::LongContext: return "long_context";
        case StressPattern::HalfAsym: return "half_asym";
    }
    return "unknown";
}

inline uint32_t splitmix32(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint32_t>(z ^ (z >> 31));
}

inline float uniform_sym(uint64_t& rng) {
    const uint32_t u = splitmix32(rng);
    return (static_cast<float>(u >> 8) * (1.0f / 8388608.0f)) - 1.0f;
}

inline uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline uint64_t ulp_diff_f32(float a, float b) {
    const uint32_t ua = f32_bits(a);
    const uint32_t ub = f32_bits(b);
    if (ua == ub) return 0;
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFULL;
    auto ordered = [](uint32_t u) -> uint32_t {
        return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
    };
    const uint32_t oa = ordered(ua);
    const uint32_t ob = ordered(ub);
    return (oa >= ob) ? static_cast<uint64_t>(oa - ob) : static_cast<uint64_t>(ob - oa);
}

inline void fill_stress_rows(std::vector<float>& dst, int rows, int cols, StressPattern pat, uint64_t seed) {
    dst.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    uint64_t rng = seed ^ (static_cast<uint64_t>(pat) * 0x517cc1b727220a95ULL);
    for (int r = 0; r < rows; ++r) {
        const int outlier_col = static_cast<int>(splitmix32(rng) % static_cast<uint32_t>(cols));
        const int outlier_col2 = (outlier_col + cols / 2 + 7) % cols;
        for (int c = 0; c < cols; ++c) {
            const float u = uniform_sym(rng);
            float v = 0.0f;
            switch (pat) {
                case StressPattern::Realistic:
                    v = 0.75f * u + 0.25f * uniform_sym(rng);
                    break;
                case StressPattern::IllConditioned:
                    if (c == outlier_col) {
                        v = (u >= 0.0f ? 1.0f : -1.0f) * (2048.0f + 512.0f * std::fabs(u));
                    } else if (c == outlier_col2) {
                        v = (u >= 0.0f ? -1.0f : 1.0f) * (1024.0f + 256.0f * std::fabs(u));
                    } else if ((c & 15) == 0) {
                        v = u * 16.0f;
                    } else {
                        v = u * 1.0e-3f;
                    }
                    break;
                case StressPattern::Subnormals:
                    if ((c % 5) == 0) {
                        v = u * 1.0e-40f;
                    } else if ((c % 5) == 1) {
                        v = (u >= 0.0f ? 1.0f : -1.0f) * 1.40129846e-45f * static_cast<float>((c & 63) + 1);
                    } else if ((c % 5) == 2) {
                        v = 0.0f;
                    } else if ((c % 5) == 3) {
                        v = u * 1.0e-20f;
                    } else {
                        v = u * 1.0e-18f;
                    }
                    break;
                case StressPattern::LongContext: {
                    const float base = 320.0f + 480.0f * static_cast<float>((r * 7 + c * 3) & 31) * (1.0f / 31.0f);
                    v = base * u + ((c & 1) ? 128.0f : -128.0f) * uniform_sym(rng);
                    break;
                }
                case StressPattern::HalfAsym: {
                    // Asymmetric half-split magnitudes targeting 2-half ([0..cols/2-1] vs [cols/2..cols-1])
                    // vs adjacent-pair ([2*i, 2*i+1]) warp reduction differences (e.g. dv=64 gated RMSNorm).
                    const int half = cols / 2;
                    static constexpr float kBigScales[4] = {16.0f, 64.0f, 256.0f, 512.0f};
                    const float big = kBigScales[r & 3];
                    if (c >= half) {
                        const int j = c - half;
                        if ((j & 1) == 0 && j < half / 2) {
                            v = (u >= 0.0f ? 1.0f : -1.0f) * big * (1.0f + 0.15f * std::fabs(u));
                        } else {
                            v = 0.0f;
                        }
                    } else {
                        // Each small^2 ~ 0.4 * half_ulp(big^2) so adjacent-pair merges lose it while half-sum keeps it.
                        const float small = big * (1.0f / 4096.0f) * (0.75f + 0.5f * std::fabs(u));
                        v = (u >= 0.0f ? 1.0f : -1.0f) * small;
                    }
                    break;
                }
            }
            dst[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = v;
        }
    }
}

inline void fill_weights(std::vector<float>& w, int cols, uint64_t seed) {
    w.resize(static_cast<size_t>(cols));
    uint64_t rng = seed;
    for (int c = 0; c < cols; ++c) {
        w[static_cast<size_t>(c)] = 1.0f + 0.35f * uniform_sym(rng);
    }
}

static void cpu_rmsnorm_rows(const float* x, const float* w, float* y, int rows, int cols, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float ss = 0.0f;
        for (int c = 0; c < cols; ++c) {
            ss += xr[c] * xr[c];
        }
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(cols) + eps);
        for (int c = 0; c < cols; ++c) {
            yr[c] = xr[c] * inv * w[c];
        }
    }
}

static void cpu_residual_rmsnorm_rows(float* res, const float* branch, const float* post_w,
                                      const float* next_w, float* out, int rows, int cols,
                                      float post_eps, float pre_eps) {
    for (int r = 0; r < rows; ++r) {
        float* rr = res + static_cast<size_t>(r) * static_cast<size_t>(cols);
        const float* br = branch + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float* yr = out + static_cast<size_t>(r) * static_cast<size_t>(cols);
        float bss = 0.0f;
        for (int c = 0; c < cols; ++c) {
            bss += br[c] * br[c];
        }
        const float binv = 1.0f / std::sqrt(bss / static_cast<float>(cols) + post_eps);
        float rss = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float u = rr[c] + br[c] * binv * post_w[c];
            rr[c] = u;
            rss += u * u;
        }
        const float rinv = 1.0f / std::sqrt(rss / static_cast<float>(cols) + pre_eps);
        for (int c = 0; c < cols; ++c) {
            yr[c] = rr[c] * rinv * next_w[c];
        }
    }
}

int run_host_rmsnorm_invariance_tests() {
    static constexpr int kWidths[] = {2, 3, 4, 6, 7, 8, 15, 16};
    static constexpr int kDims[] = {64, 128, 256, 2048, 2304, 2560, 3072, 4096, 6656};
    static constexpr StressPattern kPats[] = {
        StressPattern::Realistic,
        StressPattern::IllConditioned,
        StressPattern::Subnormals,
        StressPattern::LongContext,
        StressPattern::HalfAsym,
    };
    constexpr int kMaxT = 16;
    int failures = 0;

    for (int dim : kDims) {
        std::vector<float> w_norm, w_post;
        fill_weights(w_norm, dim, 0x12345678ULL + static_cast<uint64_t>(dim));
        fill_weights(w_post, dim, 0x87654321ULL + static_cast<uint64_t>(dim));

        for (StressPattern pat : kPats) {
            std::vector<float> x_all, branch_all;
            fill_stress_rows(x_all, kMaxT, dim, pat, 0xCAFE0001ULL + static_cast<uint64_t>(dim));
            fill_stress_rows(branch_all, kMaxT, dim, pat, 0xBEEF0002ULL + static_cast<uint64_t>(dim));

            // T = 1 references for every row t in [0..kMaxT-1]
            std::vector<float> ref_y(static_cast<size_t>(kMaxT) * static_cast<size_t>(dim));
            std::vector<float> ref_res = x_all;
            std::vector<float> ref_res_y(static_cast<size_t>(kMaxT) * static_cast<size_t>(dim));
            for (int t = 0; t < kMaxT; ++t) {
                const size_t off = static_cast<size_t>(t) * static_cast<size_t>(dim);
                cpu_rmsnorm_rows(x_all.data() + off, w_norm.data(), ref_y.data() + off, 1, dim, 1e-6f);
                cpu_residual_rmsnorm_rows(ref_res.data() + off, branch_all.data() + off,
                                          w_post.data(), w_norm.data(), ref_res_y.data() + off,
                                          1, dim, 1e-8f, 1e-5f);
            }

            for (int T : kWidths) {
                std::vector<float> y(static_cast<size_t>(T) * static_cast<size_t>(dim));
                cpu_rmsnorm_rows(x_all.data(), w_norm.data(), y.data(), T, dim, 1e-6f);

                std::vector<float> res(x_all.begin(), x_all.begin() + static_cast<size_t>(T) * static_cast<size_t>(dim));
                std::vector<float> res_y(static_cast<size_t>(T) * static_cast<size_t>(dim));
                cpu_residual_rmsnorm_rows(res.data(), branch_all.data(), w_post.data(), w_norm.data(),
                                          res_y.data(), T, dim, 1e-8f, 1e-5f);

                uint64_t max_ulp = 0;
                size_t mismatches = 0;
                const size_t n = static_cast<size_t>(T) * static_cast<size_t>(dim);
                for (size_t i = 0; i < n; ++i) {
                    if (!std::isfinite(y[i]) || !std::isfinite(ref_y[i]) || f32_bits(y[i]) != f32_bits(ref_y[i])) {
                        ++mismatches;
                        const uint64_t u = ulp_diff_f32(y[i], ref_y[i]);
                        if (u > max_ulp) max_ulp = u;
                    }
                    if (!std::isfinite(res[i]) || !std::isfinite(ref_res[i]) || f32_bits(res[i]) != f32_bits(ref_res[i])) {
                        ++mismatches;
                        const uint64_t u = ulp_diff_f32(res[i], ref_res[i]);
                        if (u > max_ulp) max_ulp = u;
                    }
                    if (!std::isfinite(res_y[i]) || !std::isfinite(ref_res_y[i]) || f32_bits(res_y[i]) != f32_bits(ref_res_y[i])) {
                        ++mismatches;
                        const uint64_t u = ulp_diff_f32(res_y[i], ref_res_y[i]);
                        if (u > max_ulp) max_ulp = u;
                    }
                }
                if (mismatches != 0) {
                    std::fprintf(stderr,
                                 "[FAIL] host_cpu_rmsnorm dim=%d pat=%s T=%d mismatches=%zu max_ulp=%llu\n",
                                 dim, pattern_name(pat), T, mismatches,
                                 static_cast<unsigned long long>(max_ulp));
                    ++failures;
                }
            }
        }
    }
    if (failures == 0) {
        std::printf("[PASS] host_cpu_rmsnorm (dims=64..6656, T in {2,3,4,6,7,8,15,16}, 5 stress patterns): 0 ULP / 0 mismatches\n");
    }
    return failures;
}

}  // namespace strata::rmsnorm_inv_test

#ifndef STRATA_RMSNORM_TEST_EMBED_HOST
int main() {
    return strata::rmsnorm_inv_test::run_host_rmsnorm_invariance_tests() == 0 ? 0 : 1;
}
#endif
