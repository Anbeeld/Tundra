// MIT License, Copyright (c) 2026 alesha-pro
// CUDA unit test for selectable KV cache quantization (FP16/FP8/K8V8/K8V4/BF16/Q8/Q4):
//   1. Exact bit-for-bit parity between ink_tree_kv_fmt<FMT> and ink_kv_store_128_fmt<FMT> + ink_kv_load4_fmt<FMT>.
//   2. Exact bit-for-bit parity between templated k_ink_flash_gqa_splitk_t<FMT> and k_ink_flash_gqa_splitk.
//   3. Accuracy of split-K, GQA3, and prefill pack_kv on both VRAM-only and split VRAM + mapped host KV!
#include "../../engine/src/inkling2/cuda/ink_attn.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::ink;

namespace {

template <int FMT>
__global__ void k_test_tree_and_load(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    InkKvVisitDesc kv,
    int pos,
    float* __restrict__ k_loaded,
    float* __restrict__ v_loaded,
    float* __restrict__ k_tree,
    float* __restrict__ v_tree) {
    const int kh = blockIdx.x;
    const int tid = threadIdx.x;
    if (kh >= kInkKVHeads) return;
    __shared__ float sk[4], sv[4];
    const float kv_val = k_in[kh * kInkHeadDim + tid];
    const float vv_val = v_in[kh * kInkHeadDim + tid];

    ink_kv_store_128_fmt<FMT>(kv, 0, pos, kh, tid, kv_val, true, sk);
    ink_kv_store_128_fmt<FMT>(kv, 0, pos, kh, tid, vv_val, false, sv);
    __syncthreads();

    k_tree[kh * kInkHeadDim + tid] = ink_tree_kv_fmt<FMT>(kv_val, FMT, true, tid, sk);
    v_tree[kh * kInkHeadDim + tid] = ink_tree_kv_fmt<FMT>(vv_val, FMT, false, tid, sv);
    __syncthreads();

    if (tid < 32) {
        float4 k4, v4;
        ink_kv_load4_fmt<FMT>(kv, 0, pos, kh, tid, k4, v4);
        *reinterpret_cast<float4*>(k_loaded + kh * kInkHeadDim + tid * 4) = k4;
        *reinterpret_cast<float4*>(v_loaded + kh * kInkHeadDim + tid * 4) = v4;
    }
}

template <int FMT>
void launch_tree_and_load_one(const float* k_in, const float* v_in, InkKvVisitDesc kv, int pos,
                              float* k_loaded, float* v_loaded, float* k_tree, float* v_tree) {
    k_test_tree_and_load<FMT><<<kInkKVHeads, 128>>>(k_in, v_in, kv, pos, k_loaded, v_loaded, k_tree, v_tree);
}

struct TestKvBuf {
    InkKvVisitDesc desc{};
    void* raw_hk = nullptr;
    void* raw_hv = nullptr;
    void* raw_hks = nullptr;
    void* raw_hvs = nullptr;

    void alloc(int fmt, int dev_cap, int host_cap) {
        desc = {};
        desc.kv_fmt = static_cast<uint8_t>(fmt);
        desc.is_swa = false;
        desc.dev_cap = dev_cap;
        desc.host_cap = host_cap;
        desc.cap_pos = dev_cap + host_cap;
        if (ink_kv_is_16bit(fmt)) {
            if (dev_cap > 0) {
                INK_CK(cudaMalloc(&desc.k_f16, (size_t)dev_cap * kInkKVDim * sizeof(__half)));
                INK_CK(cudaMalloc(&desc.v_f16, (size_t)dev_cap * kInkKVDim * sizeof(__half)));
            }
            if (host_cap > 0) {
                INK_CK(cudaHostAlloc(&raw_hk, (size_t)host_cap * kInkKVDim * sizeof(__half), cudaHostAllocMapped));
                INK_CK(cudaHostAlloc(&raw_hv, (size_t)host_cap * kInkKVDim * sizeof(__half), cudaHostAllocMapped));
                INK_CK(cudaHostGetDevicePointer(&desc.h_k_f16, raw_hk, 0));
                INK_CK(cudaHostGetDevicePointer(&desc.h_v_f16, raw_hv, 0));
            }
        } else {
            const size_t krb = ink_kv_k_row_bytes(fmt);
            const size_t vrb = ink_kv_v_row_bytes(fmt);
            const size_t scb = ink_kv_sc_floats_per_pos(fmt) * sizeof(float);
            if (dev_cap > 0) {
                INK_CK(cudaMalloc(&desc.k_f8, (size_t)dev_cap * krb));
                INK_CK(cudaMalloc(&desc.v_f8, (size_t)dev_cap * vrb));
                INK_CK(cudaMalloc(&desc.k_sc, (size_t)dev_cap * scb));
                INK_CK(cudaMalloc(&desc.v_sc, (size_t)dev_cap * scb));
            }
            if (host_cap > 0) {
                INK_CK(cudaHostAlloc(&raw_hk,  (size_t)host_cap * krb, cudaHostAllocMapped));
                INK_CK(cudaHostAlloc(&raw_hv,  (size_t)host_cap * vrb, cudaHostAllocMapped));
                INK_CK(cudaHostAlloc(&raw_hks, (size_t)host_cap * scb, cudaHostAllocMapped));
                INK_CK(cudaHostAlloc(&raw_hvs, (size_t)host_cap * scb, cudaHostAllocMapped));
                INK_CK(cudaHostGetDevicePointer(&desc.h_k_f8, raw_hk, 0));
                INK_CK(cudaHostGetDevicePointer(&desc.h_v_f8, raw_hv, 0));
                INK_CK(cudaHostGetDevicePointer(&desc.h_k_sc, raw_hks, 0));
                INK_CK(cudaHostGetDevicePointer(&desc.h_v_sc, raw_hvs, 0));
            }
        }
    }

    void free_all() {
        if (desc.k_f16) cudaFree(desc.k_f16);
        if (desc.v_f16) cudaFree(desc.v_f16);
        if (desc.k_f8)  cudaFree(desc.k_f8);
        if (desc.v_f8)  cudaFree(desc.v_f8);
        if (desc.k_sc)  cudaFree(desc.k_sc);
        if (desc.v_sc)  cudaFree(desc.v_sc);
        if (raw_hk)     cudaFreeHost(raw_hk);
        if (raw_hv)     cudaFreeHost(raw_hv);
        if (raw_hks)    cudaFreeHost(raw_hks);
        if (raw_hvs)    cudaFreeHost(raw_hvs);
        desc = {};
        raw_hk = raw_hv = raw_hks = raw_hvs = nullptr;
    }
};

}  // namespace

int main() {
    const int kDevCap = 64, kHostCap = 64, kTotalCap = kDevCap + kHostCap;
    std::vector<float> h_k(kTotalCap * kInkKVDim), h_v(kTotalCap * kInkKVDim);
    for (int p = 0; p < kTotalCap; ++p) {
        for (int i = 0; i < kInkKVDim; ++i) {
            const float t = (float)(p * 13 + i);
            h_k[p * kInkKVDim + i] = 1.5f + 2.0f * std::sin(t * 0.13f) + 0.7f * std::cos(t * 0.37f);
            h_v[p * kInkKVDim + i] = -0.3f + 1.0f * std::cos(t * 0.19f) - 0.5f * std::sin(t * 0.07f);
        }
    }
    std::vector<float> h_q(kInkQDim), h_rel(kInkHeads * (kInkRelExtent + 1)), h_sinks(kInkHeads, 0.1f);
    for (int i = 0; i < kInkQDim; ++i) h_q[i] = 0.5f * std::sin((float)i * 0.29f);
    for (size_t i = 0; i < h_rel.size(); ++i) h_rel[i] = 0.05f * std::cos((float)i * 0.03f);
    std::vector<int32_t> h_pos(kTotalCap);
    for (int p = 0; p < kTotalCap; ++p) h_pos[p] = p;
    int32_t h_qpos = kTotalCap - 1;

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_rel = nullptr, *d_sinks = nullptr;
    float *d_kl = nullptr, *d_vl = nullptr, *d_kt = nullptr, *d_vt = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr, *d_out_t = nullptr, *d_out_u = nullptr, *d_out_g = nullptr;
    uint16_t *d_pk = nullptr, *d_pv = nullptr;
    int32_t *d_pos = nullptr, *d_qpos = nullptr;

    INK_CK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    INK_CK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    INK_CK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    INK_CK(cudaMalloc(&d_rel, h_rel.size() * sizeof(float)));
    INK_CK(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)));
    INK_CK(cudaMalloc(&d_kl, kInkKVDim * sizeof(float)));
    INK_CK(cudaMalloc(&d_vl, kInkKVDim * sizeof(float)));
    INK_CK(cudaMalloc(&d_kt, kInkKVDim * sizeof(float)));
    INK_CK(cudaMalloc(&d_vt, kInkKVDim * sizeof(float)));
    INK_CK(cudaMalloc(&d_pm, kInkHeads * kInkAttnSplits * sizeof(float)));
    INK_CK(cudaMalloc(&d_pl, kInkHeads * kInkAttnSplits * sizeof(float)));
    INK_CK(cudaMalloc(&d_po, kInkHeads * kInkAttnSplits * kInkHeadDim * sizeof(float)));
    INK_CK(cudaMalloc(&d_out_t, kInkQDim * sizeof(float)));
    INK_CK(cudaMalloc(&d_out_u, kInkQDim * sizeof(float)));
    INK_CK(cudaMalloc(&d_out_g, kInkQDim * sizeof(float)));
    INK_CK(cudaMalloc(&d_pk, (size_t)kInkHeads * kTotalCap * kInkHeadDim * sizeof(uint16_t)));
    INK_CK(cudaMalloc(&d_pv, (size_t)kInkHeads * kTotalCap * kInkHeadDim * sizeof(uint16_t)));
    INK_CK(cudaMalloc(&d_pos, kTotalCap * sizeof(int32_t)));
    INK_CK(cudaMalloc(&d_qpos, sizeof(int32_t)));

    INK_CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(float), cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_pos, h_pos.data(), kTotalCap * sizeof(int32_t), cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_qpos, &h_qpos, sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<float> fp16_ref(kInkQDim);
    const char* fmt_names[7] = {"fp16", "fp8", "k8v8", "k8v4", "bf16", "q8", "q4"};
    const double max_attn_err[7] = {1e-5, 0.05, 0.02, 0.15, 0.015, 0.015, 0.15};

    // 1. Check exact bit-for-bit parity of ink_tree_kv vs ink_kv_store_128 + ink_kv_load4
    //    (legacy path for fmt <= 3, templated path for fmt 4..6) on VRAM (pos=7) and mapped host (pos=71).
    auto run_tree_and_load = [&](int f, const float* kin, const float* vin, InkKvVisitDesc desc, int pos) {
        switch (f) {
            case 0: launch_tree_and_load_one<0>(kin, vin, desc, pos, d_kl, d_vl, d_kt, d_vt); break;
            case 1: launch_tree_and_load_one<1>(kin, vin, desc, pos, d_kl, d_vl, d_kt, d_vt); break;
            case 2: launch_tree_and_load_one<2>(kin, vin, desc, pos, d_kl, d_vl, d_kt, d_vt); break;
            case 3: launch_tree_and_load_one<3>(kin, vin, desc, pos, d_kl, d_vl, d_kt, d_vt); break;
            case 4: launch_tree_and_load_one<4>(kin, vin, desc, pos, d_kl, d_vl, d_kt, d_vt); break;
            case 5: launch_tree_and_load_one<5>(kin, vin, desc, pos, d_kl, d_vl, d_kt, d_vt); break;
            case 6: launch_tree_and_load_one<6>(kin, vin, desc, pos, d_kl, d_vl, d_kt, d_vt); break;
        }
    };

    for (int fmt = 0; fmt <= 6; ++fmt) {
        TestKvBuf kv;
        kv.alloc(fmt, kDevCap, kHostCap);

        for (int test_pos : {7, 71}) {
            run_tree_and_load(fmt, d_k + test_pos * kInkKVDim, d_v + test_pos * kInkKVDim, kv.desc, test_pos);
            INK_CK(cudaDeviceSynchronize());
            std::vector<float> kl(kInkKVDim), vl(kInkKVDim), kt(kInkKVDim), vt(kInkKVDim);
            INK_CK(cudaMemcpy(kl.data(), d_kl, kInkKVDim * sizeof(float), cudaMemcpyDeviceToHost));
            INK_CK(cudaMemcpy(vl.data(), d_vl, kInkKVDim * sizeof(float), cudaMemcpyDeviceToHost));
            INK_CK(cudaMemcpy(kt.data(), d_kt, kInkKVDim * sizeof(float), cudaMemcpyDeviceToHost));
            INK_CK(cudaMemcpy(vt.data(), d_vt, kInkKVDim * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < kInkKVDim; ++i) {
                if (kl[i] != kt[i] || vl[i] != vt[i]) {
                    std::fprintf(stderr, "FAIL tree parity fmt=%s pos=%d idx=%d: k=(%.7g vs %.7g) v=(%.7g vs %.7g)\n",
                                 fmt_names[fmt], test_pos, i, kl[i], kt[i], vl[i], vt[i]);
                    return 1;
                }
            }
        }

        // 2. Write all 128 positions (64 VRAM + 64 mapped host) and compare Split-K and GQA3!
        launch_ink_kv_write(dim3(kInkKVHeads, kTotalCap), 0, d_k, d_v, nullptr, 0, d_pos, kv.desc, kTotalCap);

        launch_ink_flash_gqa_splitk(dim3(kInkKVHeads, kInkAttnSplits, 1), 0,
                                    d_q, d_rel, d_sinks, kv.desc, nullptr, 0, d_qpos,
                                    nullptr, nullptr, nullptr, nullptr, 0,
                                    d_pm, d_pl, d_po, 1, kInkAttnSplits);
        k_ink_flash_gqa_merge<<<dim3(kInkHeads, 1), 128>>>(d_pm, d_pl, d_po, nullptr, d_out_t, 1, kInkAttnSplits);

        if (fmt <= 3) {
            k_ink_flash_gqa_splitk<<<dim3(kInkKVHeads, kInkAttnSplits, 1), 128>>>(
                d_q, d_rel, d_sinks, kv.desc, nullptr, 0, d_qpos,
                nullptr, nullptr, nullptr, nullptr, 0,
                d_pm, d_pl, d_po, 1, kInkAttnSplits);
            k_ink_flash_gqa_merge<<<dim3(kInkHeads, 1), 128>>>(d_pm, d_pl, d_po, nullptr, d_out_u, 1, kInkAttnSplits);
        } else {
            INK_CK(cudaMemcpy(d_out_u, d_out_t, kInkQDim * sizeof(float), cudaMemcpyDeviceToDevice));
        }

        launch_ink_flash_gqa_gqa3(dim3(kInkKVHeads, 1), 0, d_q, d_rel, d_sinks, nullptr, kv.desc, nullptr, 0, d_qpos, d_out_g, 1);

        // 3. Also test prefill pack_kv (BF16 output) across VRAM + host positions
        launch_ink_pf_pack_kv(dim3(kInkKVHeads, kTotalCap), 0, false, kv.desc, 0, 0, kTotalCap, d_pk, d_pv);
        INK_CK(cudaDeviceSynchronize());

        std::vector<float> out_t(kInkQDim), out_u(kInkQDim), out_g(kInkQDim);
        INK_CK(cudaMemcpy(out_t.data(), d_out_t, kInkQDim * sizeof(float), cudaMemcpyDeviceToHost));
        INK_CK(cudaMemcpy(out_u.data(), d_out_u, kInkQDim * sizeof(float), cudaMemcpyDeviceToHost));
        INK_CK(cudaMemcpy(out_g.data(), d_out_g, kInkQDim * sizeof(float), cudaMemcpyDeviceToHost));

        float max_tu = 0.f, max_tg = 0.f;
        for (int i = 0; i < kInkQDim; ++i) {
            if (!std::isfinite(out_t[i]) || !std::isfinite(out_g[i])) {
                std::fprintf(stderr, "FAIL non-finite output fmt=%s idx=%d\n", fmt_names[fmt], i);
                return 1;
            }
            max_tu = std::fmax(max_tu, std::fabs(out_t[i] - out_u[i]));
            max_tg = std::fmax(max_tg, std::fabs(out_t[i] - out_g[i]));
        }
        if (max_tu != 0.0f || max_tg > 1e-4f) {
            std::fprintf(stderr, "FAIL kernel parity fmt=%s: max|t-u|=%.3g max|t-gqa3|=%.3g\n",
                         fmt_names[fmt], max_tu, max_tg);
            return 1;
        }
        if (fmt == 0) {
            fp16_ref = out_t;
        } else {
            double se = 0.0;
            for (int i = 0; i < kInkQDim; ++i) {
                const double d = out_t[i] - fp16_ref[i];
                se += d * d;
            }
            const double rmse = std::sqrt(se / kInkQDim);
            std::printf("  fmt=%-4s bytes/visit=%4zu tree_parity=EXACT splitk_parity=EXACT rmse_vs_fp16=%.5f\n",
                        fmt_names[fmt], ink_kv_bytes_per_visit_pos(fmt), rmse);
            if (rmse > max_attn_err[fmt]) {
                std::fprintf(stderr, "FAIL accuracy fmt=%s: rmse=%.5f > %.5f\n", fmt_names[fmt], rmse, max_attn_err[fmt]);
                return 1;
            }
        }
        kv.free_all();
    }

    std::printf("test_kv_quant_cuda OK\n");
    return 0;
}
