// GPU parity, CUDA Graph capture, and open_stream CPU-fallback regression test
// for glimmer::embed_lookup_q4k and glimmer::TokenStream.

#include "glimmer/kernels/embed_q4k.cuh"
#include "runner/session.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
    }
}

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct StreamTrace {
    std::vector<int> phase1; // short prompt: start -> next -> next ...
    std::vector<int> phase2; // len=495 prompt: crosses 512 -> 1024 decode bucket in next()
    std::vector<int> phase3; // after clear(): start(short) -> next -> next ...
};

std::vector<int> generate_via_stream(glimmer::TokenStream& s, const std::vector<int>& prompt, int target_tokens) {
    std::vector<int> emitted;
    int first = s.start(prompt, false);
    emitted.push_back(first);
    std::vector<int> delta;
    while (static_cast<int>(emitted.size()) < target_tokens) {
        delta.clear();
        if (!s.next(delta)) break;
        require(!delta.empty(), "TokenStream::next returned true with empty delta");
        emitted.insert(emitted.end(), delta.begin(), delta.end());
    }
    if (static_cast<int>(emitted.size()) > target_tokens) {
        emitted.resize(static_cast<size_t>(target_tokens));
    }
    return emitted;
}

StreamTrace run_stream_lifecycle(const std::string& gguf, const std::string& draft, int gpu, bool cpu_embed) {
    if (cpu_embed) {
        set_env_var("GLIMMER_GPU_EMBED", nullptr);
        set_env_var("GLIMMER_CPU_EMBED", "1");
    } else {
        set_env_var("GLIMMER_CPU_EMBED", nullptr);
        set_env_var("GLIMMER_GPU_EMBED", "1");
    }
    auto s = glimmer::open_stream(gguf, draft, {gpu}, 1, {}, nullptr, nullptr, 4096);
    require(s != nullptr, "open_stream returned null");

    const std::vector<int> short_prompt = {200022, 1428, 200023, 954, 7202, 27756, 92637};
    // Build a 495-token prompt so initial live bucket is 512 and next() crosses 512 -> 1024.
    std::vector<int> bucket_prompt = {200022, 1556, 200023};
    const int cycle[] = {954, 7202, 27756, 92637, 67072, 1278, 290, 37463, 10877, 26, 198};
    while (bucket_prompt.size() < 495) {
        bucket_prompt.push_back(cycle[bucket_prompt.size() % 11]);
    }

    StreamTrace tr;
    tr.phase1 = generate_via_stream(*s, short_prompt, 16);
    require(tr.phase1.size() >= 2, "phase1 must execute at least one next() round");
    tr.phase2 = generate_via_stream(*s, bucket_prompt, 24);
    require(tr.phase2.size() >= 20, "phase2 must cross the 512 -> 1024 bucket boundary");
    s->clear();
    tr.phase3 = generate_via_stream(*s, short_prompt, 16);
    require(tr.phase3 == tr.phase1, "phase3 after clear() must match phase1 exactly");
    return tr;
}

void run_stream_regression(const std::string& gguf, const std::string& draft, int gpu) {
    const StreamTrace gpu_tr = run_stream_lifecycle(gguf, draft, gpu, /*cpu_embed=*/false);
    const StreamTrace cpu_tr = run_stream_lifecycle(gguf, draft, gpu, /*cpu_embed=*/true);
    require(cpu_tr.phase1 == gpu_tr.phase1, "CPU vs GPU open_stream phase1 token mismatch");
    require(cpu_tr.phase2 == gpu_tr.phase2, "CPU vs GPU open_stream phase2 (bucket growth) token mismatch");
    require(cpu_tr.phase3 == gpu_tr.phase3, "CPU vs GPU open_stream phase3 (after clear) token mismatch");
    std::cout << "open_stream regression PASSED (" << (draft.empty() ? "no-draft" : "draft")
              << ", phase1=" << cpu_tr.phase1.size()
              << ", phase2=" << cpu_tr.phase2.size()
              << ", phase3=" << cpu_tr.phase3.size() << " exact match)\n";
}

uint16_t f32_to_fp16_bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

void pack_q4k_scales(const int sc[8], const int mn[8], uint8_t out[12]) {
    std::memset(out, 0, 12);
    for (int i = 0; i < 4; ++i) {
        out[i] = static_cast<uint8_t>((sc[i] & 63) | (((sc[i + 4] >> 4) & 3) << 6));
        out[i + 4] = static_cast<uint8_t>((mn[i] & 63) | (((mn[i + 4] >> 4) & 3) << 6));
        out[i + 8] = static_cast<uint8_t>((sc[i + 4] & 15) | ((mn[i + 4] & 15) << 4));
    }
}

void run_case(const uint8_t* dev_table, const std::vector<uint8_t>& host_table,
              int vocab, const std::vector<int>& all_ids, int pos_offset, int rows,
              bool raw, bool use_graph, const std::string& tag) {
    constexpr int H = glimmer::kQ4kEmbedHidden;
    constexpr uint16_t kSentinel = 0x3F80u;

    int* d_ids = nullptr;
    int* d_pos = nullptr;
    __nv_bfloat16* d_out = nullptr;
    ck(cudaMalloc(&d_ids, all_ids.size() * sizeof(int)), "malloc ids");
    ck(cudaMalloc(&d_pos, sizeof(int)), "malloc pos");
    ck(cudaMalloc(&d_out, static_cast<size_t>(rows) * H * sizeof(__nv_bfloat16)), "malloc out");
    ck(cudaMemcpy(d_ids, all_ids.data(), all_ids.size() * sizeof(int), cudaMemcpyHostToDevice), "cpy ids");
    ck(cudaMemcpy(d_pos, &pos_offset, sizeof(int), cudaMemcpyHostToDevice), "cpy pos");

    std::vector<uint16_t> init_buf(static_cast<size_t>(rows) * H, kSentinel);
    ck(cudaMemcpy(d_out, init_buf.data(), init_buf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "init out");

    cudaStream_t stream{};
    ck(cudaStreamCreate(&stream), "stream create");

    const int* pos_arg = (pos_offset > 0) ? d_pos : nullptr;
    if (use_graph) {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
        glimmer::embed_lookup_q4k<<<rows, 512, 0, stream>>>(dev_table, d_ids, d_out, pos_arg, vocab, raw);
        ck(cudaStreamEndCapture(stream, &graph), "end capture");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
        ck(cudaGraphLaunch(exec, stream), "launch graph");
        ck(cudaStreamSynchronize(stream), "sync graph");
        ck(cudaGraphExecDestroy(exec), "destroy exec");
        ck(cudaGraphDestroy(graph), "destroy graph");
    } else {
        glimmer::embed_lookup_q4k<<<rows, 512, 0, stream>>>(dev_table, d_ids, d_out, pos_arg, vocab, raw);
        ck(cudaStreamSynchronize(stream), "sync kernel");
    }

    std::vector<uint16_t> gpu_out(static_cast<size_t>(rows) * H, 0);
    ck(cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h out");

    std::vector<uint16_t> cpu_out(static_cast<size_t>(rows) * H, kSentinel);
    require(glimmer::embed_lookup_q4k_host_bf16(
                host_table.data(), all_ids.data() + pos_offset, rows, vocab, H, cpu_out.data(), raw),
            tag + ": host lookup failed");

    int exact_diffs = 0;
    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < gpu_out.size(); ++i) {
        const float g = glimmer::bf16_bits_to_f32_host(gpu_out[i]);
        const float c = glimmer::bf16_bits_to_f32_host(cpu_out[i]);
        require(std::isfinite(g) && std::isfinite(c), tag + ": nonfinite output");
        if (gpu_out[i] != cpu_out[i]) {
            ++exact_diffs;
            const float ad = std::abs(g - c);
            if (ad > max_abs_diff) max_abs_diff = ad;
        }
    }
    if (raw) {
        require(exact_diffs == 0,
                tag + ": raw BF16 mismatch count=" + std::to_string(exact_diffs));
    } else {
        // Float32 warp reduction vs double host reduction can differ by at most 1 BF16 ULP (~0.015).
        require(max_abs_diff <= 0.02f,
                tag + ": norm max_abs_diff=" + std::to_string(max_abs_diff));
    }

    // Verify skipped negative/OOB rows remained exact sentinel.
    for (int r = 0; r < rows; ++r) {
        const int tok = all_ids[static_cast<size_t>(pos_offset + r)];
        if (tok < 0 || tok >= vocab) {
            for (int i = 0; i < H; ++i) {
                require(gpu_out[static_cast<size_t>(r) * H + i] == kSentinel,
                        tag + ": skipped token row corrupted");
            }
        }
    }

    cudaStreamDestroy(stream);
    cudaFree(d_ids);
    cudaFree(d_pos);
    cudaFree(d_out);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string stream_gguf;
        std::string stream_draft;
        int stream_gpu = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--stream-test" && i + 1 < argc) {
                stream_gguf = argv[++i];
            } else if (arg == "--draft" && i + 1 < argc) {
                stream_draft = argv[++i];
            } else if (arg == "--gpu" && i + 1 < argc) {
                stream_gpu = std::stoi(argv[++i]);
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        if (!stream_gguf.empty()) {
            run_stream_regression(stream_gguf, stream_draft, stream_gpu);
            std::cout << "test_embed_q4k_gpu: ALL PASSED\n";
            return 0;
        }
        constexpr int V = 256;
        std::mt19937 rng(0x1199E4u);
        std::vector<uint8_t> table(static_cast<size_t>(V) * glimmer::kQ4kEmbedRowBytes, 0);
        for (int tok = 0; tok < V; ++tok) {
            for (int b = 0; b < glimmer::kQ4kEmbedSuperblocks; ++b) {
                const uint16_t d_bits = f32_to_fp16_bits(0.001f * static_cast<float>((rng() % 200) + 1));
                const uint16_t m_bits = f32_to_fp16_bits(0.001f * static_cast<float>(rng() % 200));
                int sc[8], mn[8];
                for (int s = 0; s < 8; ++s) {
                    sc[s] = static_cast<int>(rng() & 63u);
                    mn[s] = static_cast<int>(rng() & 63u);
                }
                uint8_t* blk = table.data() + static_cast<size_t>(tok) * glimmer::kQ4kEmbedRowBytes +
                               static_cast<size_t>(b) * 144u;
                blk[0] = static_cast<uint8_t>(d_bits & 0xFFu);
                blk[1] = static_cast<uint8_t>(d_bits >> 8);
                blk[2] = static_cast<uint8_t>(m_bits & 0xFFu);
                blk[3] = static_cast<uint8_t>(m_bits >> 8);
                pack_q4k_scales(sc, mn, blk + 4);
                for (int i = 0; i < 128; ++i) {
                    blk[16 + i] = static_cast<uint8_t>(rng() & 0xFFu);
                }
            }
        }

        // 1) Device VRAM table
        uint8_t* d_vram = nullptr;
        ck(cudaMalloc(&d_vram, table.size()), "malloc vram table");
        ck(cudaMemcpy(d_vram, table.data(), table.size(), cudaMemcpyHostToDevice), "cpy vram table");

        // 2) Host-mapped zero-copy table
        void* h_pinned = nullptr;
        uint8_t* d_mapped = nullptr;
        ck(cudaHostAlloc(&h_pinned, table.size(), cudaHostAllocMapped | cudaHostAllocPortable), "host alloc");
        std::memcpy(h_pinned, table.data(), table.size());
        ck(cudaHostGetDevicePointer(&d_mapped, h_pinned, 0), "host dev ptr");

        std::vector<int> ids512(520);
        for (size_t i = 0; i < ids512.size(); ++i) {
            if (i % 37 == 5) ids512[i] = -1;
            else if (i % 53 == 7) ids512[i] = V + 3;
            else ids512[i] = static_cast<int>(rng() % V);
        }

        // Test T=1 (decode), T=16 (draft/verify), T=128 (ubatch=128), T=512 (ubatch=512),
        // raw & normalized, VRAM & host-mapped, direct & CUDA Graph capture+replay!
        run_case(d_vram, table, V, ids512, 0, 1, false, true, "vram_T1_norm_graph");
        run_case(d_vram, table, V, ids512, 0, 16, true, true, "vram_T16_raw_graph");
        run_case(d_vram, table, V, ids512, 4, 128, false, false, "vram_T128_norm_pos");
        run_case(d_vram, table, V, ids512, 8, 512, true, false, "vram_T512_raw_pos");
        run_case(d_mapped, table, V, ids512, 0, 1, false, true, "host_T1_norm_graph");
        run_case(d_mapped, table, V, ids512, 4, 128, false, true, "host_T128_norm_graph");

        cudaFreeHost(h_pinned);
        cudaFree(d_vram);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    std::cout << "test_embed_q4k_gpu: ALL PASSED\n";
    return 0;
}
