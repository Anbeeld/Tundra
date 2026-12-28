// SPDX-License-Identifier: MIT
// Native CUDA writers and readers, with a CPU oracle. Page 1 is host-only;
// pages 0 and 2 swap physical addresses. The host copy stays in logical order.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace k = strata::kernels;
namespace {
constexpr int cells = 12, width = 512, count = cells * width, selected = 8;
enum class Format { Fp16, Bf16, Fp8, Int8, Q4 };
enum class Writer { Steps, Single, Groups, Indirect };
struct Buffer {
    alignas(16) uint16_t words[2][count];
    alignas(16) uint8_t packed[2][count / 32 * sizeof(k::block_q4_0)];
    alignas(16) int8_t codes[2][count];
    uint16_t scales[2][count / 64];
};
struct Fixture {
    Buffer gpu, host;
    alignas(16) float values[2][count];
    alignas(16) uint16_t gathered[2][selected * width];
    alignas(16) float query[24 * 256], attention[24 * 256];
    int32_t pages[3] = {2, -1, 0};
    int32_t steps[cells * k::kStepCount]{};
    int32_t ids[selected] = {11, 1, 9, 0, 10, 2, 3, 8};
    k::QsaAttnPools pools[cells]{};
};

void check(bool ok, int line) {
    if (!ok) { std::fprintf(stderr, "kv_paged_codec_test: failure at %d\n", line); std::exit(1); }
}
#define CHECK(x) check((x), __LINE__)

void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_paged_codec_test: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

// Two 16-cell value tiles. All V entries are 1, so any correctly
// normalized attention must also be 1. The first tile's softmax weight
// exp(-82) would overflow a naive reciprocal power-of-two rescaling.
void tiny_int8_tail() {
    const auto s = k::qsa_real_shapes();
    if (s.n_head != 16) return;  // the eight-head-per-KV-head TC path
    constexpr int n = 32, heads = 16, dim = 256, batch = 2;
    struct Tile {
        int8_t key[n * width], value[n * width];
        uint16_t scale[n * width / 64];
        int32_t pages[n / 4], ids[batch * n], steps[batch * k::kStepCount], length;
        float q[batch * heads * dim], out[batch * heads * dim];
    };
    Tile h{};
    h.length = n;
    for (int j = 0; j < n / 4; ++j) h.pages[j] = j;
    for (int j = 0; j < batch * n; ++j) h.ids[j] = j % n;
    for (int j = 0; j < batch; ++j) {
        h.steps[j * k::kStepCount + k::kStepPos] = n - 1;
        h.steps[j * k::kStepCount + k::kStepWidth] = n;
    }
    for (int j = 0; j < batch * heads; ++j) h.q[j * dim] = 16.0f;
    for (int j = 0; j < n; ++j) h.key[j * dim] = -82;  // first 16 cells x 2 KV heads
    for (auto& x : h.value) x = 1;
    for (auto& x : h.scale) x = k::f16_from_f32(1.0f);
    Tile* d = nullptr;
    float* scratch = nullptr;
    cuda_check(cudaMalloc(&d, sizeof(h)));
    cuda_check(cudaMemcpy(d, &h, sizeof(h), cudaMemcpyHostToDevice));
    cuda_check(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(n + 16, s) * sizeof(float)));
    k::kv_set_fp8(false);
    k::QsaAttnPools p{};
    p.page_table = d->pages;
    p.k_q = d->key;
    p.v_q = d->value;
    p.k_scale = p.v_scale = d->scale;
    auto verify = [&]() {
        cuda_check(cudaMemcpy(h.out, d->out, sizeof(h.out), cudaMemcpyDeviceToHost));
        for (float v : h.out) CHECK(std::isfinite(v) && std::abs(v - 1.0f) < 1e-5f);
    };
    k::qsa_decode_attn_batch(d->q, p, d->ids, d->steps, n, s, scratch, d->out, batch, nullptr);
    verify();
    cuda_check(cudaMemset(d->out, 0xff, sizeof(h.out)));
    CHECK(k::qsa_decode_attn_verify_shared(d->q, p, d->ids, &d->length, d->steps, n, s,
                                           scratch, d->out, batch, nullptr));
    verify();
    cuda_check(cudaFree(scratch));
    cuda_check(cudaFree(d));
}

void exercise(Format fmt, Writer writer = Writer::Steps) {
    const bool q4 = fmt == Format::Q4, fp8 = fmt == Format::Fp8;
    const bool wide = fmt == Format::Fp16 || fmt == Format::Bf16;
    const auto s = k::qsa_real_shapes();
    CHECK(s.page_size == 4 && s.n_head_kv == 2 && s.head_dim == 256);
    CHECK(s.n_head == 16 || s.n_head == 24);
    k::kv_set_fp8(fp8);
    CHECK(k::kv_fp8_enabled() == fp8);
    Fixture x{};
    for (int h = 0; h < s.n_head; ++h) x.query[h * 256 + 63] = (h + 1) / 256.0f;
    for (int i = 0; i < cells; ++i) x.steps[i * k::kStepCount + k::kStepPos] = i;
    x.steps[k::kStepWidth] = selected;
    for (int v = 0; v < 2; ++v) {
        for (int i = 0; i < count; ++i) {
            float f = static_cast<float>((i * 29 + v * 53) % 249 - 124) / 16.0f;
            if (i % 32 == 0) f = v ? -8.0f : 8.0f;
            if (i >= width && i < width + 64) f = 0.0f;
            if (fp8 && i < width) {  // every finite E4M3 magnitude, including subnormals
                f = k::kv_fp8_to_f32(static_cast<uint8_t>(i % 127));
                if (i % 64 == 63) f = 448.0f;
                if (v) f = -f;
            }
            x.values[v][i] = wide ? f + (i % 5) / 256.0f : f;
        }
    }
    Fixture* device = nullptr;
    cuda_check(cudaMalloc(&device, sizeof(Fixture)));
    cuda_check(cudaMemcpy(device, &x, sizeof(Fixture), cudaMemcpyHostToDevice));
    auto& g = device->gpu;
    k::KvHostPools host{};
    if (wide) {
        const auto storage = fmt == Format::Bf16 ? strata::memory::KvFormat::Bf16 : strata::memory::KvFormat::Fp16;
        host.k_pool = device->host.words[0]; host.v_pool = device->host.words[1];
        k::kv_append_steps(g.words[0], g.words[1], device->pages, device->steps, k::kStepCount,
                           device->values[0], device->values[1], width, cells, s, nullptr, &host, storage);
        k::kv_gather_step(g.words[0], g.words[1], device->pages, device->ids, device->steps, selected, s,
                          device->gathered[0], device->gathered[1], nullptr);
    } else if (q4) {
        host.k_q4 = device->host.packed[0]; host.v_q4 = device->host.packed[1];
        k::kv_append_q4_steps(g.packed[0], g.packed[1], device->pages, device->steps, k::kStepCount,
                              cells, device->values[0], device->values[1], s, nullptr, &host);
        k::kv_gather_q4_step(g.packed[0], g.packed[1], device->pages, device->ids, device->steps, selected, s,
                             device->gathered[0], device->gathered[1], nullptr);
    } else {
        host.k_q = device->host.codes[0]; host.v_q = device->host.codes[1];
        host.k_scale = device->host.scales[0]; host.v_scale = device->host.scales[1];
        const float* key = device->values[0];
        const float* value = device->values[1];
        if (writer == Writer::Single) {
            for (int i = 0; i < cells; ++i)
                k::kv_append_q8_step(g.codes[0], g.codes[1], g.scales[0], g.scales[1], device->pages,
                                     device->steps + i * k::kStepCount, key + i * width, value + i * width, s, nullptr, &host);
        } else if (writer == Writer::Groups) {
            k::KvAppendQ8Groups groups{};
            groups.ng = 2;
            for (int i = 0; i < groups.ng; ++i)
                groups.group[i] = {g.codes[0], g.codes[1], g.scales[0], g.scales[1], device->pages,
                                   host, i * (cells / 2), cells / 2};
            k::kv_append_q8_groups(groups, device->steps, k::kStepCount, key, value, width, cells, s, nullptr);
        } else if (writer == Writer::Indirect) {
            for (auto& p : x.pools) {
                p.k_q = g.codes[0]; p.v_q = g.codes[1];
                p.k_scale = g.scales[0]; p.v_scale = g.scales[1];
                p.page_table = device->pages;
            }
            cuda_check(cudaMemcpy(device->pools, x.pools, sizeof(x.pools), cudaMemcpyHostToDevice));
            k::kv_append_q8_indirect(device->pools, device->steps, k::kStepCount, key, value, width, cells, s, nullptr);
        } else {
            k::kv_append_q8_steps(g.codes[0], g.codes[1], g.scales[0], g.scales[1], device->pages, device->steps,
                                  k::kStepCount, key, value, width, cells, s, nullptr, &host);
        }
        k::kv_gather_q8_step(g.codes[0], g.codes[1], g.scales[0], g.scales[1], device->pages, device->ids,
                             device->steps, selected, s, device->gathered[0], device->gathered[1], nullptr);
    }
    cuda_check(cudaMemcpy(&x, device, sizeof(Fixture), cudaMemcpyDeviceToHost));
    // A hole in the middle must contribute neither a value nor a softmax weight.
    constexpr int hole = 5;
    if (writer == Writer::Steps) {
        k::QsaAttnPools p{};
        p.page_table = device->pages;
        if (wide) {
            p.k_pool = g.words[0]; p.v_pool = g.words[1];
            p.storage = fmt == Format::Bf16 ? strata::memory::KvFormat::Bf16 : strata::memory::KvFormat::Fp16;
        } else if (q4) {
            p.k_q4 = g.packed[0]; p.v_q4 = g.packed[1];
        } else {
            p.k_q = g.codes[0]; p.v_q = g.codes[1];
            p.k_scale = g.scales[0]; p.v_scale = g.scales[1];
        }
        const int32_t missing = 4;
        cuda_check(cudaMemcpy(device->ids + hole, &missing, sizeof(missing), cudaMemcpyHostToDevice));
        float* scratch = nullptr;
        cuda_check(cudaMalloc(&scratch, k::qsa_decode_attn_scratch_floats(selected, s) * sizeof(float)));
        k::qsa_decode_attn_step(device->query, p, device->ids, device->steps, selected, s, scratch, device->attention, nullptr);
        cuda_check(cudaMemcpy(x.attention, device->attention, sizeof(x.attention), cudaMemcpyDeviceToHost));
        // T=1 of the batched entry can use tensor cores. Both slot
        // descriptors must match that entry bitwise, even at a page hole.
        const auto bytes = static_cast<size_t>(s.n_head * s.head_dim) * sizeof(float);
        float batch[24 * 256], slot[24 * 256];
        k::qsa_decode_attn_batch(device->query, p, device->ids, device->steps, selected, s,
                                 scratch, device->attention, 1, nullptr);
        cuda_check(cudaMemcpy(batch, device->attention, bytes, cudaMemcpyDeviceToHost));
        k::QsaAttnPoolsRows rows{};
        rows.n = 1;
        rows.p[0] = p;
        cuda_check(cudaMemset(device->attention, 0xff, bytes));
        k::qsa_decode_attn_batch_rows(device->query, rows, device->ids, device->steps, selected, s,
                                      scratch, device->attention, 1, nullptr);
        cuda_check(cudaMemcpy(slot, device->attention, bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(batch, slot, bytes) == 0);
        cuda_check(cudaMemcpy(device->pools, &p, sizeof(p), cudaMemcpyHostToDevice));
        cuda_check(cudaMemset(device->attention, 0xff, bytes));
        CHECK(k::qsa_decode_attn_slots_indirect(device->query, device->pools, wide ? 0 : q4 ? 2 : 1, fp8,
                                                device->ids, device->steps, selected, s,
                                                scratch, device->attention, 1, nullptr));
        cuda_check(cudaMemcpy(slot, device->attention, bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(batch, slot, bytes) == 0);
        cuda_check(cudaFree(scratch));
    }
    cuda_check(cudaFree(device));
    float decoded[2][count]{};
    for (int v = 0; v < 2; ++v) {
        const int block = wide ? 1 : (q4 ? 32 : 64);
        for (int i = 0; i < count; i += block) {
            const int t = i / width, head = (i % width) / 256, col = i % 256;
            const float* a = x.values[v] + i;
            float peak = 0;
            for (int d = 0; d < block; ++d)
                if (std::abs(a[d]) > std::abs(peak) || (std::abs(a[d]) == std::abs(peak) && a[d] > peak))
                    peak = a[d];
            const float scale = q4 ? peak / -8.0f : std::abs(peak) / (fp8 ? 448.0f : 127.0f);
            const uint16_t bits = k::f16_from_f32(scale);
            const float stored = k::f32_from_f16(bits);
            // The indirect writer is VRAM-only by contract.
            for (int plane = 0; plane < (writer == Writer::Indirect ? 1 : 2); ++plane) {
                const int page = plane ? t / 4 : x.pages[t / 4];
                if (page < 0) continue;
                const auto& buf = plane ? x.host : x.gpu;
                const int at = ((page * 2 + head) * 4 + t % 4) * 256 + col;
                if (wide) {
                    const auto u = std::bit_cast<uint32_t>(*a);
                    const auto bf = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                    const auto word = fmt == Format::Bf16 ? bf : k::f16_from_f32(*a);
                    CHECK(buf.words[v][at] == word);
                    decoded[v][i] = fmt == Format::Bf16 ? std::bit_cast<float>(static_cast<uint32_t>(bf) << 16)
                                                        : k::f32_from_f16(word);
                    for (int j = 0; j < selected; ++j)
                        if (x.ids[j] == t) CHECK(x.gathered[v][j * width + head * 256 + col] == word);
                    continue;
                }
                for (int d = 0; d < block; ++d) {
                    float value;
                    if (q4) {
                        const auto* b = buf.packed[v] + at / 32 * sizeof(k::block_q4_0);
                        CHECK((b[0] | (b[1] << 8)) == bits);
                        const int code = (b[2 + d % 16] >> (d < 16 ? 0 : 4)) & 15;
                        const float r = scale ? a[d] / scale : 0.0f;
                        CHECK(code == std::clamp(static_cast<int>(r + 8.5f), 0, 15));
                        value = static_cast<float>(code - 8) * stored;
                    } else {
                        CHECK(buf.scales[v][at / 64] == bits);
                        const int code = buf.codes[v][at + d];
                        const float r = stored ? a[d] / stored : 0.0f;
                        if (fp8) {
                            CHECK(static_cast<uint8_t>(code) == k::kv_fp8_from_f32(r));
                            value = k::kv_fp8_to_f32(static_cast<uint8_t>(code)) * stored;
                        } else {
                            CHECK(code == std::clamp(static_cast<int>(std::nearbyint(r)), -127, 127));
                            value = static_cast<float>(code) * stored;
                        }
                    }
                    decoded[v][i + d] = value;
                    for (int j = 0; j < selected; ++j)
                        if (x.ids[j] == t) CHECK(x.gathered[v][j * width + head * 256 + col + d] == k::f16_from_f32(value));
                }
            }
        }
    }
    if (writer != Writer::Steps) return;
    for (int h = 0; h < s.n_head; ++h) {
        double sum = 0.0, acc[256]{};
        for (int j = 0; j < selected; ++j) {
            if (j == hole) continue;
            const int at = x.ids[j] * width + (h / (s.n_head / 2)) * 256;
            const double weight = std::exp(x.query[h * 256 + 63] * decoded[0][at + 63] / 16.0);
            sum += weight;
            for (int d = 0; d < 256; ++d) acc[d] += weight * decoded[1][at + d];
        }
        for (int d = 0; d < 256; ++d) {
            const double expected = acc[d] / sum;
            CHECK(std::abs(x.attention[h * 256 + d] - expected) < 1e-4 + 2e-5 * std::abs(expected));
        }
    }
}
}  // namespace

int main() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && devices == 0)) {
        std::puts("kv_paged_codec_test: no CUDA device, skipped");
        return 77;
    }
    cuda_check(status);
    tiny_int8_tail();
    for (auto fmt : {Format::Fp16, Format::Bf16, Format::Q4}) exercise(fmt);
    for (auto writer : {Writer::Steps, Writer::Single, Writer::Groups, Writer::Indirect}) {
        exercise(Format::Fp8, writer);
        exercise(Format::Int8, writer);
    }
    std::puts("kv_paged_codec_test: FP16, BF16, E4M3, INT8 and Q4_0 OK");
}
