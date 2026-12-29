// tests/core/unsloth_ud35_test.cpp - Host unit tests for Unsloth UD3.5 support:
//   1. Asymmetric CPU expert execution (`gate_type != up_type`) vs FP32 `dequant_row` reference across
//      IQ1_S/IQ2_XS, IQ1_M/IQ2_XS, IQ2_XXS/IQ2_XS, IQ2_S/IQ3_S, plus exact parity when gate_type == up_type.
//   2. Backwards compatibility of `native_experts.txt` v3/v4 (single gu_type) and asymmetric v4 (`gt,ut`),
//      including synthetic GGUF shard validation/loading and malformed token rejection.
//   3. Native `arch=dflash` GGUF parser (`parse_dflash2_gguf`) for Q4_K_M and Q8_0 layouts, 1-based -> 0-based
//      tap conversion, `pack_tap = "block-input"`, plus strict error rejection on non-dflash / malformed / truncated GGUFs.
//   4. `Prefill::effective_lm_margin_bytes` contract for default (24 GB unchanged) and explicit `--vram-reserve-mib`.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/dflash2_gguf.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/pinned.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_asym.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace scpu = strata::kernels::cpu;
namespace sq = strata::quant;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-unsloth-ud35-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_text(const fs::path& p, const std::string& s) {
    std::ofstream out(p, std::ios::binary);
    out.write(s.data(), (std::streamsize) s.size());
}

// Generate `rows` quantized rows of length `n` in GGUF type `t` with finite fp16 block scales.
std::vector<uint8_t> make_valid_quant_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = sq::row_bytes(t, n);
    const sq::TypeInfo* ti = sq::type_info(t);
    const size_t bs = ti ? ti->bytes : 0;
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte_d(0, 255), ex_d(3, 7), man_d(0, 1023), sgn_d(0, 1);
    for (auto& b : w) b = (uint8_t) byte_d(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        const uint16_t h = (uint16_t) ((sgn_d(rng) ? 0x8000u : 0u) | ((uint32_t) ex_d(rng) << 10) | (uint32_t) man_d(rng));
        if (t == 29) {
            // IQ1_M packs fp16 scale bits across the top 4 bits of the 4 u16 words at bytes 48..55.
            uint16_t sc[4];
            std::memcpy(sc, &w[o + 48], 8);
            sc[0] = (uint16_t) ((sc[0] & 0x0fffu) | ((h & 0x000fu) << 12));
            sc[1] = (uint16_t) ((sc[1] & 0x0fffu) | ((h & 0x00f0u) << 8));
            sc[2] = (uint16_t) ((sc[2] & 0x0fffu) | ((h & 0x0f00u) << 4));
            sc[3] = (uint16_t) ((sc[3] & 0x0fffu) | (h & 0xf000u));
            std::memcpy(&w[o + 48], sc, 8);
        } else {
            std::memcpy(&w[o], &h, 2);
            if (t == 12 || t == 13) {  // Q4_K / Q5_K also have dmin at +2
                const uint16_t m = (uint16_t) ((sgn_d(rng) ? 0x8000u : 0u) | ((uint32_t) (ex_d(rng) - 1) << 10) | (uint32_t) man_d(rng));
                std::memcpy(&w[o + 2], &m, 2);
            }
        }
    }
    return w;
}

// ---------------------------------------------------------------------------
// 1. Asymmetric CPU expert execution vs FP32 dequant_row reference
// ---------------------------------------------------------------------------
void test_asym_cpu_experts() {
    std::printf("[1] Asymmetric CPU expert execution vs FP32 reference\n");
    constexpr int64_t D = 512;
    constexpr int64_t N = 256;
    std::mt19937 rng(20260417u);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> x((size_t) D);
    for (float& v : x) v = xd(rng);

    struct Pair { int gt; int ut; int dt; const char* label; };
    const Pair pairs[] = {
        {19, 17, 17, "IQ1_S / IQ2_XS / IQ2_XS"},
        {29, 17, 17, "IQ1_M / IQ2_XS / IQ2_XS"},
        {16, 17, 17, "IQ2_XXS / IQ2_XS / IQ2_XS"},
        {22, 21, 21, "IQ2_S / IQ3_S / IQ3_S"},
    };

    for (const auto& p : pairs) {
        scpu::NativeFmt nf{};
        scpu::NativeAsymFmt af{};
        std::string ferr;
        const bool ok = scpu::native_fmt_asym(p.gt, p.ut, p.dt, D, N, nf, af, ferr);
        check(ok && af.asym, std::string(p.label) + ": native_fmt_asym ok and asymmetric" + (ok ? "" : ": " + ferr));
        if (!ok) continue;

        auto wg = make_valid_quant_rows(p.gt, N, D, rng);
        auto wu = make_valid_quant_rows(p.ut, N, D, rng);
        auto wd = make_valid_quant_rows(p.dt, D, N, rng);

        std::vector<uint8_t> blob(nf.bytes);
        std::memcpy(blob.data(), wg.data(), wg.size());
        std::memcpy(blob.data() + nf.up_off, wu.data(), wu.size());
        std::memcpy(blob.data() + nf.down_off, wd.data(), wd.size());

        // Compute FP32 reference via dequant_row
        std::vector<float> row_d((size_t) D), h_ref((size_t) N);
        const size_t grb = sq::row_bytes(p.gt, D);
        const size_t urb = sq::row_bytes(p.ut, D);
        const size_t drb = sq::row_bytes(p.dt, N);
        for (int64_t r = 0; r < N; ++r) {
            sq::dequant_row((sq::Type) p.gt, wg.data() + (size_t) r * grb, row_d.data(), D);
            double g = 0.0;
            for (int64_t j = 0; j < D; ++j) g += (double) row_d[(size_t) j] * (double) x[(size_t) j];
            sq::dequant_row((sq::Type) p.ut, wu.data() + (size_t) r * urb, row_d.data(), D);
            double u = 0.0;
            for (int64_t j = 0; j < D; ++j) u += (double) row_d[(size_t) j] * (double) x[(size_t) j];
            const double sg = g / (1.0 + std::exp(-g));
            h_ref[(size_t) r] = (float) (sg * u);
        }
        std::vector<float> row_n((size_t) N), y_ref((size_t) D);
        for (int64_t r = 0; r < D; ++r) {
            sq::dequant_row((sq::Type) p.dt, wd.data() + (size_t) r * drb, row_n.data(), N);
            double acc = 0.0;
            for (int64_t j = 0; j < N; ++j) acc += (double) row_n[(size_t) j] * (double) h_ref[(size_t) j];
            y_ref[(size_t) r] = (float) acc;
        }

        // Run native_gu_rows_asym + native_down_rows (the exact CPU expert path)
        std::vector<uint8_t> qa_g(nf.act_bytes), qa_u(scpu::native_act_bytes_for(af.up_act, (int) D)), qh(nf.h_bytes);
        scpu::native_quant_act(nf, x.data(), qa_g.data());
        scpu::native_quant_act_type(af.up_act, x.data(), (int) D, qa_u.data());
        std::vector<float> h_got((size_t) N), y_got((size_t) D, 0.0f);
        const void* g_ptrs[1] = {qa_g.data()};
        const void* u_ptrs[1] = {qa_u.data()};
        float* h_ptrs[1] = {h_got.data()};
        scpu::native_gu_rows_asym(nf, af, blob.data(), g_ptrs, u_ptrs, 1, h_ptrs, 0, (int) N);
        scpu::native_quant_h(nf, h_got.data(), qh.data());
        const void* qh_ptrs[1] = {qh.data()};
        float* y_ptrs[1] = {y_got.data()};
        scpu::native_down_rows(nf, blob.data(), qh_ptrs, 1, y_ptrs, 0, (int) D);

        double max_h = 0.0, rms_h = 0.0, ref_h = 0.0;
        for (int64_t i = 0; i < N; ++i) {
            const double e = std::abs((double) h_got[(size_t) i] - (double) h_ref[(size_t) i]);
            max_h = (std::max)(max_h, e);
            rms_h += e * e;
            ref_h += (double) h_ref[(size_t) i] * (double) h_ref[(size_t) i];
        }
        const double rel_h = std::sqrt(rms_h / (std::max)(ref_h, 1e-12));

        double max_y = 0.0, rms_y = 0.0, ref_y = 0.0;
        for (int64_t i = 0; i < D; ++i) {
            const double e = std::abs((double) y_got[(size_t) i] - (double) y_ref[(size_t) i]);
            max_y = (std::max)(max_y, e);
            rms_y += e * e;
            ref_y += (double) y_ref[(size_t) i] * (double) y_ref[(size_t) i];
        }
        const double rel_y = std::sqrt(rms_y / (std::max)(ref_y, 1e-12));
        check(std::isfinite(rel_h) && rel_h < 0.03 && std::isfinite(rel_y) && rel_y < 0.04,
              std::string(p.label) + ": CPU rel_h=" + std::to_string(rel_h) + " rel_y=" + std::to_string(rel_y));
    }

    // Symmetric parity check: when gt == ut, native_gu_rows_asym must be bit-identical to native_gu_rows.
    {
        scpu::NativeFmt sym{}, nf{};
        scpu::NativeAsymFmt af{};
        std::string ferr;
        const bool ok1 = scpu::native_fmt(17, 17, D, N, sym, ferr);
        const bool ok2 = scpu::native_fmt_asym(17, 17, 17, D, N, nf, af, ferr);
        auto wg = make_valid_quant_rows(17, N, D, rng);
        auto wu = make_valid_quant_rows(17, N, D, rng);
        std::vector<uint8_t> blob(sym.bytes, 0);
        std::memcpy(blob.data(), wg.data(), wg.size());
        std::memcpy(blob.data() + sym.up_off, wu.data(), wu.size());
        std::vector<uint8_t> qa(sym.act_bytes);
        scpu::native_quant_act(sym, x.data(), qa.data());
        std::vector<float> h1((size_t) N), h2((size_t) N);
        const void* a_ptrs[1] = {qa.data()};
        float* h1_ptrs[1] = {h1.data()};
        float* h2_ptrs[1] = {h2.data()};
        scpu::native_gu_rows(sym, blob.data(), a_ptrs, 1, h1_ptrs, 0, (int) N);
        scpu::native_gu_rows_asym(nf, af, blob.data(), a_ptrs, a_ptrs, 1, h2_ptrs, 0, (int) N);
        check(ok1 && ok2 && !af.asym && h1 == h2,
              "IQ2_XS/IQ2_XS symmetric: native_gu_rows_asym bit-exact match with native_gu_rows");
    }
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 writer (supports bool type 7 + u32/i32/f32/str/u32-array)
// ---------------------------------------------------------------------------
struct MiniKv {
    std::string key;
    uint32_t type = 8;  // 4 u32, 5 i32, 6 f32, 7 bool, 8 str, 9 array
    std::string s;
    uint64_t u = 0;
    float f = 0.0f;
    bool b = false;
    uint32_t arr_elem = 4;  // 4 u32, 5 i32, 7 bool
    std::vector<uint32_t> arr;
};

struct MiniTensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 0;
    uint8_t seed = 1;
    bool custom_offset = false;
    uint64_t offset_override = 0;
};

struct MiniWritten {
    uint64_t data_start = 0;
    std::vector<uint64_t> offsets;
    std::vector<uint64_t> bytes;
};

MiniWritten write_mini_gguf(const fs::path& path, const std::vector<MiniKv>& kvs,
                            const std::vector<MiniTensor>& ts, uint64_t truncate_tail = 0,
                            uint32_t magic = 0x46554747u) {
    std::vector<uint8_t> buf;
    auto put = [&](const void* p, size_t n) { buf.insert(buf.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto put32 = [&](uint32_t v) { put(&v, 4); };
    auto put64 = [&](uint64_t v) { put(&v, 8); };
    auto puts = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
    put32(magic);
    put32(3);
    put64(ts.size());
    put64(kvs.size());
    for (const auto& k : kvs) {
        puts(k.key);
        put32(k.type);
        if (k.type == 8) puts(k.s);
        else if (k.type == 4 || k.type == 5) { uint32_t v = (uint32_t) k.u; put(&v, 4); }
        else if (k.type == 6) put(&k.f, 4);
        else if (k.type == 7) { uint8_t v = k.b ? 1 : 0; put(&v, 1); }
        else if (k.type == 9) {
            put32(k.arr_elem);
            put64(k.arr.size());
            if (k.arr_elem == 7) {
                for (uint32_t x : k.arr) { uint8_t v = x ? 1 : 0; put(&v, 1); }
            } else {
                for (uint32_t x : k.arr) put32(x);
            }
        }
    }
    MiniWritten w;
    uint64_t at = 0;
    for (const auto& t : ts) {
        uint64_t nb = 0;
        if (t.type == 0) {
            uint64_t ne = 1;
            for (uint64_t d : t.shape) ne *= d;
            nb = ne * 4u;
        } else if (t.type == 1 || t.type == 30) {
            uint64_t ne = 1;
            for (uint64_t d : t.shape) ne *= d;
            nb = ne * 2u;
        } else if (!t.shape.empty()) {
            uint64_t rows = 1;
            for (size_t di = 1; di < t.shape.size(); ++di) rows *= t.shape[di];
            nb = rows * (uint64_t) sq::row_bytes((int) t.type, (int64_t) t.shape[0]);
        }
        const uint64_t rec_off = t.custom_offset ? t.offset_override : at;
        w.offsets.push_back(rec_off);
        w.bytes.push_back(nb);
        puts(t.name);
        put32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) put64(d);
        put32(t.type);
        put64(rec_off);
        at = (at + nb + 31u) & ~uint64_t(31u);
    }
    while (buf.size() & 31u) buf.push_back(0);
    w.data_start = buf.size();
    for (size_t i = 0; i < ts.size(); ++i) {
        const size_t start = buf.size();
        const uint64_t nb = w.bytes[i];
        buf.resize(start + (size_t) nb);
        for (uint64_t j = 0; j < nb; ++j)
            buf[start + (size_t) j] = (uint8_t) ((ts[i].seed * 131u + j * 7u) & 0xffu);
        while (buf.size() & 31u) buf.push_back(0);
    }
    if (truncate_tail > 0 && truncate_tail < buf.size())
        buf.resize(buf.size() - (size_t) truncate_tail);
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) buf.data(), (std::streamsize) buf.size());
    return w;
}

// ---------------------------------------------------------------------------
// 2. native_experts.txt backwards compatibility (v3/v4) + asymmetric v4
// ---------------------------------------------------------------------------
void test_native_experts_layout() {
    std::printf("[2] native_experts.txt v3/v4 backwards compatibility + asymmetric v4\n");
    const int64_t D = strata::core::kCompiledGeometry.n_embd;
    const int64_t N = strata::core::kCompiledGeometry.n_ff;
    // Choose a down-projection quant whose block size divides compiled n_ff:
    // Q4-Lite has n_ff=512 (IQ2_XS, bs=256); Flash-Next has n_ff=640 (IQ4_NL, bs=32).
    const int down_t = (N % 256 == 0) ? 17 : 20;
    const std::string dt_s = std::to_string(down_t);
    const size_t g_iq1s = sq::row_bytes(19, D);
    const size_t u_iq2xs = sq::row_bytes(17, D);
    const size_t d_row = sq::row_bytes(down_t, N);
    const uint64_t blob_sym = (uint64_t) (2 * u_iq2xs * N + d_row * D);
    const uint64_t blob_asym = (uint64_t) ((g_iq1s + u_iq2xs) * N + d_row * D);

    // 2a. Legacy v3 single gu_type
    {
        TempDir d;
        const uint64_t total = 2 * 2 * blob_sym;
        std::string txt = "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] "
                          "(n_expert 2, total " + std::to_string(total) + ")\n"
                          "0 17 " + dt_s + " 0 " + std::to_string(blob_sym) + " 100 200 300\n"
                          "1 17 " + dt_s + " " + std::to_string(2 * blob_sym) + " " + std::to_string(blob_sym) + " 400 500 600\n";
        write_text(d.path / "native_experts.txt", txt);
        std::string err;
        const bool ok = scpu::expert_layout_load(d.path.string(), 2, 2, err);
        const auto& L = scpu::expert_layout();
        check(ok && L.native && L.version == 3 && !scpu::expert_layout_has_asym() &&
              !scpu::expert_layer_is_asym(0) && !scpu::expert_layer_is_asym(1) &&
              scpu::native_up_type(L.fmt[0]) == 17,
              "legacy v3 single gu_type loads without asymmetric flag" + (ok ? "" : ": " + err));
    }

    // 2b. Legacy v4 single gu_type + shard column
    {
        TempDir d;
        const uint64_t total = 2 * 2 * blob_sym;
        std::string txt = "# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard | gate,up,down] "
                          "(n_expert 2, total " + std::to_string(total) + ")\n"
                          "0 17 " + dt_s + " 0 " + std::to_string(blob_sym) + " 100 200 300\n"
                          "1 17 " + dt_s + " " + std::to_string(2 * blob_sym) + " " + std::to_string(blob_sym) + " 400 500 600 ,,s2.gguf\n";
        write_text(d.path / "native_experts.txt", txt);
        std::string err;
        const bool ok = scpu::expert_layout_load(d.path.string(), 2, 2, err);
        check(ok && !scpu::expert_layout_has_asym() && scpu::expert_layout().version == 4,
              "legacy v4 single gu_type loads with has_asym=false" + (ok ? "" : ": " + err));
    }

    // 2c. Mixed symmetric + asymmetric v4 (`19,17` on layer 0, `17` on layer 1) + synthetic GGUF load_experts_gguf
    {
        TempDir d;
        const fs::path gguf_path = d.path / "model.gguf";
        std::vector<MiniTensor> ts = {
            {"blk.0.ffn_gate_exps.weight", {(uint64_t) D, (uint64_t) N, 2}, 19, 11},
            {"blk.0.ffn_up_exps.weight",   {(uint64_t) D, (uint64_t) N, 2}, 17, 22},
            {"blk.0.ffn_down_exps.weight", {(uint64_t) N, (uint64_t) D, 2}, (uint32_t) down_t, 33},
            {"blk.1.ffn_gate_exps.weight", {(uint64_t) D, (uint64_t) N, 2}, 17, 44},
            {"blk.1.ffn_up_exps.weight",   {(uint64_t) D, (uint64_t) N, 2}, 17, 55},
            {"blk.1.ffn_down_exps.weight", {(uint64_t) N, (uint64_t) D, 2}, (uint32_t) down_t, 66},
        };
        const MiniWritten w = write_mini_gguf(gguf_path, {}, ts);
        const uint64_t total = 2 * blob_asym + 2 * blob_sym;
        std::string txt = "# strata native experts v4: layer gate_type[,up_type] d_type offset blob_bytes gate_off up_off down_off [shard | gate,up,down] "
                          "(n_expert 2, total " + std::to_string(total) + ")\n"
                          "0 19,17 " + dt_s + " 0 " + std::to_string(blob_asym) + " " +
                          std::to_string(w.data_start + w.offsets[0]) + " " +
                          std::to_string(w.data_start + w.offsets[1]) + " " +
                          std::to_string(w.data_start + w.offsets[2]) + "\n"
                          "1 17 " + dt_s + " " + std::to_string(2 * blob_asym) + " " + std::to_string(blob_sym) + " " +
                          std::to_string(w.data_start + w.offsets[3]) + " " +
                          std::to_string(w.data_start + w.offsets[4]) + " " +
                          std::to_string(w.data_start + w.offsets[5]) + "\n";
        write_text(d.path / "native_experts.txt", txt);
        std::string err;
        const bool ok = scpu::expert_layout_load(d.path.string(), 2, 2, err);
        const auto& L = scpu::expert_layout();
        check(ok && scpu::expert_layout_has_asym() &&
              scpu::expert_layer_is_asym(0) && !scpu::expert_layer_is_asym(1) &&
              L.fmt.size() == 2 &&
              L.fmt[0].gu_type == 19 && scpu::native_up_type(L.fmt[0]) == 17 &&
              L.fmt[0].up_off == g_iq1s * N &&
              L.fmt[0].down_off == (g_iq1s + u_iq2xs) * N &&
              L.fmt[0].bytes == blob_asym &&
              L.fmt[1].gu_type == 17 && scpu::native_up_type(L.fmt[1]) == 17,
              "mixed v4 (19,17 on L0 + 17 on L1): layout offsets and sidecar exact" + (ok ? "" : ": " + err));

        if (ok) {
            // Verify check_experts_gguf + load_experts_gguf copy every byte accurately!
            std::string cerr;
            const bool chk_ok = strata::core::check_experts_gguf(gguf_path.string(), L, cerr);
            check(chk_ok, "check_experts_gguf accepts asym layer 0 + sym layer 1" + (chk_ok ? "" : ": " + cerr));

            std::vector<uint8_t> arena((size_t) L.total, 0);
            const strata::core::LoadStats ls = strata::core::load_experts_gguf(gguf_path.string(), arena.data(), L, 2);
            check(ls.ok, "load_experts_gguf populates asymmetric arena" + (ls.ok ? "" : ": " + ls.error));

            // Compare expert 1 of layer 0 byte-for-byte with source GGUF bytes
            bool bytes_match = ls.ok;
            if (ls.ok) {
                const uint8_t* dst_e1 = arena.data() + L.layer_offset(0) + (size_t) L.blob_bytes(0);
                const size_t g_sz = g_iq1s * N;
                const size_t u_sz = u_iq2xs * N;
                const size_t d_sz = d_row * D;
                for (size_t i = 0; i < g_sz && bytes_match; ++i)
                    if (dst_e1[i] != (uint8_t) ((11u * 131u + (g_sz + i) * 7u) & 0xffu)) bytes_match = false;
                for (size_t i = 0; i < u_sz && bytes_match; ++i)
                    if (dst_e1[g_sz + i] != (uint8_t) ((22u * 131u + (u_sz + i) * 7u) & 0xffu)) bytes_match = false;
                for (size_t i = 0; i < d_sz && bytes_match; ++i)
                    if (dst_e1[g_sz + u_sz + i] != (uint8_t) ((33u * 131u + (d_sz + i) * 7u) & 0xffu)) bytes_match = false;
            }
            check(bytes_match, "load_experts_gguf: layer 0 expert 1 [gate|up|down] bytes exact");
        }
    }

    // 2d. Malformed gu_type tokens refused
    for (const char* bad : {"19,", ",17", "19,17,17", "19,xx"}) {
        TempDir d;
        std::string txt = "# strata native experts v4: (n_expert 1, total " + std::to_string(blob_asym) + ")\n"
                          "0 " + std::string(bad) + " " + dt_s + " 0 " + std::to_string(blob_asym) + " 100 200 300\n";
        write_text(d.path / "native_experts.txt", txt);
        std::string err;
        const bool ok = scpu::expert_layout_load(d.path.string(), 1, 1, err);
        check(!ok, std::string("malformed gu_type token '") + bad + "' refused");
    }
}

// ---------------------------------------------------------------------------
// 3. parse_dflash2_gguf on synthetic arch=dflash GGUF + error rejection
// ---------------------------------------------------------------------------
std::vector<MiniKv> valid_dflash_kvs(bool causal = true, bool include_taps = true, const std::string& arch = "dflash",
                                     uint32_t block_count = 2) {
    std::vector<MiniKv> kvs;
    auto add_str = [&](const char* k, const std::string& v) { MiniKv x; x.key = k; x.type = 8; x.s = v; kvs.push_back(x); };
    auto add_u32 = [&](const char* k, uint32_t v) { MiniKv x; x.key = k; x.type = 4; x.u = v; kvs.push_back(x); };
    auto add_f32 = [&](const char* k, float v) { MiniKv x; x.key = k; x.type = 6; x.f = v; kvs.push_back(x); };
    auto add_bool = [&](const char* k, bool v) { MiniKv x; x.key = k; x.type = 7; x.b = v; kvs.push_back(x); };
    auto add_arr = [&](const char* k, std::vector<uint32_t> v, uint32_t elem = 4) {
        MiniKv x; x.key = k; x.type = 9; x.arr_elem = elem; x.arr = std::move(v); kvs.push_back(x);
    };
    add_str("general.architecture", arch);
    add_u32("dflash.block_count", block_count);
    add_u32("dflash.embedding_length", 512);
    add_u32("dflash.feed_forward_length", 512);
    add_u32("dflash.attention.head_count", 4);
    add_u32("dflash.attention.head_count_kv", 1);
    add_u32("dflash.attention.key_length", 128);
    add_u32("dflash.attention.value_length", 128);
    add_u32("dflash.rope.dimension_count", 128);
    add_u32("dflash.attention.sliding_window", 2048);
    add_u32("dflash.conv_group_size", 16);
    add_u32("dflash.conv_kernel_size", 2);
    add_u32("dflash.block_size", 8);
    add_u32("dflash.selector_rank", 256);
    add_u32("dflash.selector_top_k", 16);
    add_f32("dflash.logit_scale", 1.0f);
    add_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    add_f32("dflash.rope.freq_base", 10000000.0f);
    add_bool("dflash.attention.causal", causal);
    if (include_taps) add_arr("dflash.target_layers", {20, 24, 28, 32, 36}, 5);
    if (block_count > 0) add_arr("dflash.attention.sliding_window_pattern", std::vector<uint32_t>(block_count, 1u), 7);
    add_u32("tokenizer.ggml.mask_token_id", 100);
    return kvs;
}

std::vector<MiniTensor> valid_dflash_tensors(uint32_t weight_type, uint32_t sel_type,
                                             const std::string& drop_name = "",
                                             uint64_t bad_fc_in = 0,
                                             int block_count = 2) {
    constexpr uint64_t D = 512, H = 4, G = 1, K = 128, FF = 512, V = 256, R = 256, n_taps = 5;
    constexpr uint64_t conv_stride = 4 * (D / 16);
    std::vector<MiniTensor> ts;
    auto push = [&](const std::string& name, std::vector<uint64_t> sh, uint32_t ty, uint8_t s) {
        if (name == drop_name) return;
        ts.push_back({name, std::move(sh), ty, s});
    };
    push("fc.weight", {bad_fc_in ? bad_fc_in : D * n_taps, D}, weight_type, 1);
    push("enc.output_norm.weight", {D}, 0, 2);
    push("output_norm.weight", {D}, 0, 3);
    push("selector_hidden.weight", {D, R}, weight_type, 4);
    push("selector_predecessor.weight", {R, V}, sel_type, 5);
    push("selector_successor.weight", {R, V}, sel_type, 6);
    for (int l = 0; l < block_count; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        push(p + "attn_conv_proj.weight", {D, conv_stride}, weight_type, (uint8_t) (10 + l));
        push(p + "attn_conv_base", {D, 2, 2}, 0, (uint8_t) (14 + l));
        push(p + "ffn_conv_proj.weight", {D, conv_stride}, weight_type, (uint8_t) (18 + l));
        push(p + "ffn_conv_base", {D, 2, 2}, 0, (uint8_t) (22 + l));
        push(p + "attn_norm.weight", {D}, 0, (uint8_t) (26 + l));
        push(p + "ffn_norm.weight", {D}, 0, (uint8_t) (30 + l));
        push(p + "attn_q_norm.weight", {K}, 0, (uint8_t) (34 + l));
        push(p + "attn_k_norm.weight", {K}, 0, (uint8_t) (38 + l));
        push(p + "attn_q.weight", {D, H * K}, weight_type, (uint8_t) (50 + l));
        push(p + "attn_k.weight", {D, G * K}, weight_type, (uint8_t) (60 + l));
        push(p + "attn_v.weight", {D, G * K}, weight_type, (uint8_t) (70 + l));
        push(p + "attn_output.weight", {H * K, D}, weight_type, (uint8_t) (80 + l));
        push(p + "ffn_gate.weight", {D, FF}, weight_type, (uint8_t) (90 + l));
        push(p + "ffn_up.weight", {D, FF}, weight_type, (uint8_t) (100 + l));
        push(p + "ffn_down.weight", {FF, D}, weight_type, (uint8_t) (110 + l));
    }
    return ts;
}

void test_dflash2_gguf_parser() {
    std::printf("[3] parse_dflash2_gguf (Q4_K_M, Q8_0, and error rejections)\n");
    TempDir d;

    auto find_t = [](const strata::core::Dflash2GgufSpec& sp, const std::string& name) -> const strata::core::Dflash2GgufTensor* {
        for (const auto& t : sp.tensors) if (t.df2_name == name) return &t;
        return nullptr;
    };

    auto open_and_parse = [](const fs::path& p, strata::core::Dflash2GgufSpec& spec, std::string& err) -> bool {
        try {
            strata::GgufFile gf(p.string());
            return strata::core::parse_dflash2_gguf(gf, spec, err);
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    };

    // 3a. Valid Q4_K (Unsloth Q4_K_M layout)
    {
        const fs::path p = d.path / "dflash-q4_k_m.gguf";
        write_mini_gguf(p, valid_dflash_kvs(), valid_dflash_tensors(12, 12));
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        const bool ok = open_and_parse(p, spec, err);
        const std::vector<int> want_taps = {19, 23, 27, 31, 35};
        const auto* pred = find_t(spec, "candidate_selector.predecessor_codebook");
        const auto* succ = find_t(spec, "candidate_selector.successor_codebook");
        check(ok && spec.layers == 2 && spec.hidden == 512 && spec.heads == 4 && spec.kv_heads == 1 &&
              spec.head_dim == 128 && spec.inter == 512 && spec.vocab == 256 &&
              spec.taps == want_taps && spec.pack_tap == "block-input" && spec.mask_token == 100 &&
              pred != nullptr && pred->gguf_type == 12 && succ != nullptr && succ->gguf_type == 12,
              "Q4_K_M dflash GGUF parses cleanly (1-based->0-based taps, block-input, mask_token)" + (ok ? "" : ": " + err));
    }

    // 3b. Valid Q8_0 (Unsloth Q8_0 layout)
    {
        const fs::path p = d.path / "dflash-q8_0.gguf";
        write_mini_gguf(p, valid_dflash_kvs(), valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        const bool ok = open_and_parse(p, spec, err);
        const auto* pred = find_t(spec, "candidate_selector.predecessor_codebook");
        const auto* fc = find_t(spec, "fc.weight");
        check(ok && pred != nullptr && pred->gguf_type == 8 && fc != nullptr && fc->gguf_type == 8,
              "Q8_0 dflash GGUF parses cleanly" + (ok ? "" : ": " + err));
    }

    // 3c. Non-dflash architecture rejected
    {
        const fs::path p = d.path / "not-dflash.gguf";
        write_mini_gguf(p, valid_dflash_kvs(true, true, "qwen3moe"), valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        const bool ok = open_and_parse(p, spec, err);
        check(!ok && err.find("dflash") != std::string::npos, "non-dflash GGUF rejected cleanly: " + err);
    }

    // 3d. Non-causal rejected
    {
        const fs::path p = d.path / "noncausal.gguf";
        write_mini_gguf(p, valid_dflash_kvs(false, true), valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        const bool ok = open_and_parse(p, spec, err);
        check(!ok && err.find("causal") != std::string::npos, "dflash.attention.causal=false rejected cleanly");
    }

    // 3e. Missing target_layers rejected
    {
        const fs::path p = d.path / "notaps.gguf";
        write_mini_gguf(p, valid_dflash_kvs(true, false), valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        check(!open_and_parse(p, spec, err), "missing dflash.target_layers rejected cleanly");
    }

    // 3f. Missing required tensor rejected
    {
        const fs::path p = d.path / "missing-tensor.gguf";
        write_mini_gguf(p, valid_dflash_kvs(), valid_dflash_tensors(8, 8, "blk.1.ffn_down.weight"));
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        const bool ok = open_and_parse(p, spec, err);
        check(!ok && err.find("blk.1.ffn_down.weight") != std::string::npos, "missing tensor rejected cleanly");
    }

    // 3g. Wrong fc.weight shape rejected
    {
        const fs::path p = d.path / "bad-shape.gguf";
        write_mini_gguf(p, valid_dflash_kvs(), valid_dflash_tensors(8, 8, "", 512));
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        check(!open_and_parse(p, spec, err), "wrong fc.weight shape rejected cleanly");
    }

    // 3h. Unsupported selector codebook type rejected (type=99 unknown to dequant_row)
    {
        const fs::path p = d.path / "bad-sel-type.gguf";
        write_mini_gguf(p, valid_dflash_kvs(), valid_dflash_tensors(8, 99));
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        check(!open_and_parse(p, spec, err), "unsupported selector codebook type (99) rejected cleanly");
    }

    // 3i. Truncated GGUF rejected (payload past EOF)
    {
        const fs::path p = d.path / "truncated.gguf";
        write_mini_gguf(p, valid_dflash_kvs(), valid_dflash_tensors(8, 8), /*truncate_tail=*/512);
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        check(!open_and_parse(p, spec, err), "truncated dflash GGUF rejected cleanly");
    }

    // 3j. Corrupt magic rejected
    {
        const fs::path p = d.path / "bad-magic.gguf";
        write_mini_gguf(p, valid_dflash_kvs(), valid_dflash_tensors(8, 8), 0, 0xDEADBEEFu);
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        check(!open_and_parse(p, spec, err), "corrupt GGUF magic rejected cleanly");
    }

    // 3k. P0 boundary: layers == kDflash2MaxLayers (8) accepted; layers == 9, 16, 0 rejected
    {
        const fs::path p8 = d.path / "layers-8.gguf";
        write_mini_gguf(p8, valid_dflash_kvs(true, true, "dflash", 8), valid_dflash_tensors(8, 8, "", 0, 8));
        strata::core::Dflash2GgufSpec spec;
        std::string err;
        const bool ok8 = open_and_parse(p8, spec, err);
        check(ok8 && spec.layers == 8 && strata::core::kDflash2MaxLayers == 8,
              "boundary block_count=8 (== kDflash2MaxLayers) accepted" + (ok8 ? "" : ": " + err));

        for (uint32_t bad_l : {0u, 9u, 16u}) {
            const fs::path pb = d.path / ("layers-" + std::to_string(bad_l) + ".gguf");
            write_mini_gguf(pb, valid_dflash_kvs(true, true, "dflash", bad_l),
                            valid_dflash_tensors(8, 8, "", 0, (int) bad_l));
            spec = {};
            err.clear();
            check(!open_and_parse(pb, spec, err),
                  "block_count=" + std::to_string(bad_l) + " (> 8 or 0) rejected cleanly");
        }
    }

    // 3l. P1-1 strict metadata type/range validation (explicit invalid optional fields must NOT fall back to defaults)
    auto replace_kv = [](std::vector<MiniKv>& kvs, const std::string& key, const MiniKv& nv) {
        for (auto& kv : kvs) {
            if (kv.key == key) { kv = nv; return; }
        }
        kvs.push_back(nv);
    };
    {
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "dflash.attention.sliding_window"; bad.type = 8; bad.s = "2048";
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-window-type.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "explicit string sliding_window rejected (no silent default)");
    }
    {
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "dflash.rope.freq_base"; bad.type = 6; bad.f = std::numeric_limits<float>::quiet_NaN();
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-theta-nan.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "NaN rope.freq_base rejected");
    }
    {
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "dflash.rope.freq_base"; bad.type = 6; bad.f = -1000.0f;
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-theta-neg.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "negative rope.freq_base rejected");
    }
    {
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "dflash.attention.layer_norm_rms_epsilon"; bad.type = 6; bad.f = 0.0f;
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-eps-zero.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "zero rms_epsilon rejected");
    }
    {
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "dflash.block_count"; bad.type = 6; bad.f = 2.0f;
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-layers-float.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "float block_count rejected");
    }
    {
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "tokenizer.ggml.mask_token_id"; bad.type = 5; bad.u = (uint32_t) (-1);
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-mask-neg.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "negative I32 mask_token_id rejected");
    }
    {
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "dflash.attention.value_length"; bad.type = 4; bad.u = 64;
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-vlen.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "mismatched attention.value_length=64 rejected");
    }
    {
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "dflash.logit_scale"; bad.type = 6; bad.f = 2.0f;
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-lscale.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "unsupported logit_scale=2.0 rejected");
    }
    {
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "dflash.attention.sliding_window_pattern"; bad.type = 9; bad.arr_elem = 7; bad.arr = {1, 0};
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-swp.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "sliding_window_pattern with false entry rejected");
    }
    {
        // Oversized sampled array: GgufFile samples arrays with count > 1024 to 64 items.
        auto kvs = valid_dflash_kvs();
        MiniKv bad; bad.key = "dflash.target_layers"; bad.type = 9; bad.arr_elem = 4;
        bad.arr.resize(1025);
        for (uint32_t i = 0; i < 1025; ++i) bad.arr[i] = i + 1;
        replace_kv(kvs, bad.key, bad);
        const fs::path p = d.path / "bad-sampled-taps.gguf";
        write_mini_gguf(p, kvs, valid_dflash_tensors(8, 8));
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "sampled oversized target_layers (count=1025 != items.size) rejected");
    }
    {
        // Misaligned tensor offset (not a multiple of 32)
        auto ts = valid_dflash_tensors(8, 8);
        ts[0].custom_offset = true;
        ts[0].offset_override = 7;
        const fs::path p = d.path / "bad-align.gguf";
        write_mini_gguf(p, valid_dflash_kvs(), ts);
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "misaligned tensor offset rejected");
    }
    {
        // Wrapping uint64 offset (data_start + offset would wrap below file_size without avail subtraction)
        auto ts = valid_dflash_tensors(8, 8);
        ts[0].custom_offset = true;
        ts[0].offset_override = UINT64_MAX - 31u;
        const fs::path p = d.path / "bad-wrap-off.gguf";
        write_mini_gguf(p, valid_dflash_kvs(), ts);
        strata::core::Dflash2GgufSpec spec; std::string err;
        check(!open_and_parse(p, spec, err), "uint64-wrapping tensor offset rejected without overflow");
    }
}

// ---------------------------------------------------------------------------
// 4. Prefill::effective_lm_margin_bytes contract
// ---------------------------------------------------------------------------
void test_vram_reserve_margin() {
    std::printf("[4] Prefill::effective_lm_margin_bytes contract\n");
    constexpr int64_t k96 = 96LL << 20;
    constexpr int64_t k192 = 192LL << 20;
    constexpr int64_t k12g = 12288LL << 20;

    strata::prefill::Prefill::set_vram_reserve_mib(700, false);
    check(strata::prefill::Prefill::effective_lm_margin_bytes(k96) == k96 &&
          strata::prefill::Prefill::effective_lm_margin_bytes(k192) == k192,
          "default reserve (given=false): 24 GB margin 100% unchanged");

    strata::prefill::Prefill::set_vram_reserve_mib(0, true);
    check(strata::prefill::Prefill::effective_lm_margin_bytes(k96) == k96,
          "explicit --vram-reserve-mib 0: base margin preserved");

    strata::prefill::Prefill::set_vram_reserve_mib(64, true);
    check(strata::prefill::Prefill::effective_lm_margin_bytes(k96) == k96,
          "explicit --vram-reserve-mib 64 (< 96): base margin wins");

    strata::prefill::Prefill::set_vram_reserve_mib(12288, true);
    check(strata::prefill::Prefill::effective_lm_margin_bytes(k96) == k12g &&
          strata::prefill::Prefill::effective_lm_margin_bytes(k192) == k12g,
          "explicit --vram-reserve-mib 12288: enforces 12288 MiB margin");

    // Reset clean state
    strata::prefill::Prefill::set_vram_reserve_mib(0, false);
}

}  // namespace

int main() {
    test_asym_cpu_experts();
    test_native_experts_layout();
    test_dflash2_gguf_parser();
    test_vram_reserve_margin();
    std::printf("\nunsloth_ud35_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
