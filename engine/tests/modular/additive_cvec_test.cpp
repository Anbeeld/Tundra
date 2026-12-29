// Host unit tests for tundra.controlvector.add parser, strict validation,
// all four reasoning gate dialects, speculative verify scaling, hardened
// deadline exit, prefix-cache key isolation, and modular CLI flags.

#include <tundra/core/additive_cvec.hpp>
#include <tundra/core/cli_parser.hpp>
#include <tundra/core/execution_config.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

struct GgufKvSpec {
    std::string key;
    uint32_t type = 8; // 8=STRING, 5=INT32, 6=FLOAT32
    std::string s_val;
    int32_t i_val = 0;
    float f_val = 0.0f;
};

struct GgufTensorSpec {
    std::string name;
    uint32_t type = 0; // 0=F32, 30=BF16
    std::vector<float> f32_values;
    std::vector<uint16_t> bf16_values;
    bool override_dim = false;
    uint64_t forced_dim0 = 0;
};

uint16_t f32_to_bf16_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

void write_pod_bytes(std::vector<uint8_t>& buf, const void* p, std::size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
}

template <typename T>
void write_pod(std::vector<uint8_t>& buf, T v) {
    write_pod_bytes(buf, &v, sizeof(v));
}

void write_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_pod<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    write_pod_bytes(buf, s.data(), s.size());
}

void align_buf(std::vector<uint8_t>& buf, std::size_t align) {
    while ((buf.size() % align) != 0) buf.push_back(0);
}

bool write_synthetic_gguf(const std::filesystem::path& path,
                          const std::vector<GgufKvSpec>& kvs,
                          const std::vector<GgufTensorSpec>& tensors,
                          std::size_t truncate_tail_bytes = 0) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    write_pod<uint32_t>(out, 3u);
    write_pod<uint64_t>(out, static_cast<uint64_t>(tensors.size()));
    write_pod<uint64_t>(out, static_cast<uint64_t>(kvs.size()));

    for (const auto& kv : kvs) {
        write_gguf_str(out, kv.key);
        write_pod<uint32_t>(out, kv.type);
        if (kv.type == 8u) {
            write_gguf_str(out, kv.s_val);
        } else if (kv.type == 5u) {
            write_pod<int32_t>(out, kv.i_val);
        } else if (kv.type == 6u) {
            write_pod<float>(out, kv.f_val);
        }
    }

    std::vector<uint8_t> payload;
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto& t : tensors) {
        align_buf(payload, 32u);
        offsets.push_back(static_cast<uint64_t>(payload.size()));
        if (t.type == 30u) {
            write_pod_bytes(payload, t.bf16_values.data(), t.bf16_values.size() * sizeof(uint16_t));
        } else {
            write_pod_bytes(payload, t.f32_values.data(), t.f32_values.size() * sizeof(float));
        }
    }

    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        write_gguf_str(out, t.name);
        write_pod<uint32_t>(out, 1u);
        const uint64_t dim0 = t.override_dim
            ? t.forced_dim0
            : static_cast<uint64_t>(t.type == 30u ? t.bf16_values.size() : t.f32_values.size());
        write_pod<uint64_t>(out, dim0);
        write_pod<uint32_t>(out, t.type);
        write_pod<uint64_t>(out, offsets[i]);
    }
    align_buf(out, 32u);
    out.insert(out.end(), payload.begin(), payload.end());
    if (truncate_tail_bytes > 0 && truncate_tail_bytes < out.size()) {
        out.resize(out.size() - truncate_tail_bytes);
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(f);
}

void test_parser_and_validation(const std::filesystem::path& tmp_dir) {
    using namespace tundra::core;

    // 1. Valid F32 + BF16 companion artifact matching tundra_muse_additive_cvec.gguf structure.
    const auto valid_path = tmp_dir / "valid_add.gguf";
    constexpr int32_t kDim = 16;
    constexpr int32_t kLayers = 6;
    std::vector<GgufKvSpec> kvs = {
        {"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
        {"controlvector.layer_count", 5u, "", 4, 0.0f},
        {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
        {"tundra.cvec.scale", 8u, "2.500000", 0, 0.0f},
        {"tundra.cvec.gate", 8u, "to=self", 0, 0.0f},
        {"tundra.cvec.t_start", 5u, "", 1024, 0.0f},
        {"tundra.cvec.deadline", 5u, "", 12, 0.0f},
    };
    std::vector<GgufTensorSpec> tensors;
    for (int l = 1; l <= 4; ++l) {
        GgufTensorSpec tf;
        tf.name = "direction." + std::to_string(l);
        tf.type = 0u;
        tf.f32_values.assign(kDim, 0.0f);
        tf.f32_values[0] = 2.5f; // pre-scaled by 2.5
        tensors.push_back(tf);

        GgufTensorSpec tb;
        tb.name = "direction_bf16." + std::to_string(l);
        tb.type = 30u;
        tb.bf16_values.assign(kDim, 0u);
        tb.bf16_values[0] = f32_to_bf16_bits(2.5f);
        tensors.push_back(tb);
    }
    CHECK(write_synthetic_gguf(valid_path, kvs, tensors));

    std::string arch, err;
    CHECK(peek_cvec_gguf_kind(valid_path.string(), arch, err) == CvecGgufKind::Additive);
    CHECK(arch == "tundra.controlvector.add");

    AdditiveCvecData data;
    CHECK(load_additive_cvec_gguf(valid_path.string(), kDim, kLayers, 0, -1, data, err));
    CHECK(data.loaded());
    CHECK(data.n_embd == kDim);
    CHECK(data.model_layers == kLayers);
    CHECK(data.active_layers == 4);
    CHECK(data.min_layer == 1);
    CHECK(data.max_layer == 4);
    CHECK(!data.layer_active(0));
    CHECK(data.layer_active(1));
    CHECK(data.layer_active(4));
    CHECK(!data.layer_active(5));
    CHECK(std::fabs(data.resolved_default_scale() - 2.5f) < 1e-5f);
    CHECK(data.resolved_default_start() == 1024);
    CHECK(data.resolved_default_gate() == CvecGateMode::Think);
    CHECK(data.resolved_default_deadline() == 12);
    // Pre-scaled by 2.5 -> baked_scale == 2.5 -> effective_alpha(2.5) == 1.0, effective_alpha(5.0) == 2.0, effective_alpha(0.0) == 0.0.
    CHECK(std::fabs(data.baked_scale - 2.5f) < 1e-3f);
    CHECK(std::fabs(data.effective_alpha(2.5f) - 1.0f) < 1e-4f);
    CHECK(std::fabs(data.effective_alpha(5.0f) - 2.0f) < 1e-4f);
    CHECK(data.effective_alpha(0.0f) == 0.0f);
    CHECK(data.digest != 0ULL);

    // Layer range filtering: only layers 2..3.
    AdditiveCvecData sub;
    CHECK(load_additive_cvec_gguf(valid_path.string(), kDim, kLayers, 2, 3, sub, err));
    CHECK(sub.active_layers == 2);
    CHECK(!sub.layer_active(1));
    CHECK(sub.layer_active(2));
    CHECK(sub.layer_active(3));
    CHECK(!sub.layer_active(4));

    // 2. Valid BF16-only & all-zero vector (for bit-exact scale=0/zero-vector smoke).
    const auto bf16_path = tmp_dir / "valid_bf16_zero.gguf";
    std::vector<GgufKvSpec> bf16_kvs = {
        {"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
        {"controlvector.layer_count", 5u, "", 2, 0.0f},
        {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
        {"tundra.cvec.scale", 6u, "", 0, 1.0f},
    };
    std::vector<GgufTensorSpec> bf16_tensors;
    for (int l = 1; l <= 2; ++l) {
        GgufTensorSpec tb;
        tb.name = "direction." + std::to_string(l);
        tb.type = 30u;
        tb.bf16_values.assign(kDim, 0u);
        bf16_tensors.push_back(tb);
    }
    CHECK(write_synthetic_gguf(bf16_path, bf16_kvs, bf16_tensors));
    AdditiveCvecData zero_data;
    CHECK(load_additive_cvec_gguf(bf16_path.string(), kDim, kLayers, 0, -1, zero_data, err));
    CHECK(zero_data.active_layers == 2);
    CHECK(std::fabs(zero_data.baked_scale - 1.0f) < 1e-5f);
    CHECK(std::fabs(zero_data.resolved_default_scale() - 1.0f) < 1e-5f);
    CHECK(zero_data.resolved_default_start() == kDefaultCvecStart);

    // 3. Legacy projection GGUF peek classification (backwards compatibility).
    const auto legacy_path = tmp_dir / "legacy_proj.gguf";
    std::vector<GgufKvSpec> legacy_kvs = {
        {"general.architecture", 8u, "controlvector", 0, 0.0f},
    };
    GgufTensorSpec lt;
    lt.name = "direction.1";
    lt.type = 0u;
    lt.f32_values.assign(kDim, 0.1f);
    CHECK(write_synthetic_gguf(legacy_path, legacy_kvs, {lt}));
    CHECK(peek_cvec_gguf_kind(legacy_path.string(), arch, err) == CvecGgufKind::LegacyProjection);
    CHECK(arch == "controlvector");

    // 4. Strict validation rejections: wrong n_embd.
    AdditiveCvecData bad;
    CHECK(!load_additive_cvec_gguf(valid_path.string(), kDim + 4, kLayers, 0, -1, bad, err));
    CHECK(!err.empty());

    // 5. Strict validation rejection: layer index out of range (>= model_layers).
    CHECK(!load_additive_cvec_gguf(valid_path.string(), kDim, 4, 0, -1, bad, err));

    // 6. Strict validation rejection: NaN in F32 tensor.
    const auto nan_path = tmp_dir / "bad_nan.gguf";
    GgufTensorSpec nan_t;
    nan_t.name = "direction.1";
    nan_t.type = 0u;
    nan_t.f32_values.assign(kDim, 0.0f);
    nan_t.f32_values[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(write_synthetic_gguf(nan_path, bf16_kvs, {nan_t}));
    CHECK(!load_additive_cvec_gguf(nan_path.string(), kDim, kLayers, 0, -1, bad, err));

    // 7. Strict validation rejection: +Inf in F32 tensor.
    const auto inf_path = tmp_dir / "bad_inf.gguf";
    GgufTensorSpec inf_t = nan_t;
    inf_t.f32_values[3] = std::numeric_limits<float>::infinity();
    CHECK(write_synthetic_gguf(inf_path, bf16_kvs, {inf_t}));
    CHECK(!load_additive_cvec_gguf(inf_path.string(), kDim, kLayers, 0, -1, bad, err));

    // 8. Strict validation rejection: NaN in BF16 tensor.
    const auto bf16_nan_path = tmp_dir / "bad_bf16_nan.gguf";
    GgufTensorSpec bf16_nan;
    bf16_nan.name = "direction.1";
    bf16_nan.type = 30u;
    bf16_nan.bf16_values.assign(kDim, 0u);
    bf16_nan.bf16_values[2] = 0x7FC0u; // BF16 quiet NaN
    CHECK(write_synthetic_gguf(bf16_nan_path, bf16_kvs, {bf16_nan}));
    CHECK(!load_additive_cvec_gguf(bf16_nan_path.string(), kDim, kLayers, 0, -1, bad, err));

    // 9. Strict validation rejection: truncated tensor data.
    const auto trunc_path = tmp_dir / "bad_trunc.gguf";
    CHECK(write_synthetic_gguf(trunc_path, bf16_kvs, {lt}, 8u));
    CHECK(!load_additive_cvec_gguf(trunc_path.string(), kDim, kLayers, 0, -1, bad, err));

    // 10. Strict validation rejection: bad magic / non-existent file.
    CHECK(peek_cvec_gguf_kind((tmp_dir / "missing.gguf").string(), arch, err) == CvecGgufKind::Invalid);
}

void test_muse_atem_gate_and_deadline() {
    using namespace tundra::core;

    ReasoningGate gate;
    gate.configure(ReasoningDialect::MuseAtem, CvecGateMode::Think, 2.5f, 1.0f, 4, 6, true);
    gate.reset(20);

    // Prompt ends with `<|start|> assistant to=self <|message|>` so generation starts inside reasoning.
    const int32_t prompt[] = {kMuseStartId, kMuseAssistantId, kMuseSpaceToId, kMuseEqSelfId, kMuseMessageId};
    gate.ingest_prompt(prompt, 5);
    CHECK(gate.in_reasoning());
    // Prefill never steers in Think mode.
    CHECK(gate.current_scale(true) == 0.0f);
    // Decode starts with t_think=0 < t_start=4 -> OFF.
    CHECK(gate.current_scale(false) == 0.0f);

    // Emit 3 reasoning tokens: t_think = 1, 2, 3 -> still OFF.
    for (int i = 0; i < 3; ++i) {
        CHECK(gate.on_generated_token(100 + i) == GateTransition::None);
        CHECK(gate.current_scale(false) == 0.0f);
    }
    // 4th reasoning token: t_think == 4 == t_start -> ON!
    CHECK(gate.on_generated_token(104) == GateTransition::Activated);
    CHECK(std::fabs(gate.current_scale(false) - 1.0f) < 1e-6f);
    gate.note_decode_step(false);
    CHECK(gate.telemetry().first_active_t_think == 4);
    CHECK(gate.telemetry().steer_steps == 1);

    // Speculative verify batch crossing `<|eom|>` (kMuseEomId) must turn OFF right at row 2!
    const int32_t verify_toks[4] = {104, 105, kMuseEomId, 200};
    float vscales[4] = {-1.f, -1.f, -1.f, -1.f};
    gate.fill_verify_scales(verify_toks, 4, vscales, false);
    CHECK(std::fabs(vscales[0] - 1.0f) < 1e-6f);
    CHECK(std::fabs(vscales[1] - 1.0f) < 1e-6f);
    CHECK(vscales[2] == 0.0f);
    CHECK(vscales[3] == 0.0f);
    // Caller state unchanged by fill_verify_scales.
    CHECK(gate.in_reasoning());
    CHECK(std::fabs(gate.current_scale(false) - 1.0f) < 1e-6f);

    // Clean close via `<|eom|>` -> immediate OFF, zero interference on user answer!
    CHECK(gate.on_generated_token(kMuseEomId) == GateTransition::Deactivated);
    CHECK(!gate.in_reasoning());
    CHECK(gate.current_scale(false) == 0.0f);
    CHECK(gate.telemetry().closed_cleanly == 1);
    for (int i = 0; i < 5; ++i) {
        CHECK(gate.on_generated_token(500 + i) == GateTransition::None);
        CHECK(gate.current_scale(false) == 0.0f);
    }

    // Now test 6-token hardened deadline exit when reasoning stays open until remaining <= 6.
    gate.reset(12);
    gate.ingest_prompt(prompt, 5);
    for (int i = 0; i < 6; ++i) {
        int32_t forced = -1;
        bool trig = false;
        CHECK(!gate.poll_deadline_token(forced, trig));
        gate.on_generated_token(300 + i);
    }
    // t_total == 6, remaining == 6 <= deadline(6) -> emits exact 6-token Muse exit sequence!
    const int32_t expected_exit[6] = {
        kMuseEomId, kMuseStartId, kMuseAssistantId, kMuseSpaceToId, kMuseEqUserId, kMuseMessageId
    };
    for (int k = 0; k < 6; ++k) {
        int32_t forced = -1;
        bool trig = false;
        CHECK(gate.poll_deadline_token(forced, trig));
        CHECK(trig == (k == 0));
        CHECK(forced == expected_exit[k]);
        gate.on_generated_token(forced);
    }
    CHECK(!gate.in_reasoning());
    CHECK(gate.current_scale(false) == 0.0f);
    CHECK(gate.telemetry().deadline_forced == 1);
}

void test_other_three_dialects_and_cache_keys() {
    using namespace tundra::core;

    struct DialectCase {
        ReasoningDialect dialect;
        int32_t open_tok;
        int32_t close_tok;
        int32_t expected_exit_len;
    };
    const DialectCase cases[3] = {
        {ReasoningDialect::QwenThink,      kQwenThinkOpenId,       kQwenThinkCloseId,      1},
        {ReasoningDialect::InklingChannel, kInkContentThinkId,     kInkEndMessageId,       3},
        {ReasoningDialect::MistralThink,   kMistralThinkOpenId,    kMistralThinkCloseId,   1},
    };

    uint64_t seen_keys[3] = {};
    for (int ci = 0; ci < 3; ++ci) {
        const auto& c = cases[ci];
        ReasoningGate g;
        g.configure(c.dialect, CvecGateMode::Think, 2.5f, 2.5f, 8, 4, true);
        g.reset(24);
        const int32_t p[2] = {10, c.open_tok};
        g.ingest_prompt(p, 2);
        CHECK(g.in_reasoning());
        CHECK(g.current_scale(true) == 0.0f);
        CHECK(g.current_scale(false) == 0.0f);

        // Verify speculative batch crossing t_start == 8.
        for (int i = 0; i < 6; ++i) {
            CHECK(g.on_generated_token(50 + i) == GateTransition::None);
        }
        // t_think == 6; batch [anchor(55), d1(56 -> t=7), d2(57 -> t=8 ON!), d3(close -> OFF!)]
        const int32_t vtoks[4] = {55, 56, 57, c.close_tok};
        float vs[4] = {};
        g.fill_verify_scales(vtoks, 4, vs, false);
        CHECK(vs[0] == 0.0f);
        CHECK(vs[1] == 0.0f);
        CHECK(std::fabs(vs[2] - 2.5f) < 1e-5f);
        CHECK(vs[3] == 0.0f);

        // Actual transition at 8th token.
        CHECK(g.on_generated_token(56) == GateTransition::None);
        CHECK(g.on_generated_token(57) == GateTransition::Activated);
        CHECK(g.telemetry().t_think == 8);
        CHECK(std::fabs(g.current_scale(false) - 2.5f) < 1e-5f);
        CHECK(g.on_generated_token(c.close_tok) == GateTransition::Deactivated);
        CHECK(!g.in_reasoning());
        CHECK(g.current_scale(false) == 0.0f);
        CHECK(g.exit_sequence_len() == c.expected_exit_len);

        seen_keys[ci] = g.cache_key(0x123456789abcdef0ULL);
        CHECK(seen_keys[ci] != 0ULL);
    }
    CHECK(seen_keys[0] != seen_keys[1]);
    CHECK(seen_keys[1] != seen_keys[2]);
    CHECK(seen_keys[0] != seen_keys[2]);

    // Prefix-cache key isolation: off / scale=0 -> 0; different start/gate/scale/digest -> distinct non-zero keys.
    ReasoningGate g_off, g_zero, g_a, g_b, g_always;
    g_off.configure(ReasoningDialect::QwenThink, CvecGateMode::Think, 2.5f, 2.5f, 8, 0, false);
    g_zero.configure(ReasoningDialect::QwenThink, CvecGateMode::Think, 0.0f, 0.0f, 8, 0, true);
    g_a.configure(ReasoningDialect::QwenThink, CvecGateMode::Think, 2.5f, 2.5f, 8, 0, true);
    g_b.configure(ReasoningDialect::QwenThink, CvecGateMode::Think, 2.5f, 2.5f, 16, 0, true);
    g_always.configure(ReasoningDialect::QwenThink, CvecGateMode::Always, 2.5f, 2.5f, 8, 0, true);
    CHECK(g_off.cache_key(0x55ULL) == 0ULL);
    CHECK(g_zero.cache_key(0x55ULL) == 0ULL);
    CHECK(g_a.cache_key(0x55ULL) != g_b.cache_key(0x55ULL));
    CHECK(g_a.cache_key(0x55ULL) != g_always.cache_key(0x55ULL));
    CHECK(g_a.cache_key(0x55ULL) != g_a.cache_key(0x56ULL));
    CHECK(std::fabs(g_always.current_scale(true) - 2.5f) < 1e-5f);
    CHECK(std::fabs(g_always.current_scale(false) - 2.5f) < 1e-5f);
}

void test_synthetic_all_four_families_post_ffn_math() {
    using namespace tundra::core;

    struct FamilyGeom {
        const char* name;
        int32_t n_embd;
        int32_t n_layers;
        ReasoningDialect dialect;
        int32_t open_tok;
        int32_t close_tok;
    };
    const FamilyGeom families[4] = {
        {"glimmer",   6656, 52, ReasoningDialect::MuseAtem,       kMuseMessageId,       kMuseEomId},
        {"qwen4",     2048, 40, ReasoningDialect::QwenThink,      kQwenThinkOpenId,     kQwenThinkCloseId},
        {"inkling",   2304, 48, ReasoningDialect::InklingChannel, kInkContentThinkId,   kInkEndMessageId},
        {"nemochonk", 3072, 40, ReasoningDialect::MistralThink,   kMistralThinkOpenId,  kMistralThinkCloseId},
    };

    for (const auto& f : families) {
        std::vector<float> x_base(static_cast<std::size_t>(f.n_embd), 1.25f);
        std::vector<float> dir(static_cast<std::size_t>(f.n_embd), 0.5f);

        ReasoningGate gate;
        gate.configure(f.dialect, CvecGateMode::Think, 2.0f, 2.0f, 2, 0, true);
        gate.reset(16);
        if (f.dialect == ReasoningDialect::MuseAtem) {
            const int32_t p[] = {kMuseStartId, kMuseAssistantId, kMuseSpaceToId, kMuseEqSelfId, kMuseMessageId};
            gate.ingest_prompt(p, 5);
        } else {
            const int32_t p[] = {1, f.open_tok};
            gate.ingest_prompt(p, 2);
        }

        // Token 1 inside reasoning: t_think=1 < 2 -> alpha == 0 -> bit-exact parity with baseline.
        gate.on_generated_token(101);
        std::vector<float> x_t1 = x_base;
        const float a1 = gate.current_scale(false);
        CHECK(a1 == 0.0f);
        if (a1 != 0.0f) {
            for (int i = 0; i < f.n_embd; ++i) x_t1[static_cast<std::size_t>(i)] += a1 * dir[static_cast<std::size_t>(i)];
        }
        CHECK(std::memcmp(x_t1.data(), x_base.data(), x_base.size() * sizeof(float)) == 0);

        // Token 2 inside reasoning: t_think=2 == t_start -> alpha == 2.0 -> x += 2.0 * 0.5 = 2.25.
        CHECK(gate.on_generated_token(102) == GateTransition::Activated);
        const float a2 = gate.current_scale(false);
        CHECK(std::fabs(a2 - 2.0f) < 1e-6f);
        std::vector<float> x_t2 = x_base;
        for (int i = 0; i < f.n_embd; ++i) x_t2[static_cast<std::size_t>(i)] += a2 * dir[static_cast<std::size_t>(i)];
        CHECK(std::fabs(x_t2[0] - 2.25f) < 1e-6f);
        CHECK(std::fabs(x_t2.back() - 2.25f) < 1e-6f);

        // Close reasoning -> alpha == 0.0 -> 0% interference on user answer!
        CHECK(gate.on_generated_token(f.close_tok) == GateTransition::Deactivated);
        CHECK(gate.current_scale(false) == 0.0f);
    }
}

void test_modular_cli_flags() {
    using namespace tundra::core;

    ParseOptions opts;
    opts.check_files = false;

    const char* argv_ok[] = {
        "tundra", "--cvec", "vec.gguf", "--cvec-scale", "2.5",
        "--cvec-start", "1024", "--cvec-gate", "think", "--cvec-deadline", "24",
        "--cvec-layers", "1:51"
    };
    auto r = parse_cli(static_cast<int>(sizeof(argv_ok) / sizeof(argv_ok[0])), argv_ok, opts);
    CHECK(r.ok());
    CHECK(r.config.control_vectors.size() == 1);
    if (r.config.control_vectors.size() == 1) {
        const auto& cv = r.config.control_vectors[0];
        CHECK(std::fabs(cv.scale - 2.5f) < 1e-5f);
        CHECK(cv.layer_begin == 1 && cv.layer_end == 51);
    }
    CHECK(r.config.cvec_start == 1024);
    CHECK(r.config.cvec_start_explicit);
    CHECK(r.config.cvec_gate == "think");
    CHECK(r.config.cvec_gate_explicit);
    CHECK(r.config.cvec_deadline == 24);
    CHECK(r.config.cvec_deadline_explicit);

    // Invalid flag values must fail cleanly.
    const char* bad_gate[] = {"tundra", "--cvec", "vec.gguf", "--cvec-gate", "invalid"};
    CHECK(!parse_cli(5, bad_gate, opts).ok());
    const char* bad_start[] = {"tundra", "--cvec", "vec.gguf", "--cvec-start", "-5"};
    CHECK(!parse_cli(5, bad_start, opts).ok());
    const char* bad_deadline[] = {"tundra", "--cvec", "vec.gguf", "--cvec-deadline", "xyz"};
    CHECK(!parse_cli(5, bad_deadline, opts).ok());
    const char* bad_scale[] = {"tundra", "--cvec", "vec.gguf", "--cvec-scale", "nan"};
    CHECK(!parse_cli(5, bad_scale, opts).ok());
}

void test_all_three_scopes_and_no_double_scaling(const std::filesystem::path& tmp_dir) {
    using namespace tundra::core;

    std::string err;

    // 1. Qwen4 contract: scope="layer", layers 1..39 (layer 0 unsteered), hc_mode="broadcast_all_streams",
    //    think_open_id=248068, think_close_id=248069, non-unit norm vector pre-scaled by best_lambda=2.5.
    {
        const auto p = tmp_dir / "qwen4_layer_scope.gguf";
        constexpr int32_t kDim = 32;
        constexpr int32_t kLayers = 40;
        std::vector<GgufKvSpec> kvs = {
            {"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
            {"controlvector.model_hint", 8u, "qwen4-35b-a3b", 0, 0.0f},
            {"controlvector.layer_count", 5u, "", 39, 0.0f},
            {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
            {"tundra.cvec.scope", 8u, "layer", 0, 0.0f},
            {"tundra.cvec.hc_mode", 8u, "broadcast_all_streams", 0, 0.0f},
            {"tundra.cvec.sign_convention", 8u, "plus_shortens_canonical", 0, 0.0f},
            {"tundra.cvec.scale", 8u, "2.500000", 0, 0.0f},
            {"tundra.cvec.layers", 8u, "1..39", 0, 0.0f},
            {"tundra.cvec.gate", 8u, "think", 0, 0.0f},
            {"tundra.cvec.t_start", 5u, "", 512, 0.0f},
            {"tundra.cvec.t_ramp", 5u, "", 128, 0.0f},
            {"tundra.cvec.think_open_id", 5u, "", 248068, 0.0f},
            {"tundra.cvec.think_close_id", 5u, "", 248069, 0.0f},
        };
        std::vector<GgufTensorSpec> tensors;
        for (int l = 1; l <= 39; ++l) {
            // Deliberately use L2 norm == 0.65 (!= 2.5) to prove baked_scale is ALWAYS best_lambda
            // from metadata and never double-multiplies by best_lambda!
            GgufTensorSpec tf;
            tf.name = "direction." + std::to_string(l);
            tf.type = 0u;
            tf.f32_values.assign(kDim, 0.0f);
            tf.f32_values[0] = 0.65f;
            tensors.push_back(tf);

            GgufTensorSpec tb;
            tb.name = "direction_bf16." + std::to_string(l);
            tb.type = 30u;
            tb.bf16_values.assign(kDim, 0u);
            tb.bf16_values[0] = f32_to_bf16_bits(0.65f);
            tensors.push_back(tb);
        }
        CHECK(write_synthetic_gguf(p, kvs, tensors));

        AdditiveCvecData d;
        CHECK(load_additive_cvec_gguf(p.string(), kDim, kLayers, 0, -1, d, err));
        CHECK(d.scope == CvecScope::Layer);
        CHECK(std::string(cvec_scope_name(d.scope)) == "layer");
        CHECK(d.hc_mode == "broadcast_all_streams");
        CHECK(d.active_layers == 39);
        CHECK(!d.layer_active(0));
        CHECK(d.layer_active(1));
        CHECK(d.layer_active(39));
        CHECK(d.default_t_start == 512);
        CHECK(d.default_t_ramp == 128);
        CHECK(d.has_metadata_t_ramp);
        CHECK(d.think_open_id == 248068);
        CHECK(d.think_close_id == 248069);
        // Critical no-double-multiplication check:
        // omitted --cvec-scale -> target = best_lambda (2.5) -> alpha == 1.0 (NOT 2.5!)
        CHECK(std::fabs(d.baked_scale - 2.5f) < 1e-5f);
        const float omitted_scale = d.resolve_scale(999.0f, false);
        CHECK(std::fabs(omitted_scale - 2.5f) < 1e-5f);
        CHECK(std::fabs(d.effective_alpha(omitted_scale) - 1.0f) < 1e-6f);
        // explicit --cvec-scale X -> alpha == X / best_lambda
        CHECK(std::fabs(d.effective_alpha(d.resolve_scale(1.25f, true)) - 0.5f) < 1e-6f);
        CHECK(std::fabs(d.effective_alpha(d.resolve_scale(2.0f, true)) - 0.8f) < 1e-6f);
        CHECK(std::fabs(d.effective_alpha(d.resolve_scale(-2.5f, true)) + 1.0f) < 1e-6f);
        CHECK(d.effective_alpha(d.resolve_scale(0.0f, true)) == 0.0f);
    }

    // 2. Inkling-2-Mini contract: BOTH scope="visit" (48 logical visits 1..47) AND scope="layer" (24 phys layers 1..23),
    //    with gate="content_thinking".
    {
        const auto p_visit = tmp_dir / "inkling_visit_scope.gguf";
        const auto p_layer = tmp_dir / "inkling_layer_scope.gguf";
        constexpr int32_t kDim = 32;
        std::vector<GgufKvSpec> kvs_visit = {
            {"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
            {"controlvector.model_hint", 8u, "inkling2-mini", 0, 0.0f},
            {"controlvector.layer_count", 5u, "", 47, 0.0f},
            {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
            {"tundra.cvec.scope", 8u, "visit", 0, 0.0f},
            {"tundra.cvec.scale", 8u, "1.800000", 0, 0.0f},
            {"tundra.cvec.gate", 8u, "content_thinking", 0, 0.0f},
            {"tundra.cvec.t_start", 5u, "", 256, 0.0f},
            {"tundra.cvec.t_ramp", 5u, "", 0, 0.0f},
            {"tundra.cvec.think_open_id", 5u, "", 200008, 0.0f},
            {"tundra.cvec.think_close_id", 5u, "", 200010, 0.0f},
        };
        std::vector<GgufTensorSpec> tv;
        for (int v = 1; v <= 47; ++v) {
            GgufTensorSpec tf;
            tf.name = "direction." + std::to_string(v);
            tf.type = 0u;
            tf.f32_values.assign(kDim, 0.0f);
            tf.f32_values[0] = 1.8f;
            tv.push_back(tf);
        }
        CHECK(write_synthetic_gguf(p_visit, kvs_visit, tv));

        AdditiveCvecData dv;
        CHECK(load_additive_cvec_gguf(p_visit.string(), kDim, 48, 0, -1, dv, err));
        CHECK(dv.scope == CvecScope::Visit);
        CHECK(dv.active_layers == 47);
        CHECK(!dv.layer_active(0));
        CHECK(dv.layer_active(1));
        CHECK(dv.layer_active(47));
        CHECK(dv.resolved_default_gate() == CvecGateMode::Think);
        CHECK(std::fabs(dv.effective_alpha(dv.resolved_default_scale()) - 1.0f) < 1e-6f);

        std::vector<GgufKvSpec> kvs_layer = {
            {"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
            {"controlvector.model_hint", 8u, "inkling2-mini", 0, 0.0f},
            {"controlvector.layer_count", 5u, "", 23, 0.0f},
            {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
            {"tundra.cvec.scope", 8u, "layer", 0, 0.0f},
            {"tundra.cvec.scale", 8u, "1.800000", 0, 0.0f},
            {"tundra.cvec.gate", 8u, "content_thinking", 0, 0.0f},
            {"tundra.cvec.think_open_id", 5u, "", 200008, 0.0f},
            {"tundra.cvec.think_close_id", 5u, "", 200010, 0.0f},
        };
        std::vector<GgufTensorSpec> tl;
        for (int l = 1; l <= 23; ++l) {
            GgufTensorSpec tf;
            tf.name = "direction." + std::to_string(l);
            tf.type = 0u;
            tf.f32_values.assign(kDim, 0.0f);
            tf.f32_values[0] = 1.8f;
            tl.push_back(tf);
        }
        CHECK(write_synthetic_gguf(p_layer, kvs_layer, tl));

        AdditiveCvecData dl;
        CHECK(load_additive_cvec_gguf(p_layer.string(), kDim, 48, 0, -1, dl, err));
        CHECK(dl.scope == CvecScope::Layer);
        CHECK(dl.active_layers == 23);
        CHECK(!dl.layer_active(0));
        CHECK(dl.layer_active(1));
        CHECK(dl.layer_active(23));
        CHECK(dl.max_layer < 24);
        CHECK(dl.digest != dv.digest);
    }

    // 3. Mistral-5-Nano (NemoChonk) contract: scope="block", block_idx 1..39 (block 0 unsteered).
    {
        const auto p_blk = tmp_dir / "nano_block_scope.gguf";
        constexpr int32_t kDim = 32;
        std::vector<GgufKvSpec> kvs_blk = {
            {"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
            {"controlvector.model_hint", 8u, "nemochonk-nano-95b", 0, 0.0f},
            {"controlvector.layer_count", 5u, "", 39, 0.0f},
            {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
            {"tundra.cvec.scope", 8u, "block", 0, 0.0f},
            {"tundra.cvec.scale", 8u, "3.000000", 0, 0.0f},
            {"tundra.cvec.gate", 8u, "think", 0, 0.0f},
            {"tundra.cvec.t_start", 5u, "", 1024, 0.0f},
            {"tundra.cvec.t_ramp", 5u, "", 512, 0.0f},
            {"tundra.cvec.think_open_id", 5u, "", 34, 0.0f},
            {"tundra.cvec.think_close_id", 5u, "", 35, 0.0f},
        };
        std::vector<GgufTensorSpec> tb;
        for (int b = 1; b <= 39; ++b) {
            GgufTensorSpec tf;
            tf.name = "direction." + std::to_string(b);
            tf.type = 0u;
            tf.f32_values.assign(kDim, 0.0f);
            tf.f32_values[0] = 3.0f;
            tb.push_back(tf);
        }
        CHECK(write_synthetic_gguf(p_blk, kvs_blk, tb));

        AdditiveCvecData db;
        CHECK(load_additive_cvec_gguf(p_blk.string(), kDim, 40, 0, -1, db, err));
        CHECK(db.scope == CvecScope::Block);
        CHECK(std::string(cvec_scope_name(db.scope)) == "block");
        CHECK(db.active_layers == 39);
        CHECK(!db.layer_active(0));
        CHECK(db.layer_active(1));
        CHECK(db.layer_active(39));
        CHECK(db.default_t_ramp == 512);
        CHECK(std::fabs(db.baked_scale - 3.0f) < 1e-5f);
        CHECK(std::fabs(db.effective_alpha(db.resolved_default_scale()) - 1.0f) < 1e-6f);
        CHECK(std::fabs(db.effective_alpha(1.5f) - 0.5f) < 1e-6f);
    }

    // 4. Reject unknown tundra.cvec.scope and unknown tundra.cvec.hc_mode.
    {
        const auto p_bad_scope = tmp_dir / "bad_scope.gguf";
        GgufTensorSpec t;
        t.name = "direction.1";
        t.type = 0u;
        t.f32_values.assign(16, 0.1f);
        CHECK(write_synthetic_gguf(
            p_bad_scope,
            {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
             {"tundra.cvec.scope", 8u, "head", 0, 0.0f}},
            {t}));
        AdditiveCvecData bad;
        CHECK(!load_additive_cvec_gguf(p_bad_scope.string(), 16, 4, 0, -1, bad, err));

        const auto p_bad_hc = tmp_dir / "bad_hc.gguf";
        CHECK(write_synthetic_gguf(
            p_bad_hc,
            {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
             {"tundra.cvec.hc_mode", 8u, "stream0_only", 0, 0.0f}},
            {t}));
        CHECK(!load_additive_cvec_gguf(p_bad_hc.string(), 16, 4, 0, -1, bad, err));
    }
}

void test_t_ramp_linear_warmup_and_delimiters(const std::filesystem::path& tmp_dir) {
    using namespace tundra::core;

    // 1. Linear warmup from t_start=4 to t_start+t_ramp=12 (t_ramp=8), active_alpha=1.0.
    ReasoningGate g;
    g.configure(ReasoningDialect::QwenThink, CvecGateMode::Think, 2.5f, 1.0f, 4, 0, true, 8);
    CHECK(g.t_ramp() == 8);
    CHECK(g.snapshot().t_ramp == 8);
    g.reset(64);
    const int32_t prompt[2] = {10, kQwenThinkOpenId};
    g.ingest_prompt(prompt, 2);
    CHECK(g.in_reasoning());
    CHECK(g.current_scale(true) == 0.0f);
    CHECK(g.current_scale(false) == 0.0f);

    // Tokens 1..4 (t_think == 1..4 <= t_start): ramp == 0.0 (not yet active).
    for (int i = 1; i <= 4; ++i) {
        CHECK(g.on_generated_token(100 + i) == GateTransition::None);
        CHECK(g.current_scale(false) == 0.0f);
    }

    // Speculative verify window starting at t_think=4:
    // row 0: t_think=4 -> 0.0; row 1: t_think=5 -> 1/8=0.125; row 2: t_think=6 -> 2/8=0.25; row 3: close -> 0.0.
    const int32_t vtoks[4] = {104, 105, 106, kQwenThinkCloseId};
    float vs[4] = {-1.f, -1.f, -1.f, -1.f};
    g.fill_verify_scales(vtoks, 4, vs, false);
    CHECK(vs[0] == 0.0f);
    CHECK(std::fabs(vs[1] - 0.125f) < 1e-6f);
    CHECK(std::fabs(vs[2] - 0.25f) < 1e-6f);
    CHECK(vs[3] == 0.0f);

    // Token 5 (t_think=5): activates at 1/8.
    CHECK(g.on_generated_token(105) == GateTransition::Activated);
    CHECK(std::fabs(g.current_scale(false) - 0.125f) < 1e-6f);
    // Tokens 6, 7, 8 -> t_think=8 (half ramp) -> 0.5.
    CHECK(g.on_generated_token(106) == GateTransition::None);
    CHECK(g.on_generated_token(107) == GateTransition::None);
    CHECK(g.on_generated_token(108) == GateTransition::None);
    CHECK(std::fabs(g.current_scale(false) - 0.5f) < 1e-6f);
    // Tokens 9, 10, 11, 12 -> t_think=12 (full ramp) -> 1.0.
    for (int i = 9; i <= 12; ++i) CHECK(g.on_generated_token(100 + i) == GateTransition::None);
    CHECK(std::fabs(g.current_scale(false) - 1.0f) < 1e-6f);
    // Token 13 -> clamped at 1.0.
    CHECK(g.on_generated_token(113) == GateTransition::None);
    CHECK(std::fabs(g.current_scale(false) - 1.0f) < 1e-6f);
    // Close -> immediate 0.0!
    CHECK(g.on_generated_token(kQwenThinkCloseId) == GateTransition::Deactivated);
    CHECK(g.current_scale(false) == 0.0f);

    // cache_key distinguishes t_ramp values.
    ReasoningGate g_step, g_ramp16, g_always_ramp;
    g_step.configure(ReasoningDialect::QwenThink, CvecGateMode::Think, 2.5f, 1.0f, 4, 0, true, 0);
    g_ramp16.configure(ReasoningDialect::QwenThink, CvecGateMode::Think, 2.5f, 1.0f, 4, 0, true, 16);
    g_always_ramp.configure(ReasoningDialect::QwenThink, CvecGateMode::Always, 2.5f, 1.0f, 4, 0, true, 8);
    CHECK(g.cache_key(0xAAULL) != g_step.cache_key(0xAAULL));
    CHECK(g.cache_key(0xAAULL) != g_ramp16.cache_key(0xAAULL));
    CHECK(std::fabs(g_always_ramp.current_scale(true) - 1.0f) < 1e-6f);
    CHECK(std::fabs(g_always_ramp.current_scale(false) - 1.0f) < 1e-6f);

    // 2. GGUF think_open_id / think_close_id metadata overrides across Qwen4, Inkling, Nano, and MuseAtem.
    const auto p_custom = tmp_dir / "custom_delims.gguf";
    GgufTensorSpec td;
    td.name = "direction.1";
    td.type = 0u;
    td.f32_values.assign(16, 0.25f);
    CHECK(write_synthetic_gguf(
        p_custom,
        {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
         {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
         {"tundra.cvec.scale", 8u, "2.000000", 0, 0.0f},
         {"tundra.cvec.think_open_id", 5u, "", 99001, 0.0f},
         {"tundra.cvec.think_close_id", 5u, "", 99002, 0.0f}},
        {td}));
    std::string err;
    AdditiveCvecData dc;
    CHECK(load_additive_cvec_gguf(p_custom.string(), 16, 4, 0, -1, dc, err));
    CHECK(dc.think_open_id == 99001);
    CHECK(dc.think_close_id == 99002);

    const ReasoningDialect dialects[3] = {
        ReasoningDialect::QwenThink,
        ReasoningDialect::InklingChannel,
        ReasoningDialect::MistralThink,
    };
    const int32_t default_opens[3] = {kQwenThinkOpenId, kInkContentThinkId, kMistralThinkOpenId};
    for (int di = 0; di < 3; ++di) {
        ReasoningGate gd, gc;
        gd.configure(dialects[di], CvecGateMode::Think, 2.0f, 1.0f, 1, 2, true, 0);
        gc.configure(dialects[di], CvecGateMode::Think, 2.0f, 1.0f, 1, 2, true, 0);
        gc.apply_metadata_delimiters(dc);
        CHECK(gc.open_id() == 99001);
        CHECK(gc.close_id() == 99002);
        CHECK(gc.cache_key(dc.digest) != gd.cache_key(dc.digest));

        gc.reset(4);
        // Default open token must NOT trigger reasoning after GGUF override.
        const int32_t p_def[1] = {default_opens[di]};
        gc.ingest_prompt(p_def, 1);
        CHECK(!gc.in_reasoning());

        // Custom GGUF open token DOES trigger reasoning.
        const int32_t p_ovr[1] = {99001};
        gc.ingest_prompt(p_ovr, 1);
        CHECK(gc.in_reasoning());
        CHECK(gc.on_generated_token(500) == GateTransition::Activated);
        CHECK(std::fabs(gc.current_scale(false) - 1.0f) < 1e-6f);
        // Custom GGUF close token closes reasoning cleanly.
        CHECK(gc.on_generated_token(99002) == GateTransition::Deactivated);
        CHECK(!gc.in_reasoning());
        CHECK(gc.current_scale(false) == 0.0f);

        // Deadline exit uses custom close_id as its first token!
        gc.configure(dialects[di], CvecGateMode::Think, 2.0f, 1.0f, 1, 4, true, 0);
        gc.apply_metadata_delimiters(dc);
        gc.reset(5);
        gc.ingest_prompt(p_ovr, 1);
        gc.on_generated_token(501);
        int32_t forced = -1;
        bool trig = false;
        CHECK(gc.poll_deadline_token(forced, trig));
        CHECK(trig);
        CHECK(forced == 99002);
    }

    // MuseAtem honors think_close_id / eom_token_id override.
    ReasoningGate gm;
    gm.configure(ReasoningDialect::MuseAtem, CvecGateMode::Think, 2.0f, 1.0f, 1, 2, true, 0);
    gm.apply_metadata_delimiters(dc);
    CHECK(gm.close_id() == 99002);
    gm.reset(10);
    const int32_t mp[] = {kMuseStartId, kMuseAssistantId, kMuseSpaceToId, kMuseEqSelfId, kMuseMessageId};
    gm.ingest_prompt(mp, 5);
    CHECK(gm.on_generated_token(123) == GateTransition::Activated);
    CHECK(gm.on_generated_token(99002) == GateTransition::Deactivated);
    CHECK(!gm.in_reasoning());
}

void test_v2_strict_contract_and_deadline_fixes(const std::filesystem::path& tmp_dir) {
    using namespace tundra::core;
    std::string err;
    constexpr int32_t kDim = 16;
    GgufTensorSpec t1;
    t1.name = "direction.1";
    t1.type = 0u;
    t1.f32_values.assign(kDim, 0.25f);

    // missing tundra.cvec.mode or wrong mode rejected.
    {
        const auto p = tmp_dir / "no_mode.gguf";
        CHECK(write_synthetic_gguf(p, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                       {"tundra.cvec.scale", 6u, "", 0, 1.0f}}, {t1}));
        AdditiveCvecData d;
        CHECK(!load_additive_cvec_gguf(p.string(), kDim, 8, 0, -1, d, err));

        const auto p2 = tmp_dir / "bad_mode.gguf";
        CHECK(write_synthetic_gguf(p2, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                        {"tundra.cvec.mode", 8u, "proj", 0, 0.0f},
                                        {"tundra.cvec.scale", 6u, "", 0, 1.0f}}, {t1}));
        CHECK(!load_additive_cvec_gguf(p2.string(), kDim, 8, 0, -1, d, err));
    }

    // missing/non-positive tundra.cvec.scale rejected; tiny positive scale (1e-7) allowed without 1e-6 cutoff.
    {
        const auto p_no = tmp_dir / "no_scale.gguf";
        CHECK(write_synthetic_gguf(p_no, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                          {"tundra.cvec.mode", 8u, "add", 0, 0.0f}}, {t1}));
        AdditiveCvecData d;
        CHECK(!load_additive_cvec_gguf(p_no.string(), kDim, 8, 0, -1, d, err));

        const auto p_zero = tmp_dir / "zero_scale.gguf";
        CHECK(write_synthetic_gguf(p_zero, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                            {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                            {"tundra.cvec.scale", 6u, "", 0, 0.0f}}, {t1}));
        CHECK(!load_additive_cvec_gguf(p_zero.string(), kDim, 8, 0, -1, d, err));

        const auto p_neg = tmp_dir / "neg_scale.gguf";
        CHECK(write_synthetic_gguf(p_neg, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                           {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                           {"tundra.cvec.scale", 6u, "", 0, -1.5f}}, {t1}));
        CHECK(!load_additive_cvec_gguf(p_neg.string(), kDim, 8, 0, -1, d, err));

        const auto p_tiny = tmp_dir / "tiny_scale.gguf";
        CHECK(write_synthetic_gguf(p_tiny, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                            {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                            {"tundra.cvec.scale", 6u, "", 0, 1e-7f}}, {t1}));
        CHECK(load_additive_cvec_gguf(p_tiny.string(), kDim, 8, 0, -1, d, err));
        float alpha = -1.0f;
        CHECK(d.compute_effective_alpha(1e-7f, false, alpha, err));
        CHECK(alpha == 1.0f);
        CHECK(d.compute_effective_alpha(5e-8f, true, alpha, err));
        CHECK(std::fabs(alpha - 0.5f) < 1e-4f);
        CHECK(!d.compute_effective_alpha(1e38f, true, alpha, err));
    }

    // direction.0 rejected; invalid tundra.cvec.gate rejected; mismatched tundra.cvec.layers rejected even under --cvec-layers filter.
    {
        GgufTensorSpec t0 = t1;
        t0.name = "direction.0";
        const auto p0 = tmp_dir / "dir0.gguf";
        CHECK(write_synthetic_gguf(p0, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                        {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                        {"tundra.cvec.scale", 6u, "", 0, 1.0f}}, {t0}));
        AdditiveCvecData d;
        CHECK(!load_additive_cvec_gguf(p0.string(), kDim, 8, 0, -1, d, err));

        const auto p_gate = tmp_dir / "bad_gate.gguf";
        CHECK(write_synthetic_gguf(p_gate, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                            {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                            {"tundra.cvec.scale", 6u, "", 0, 1.0f},
                                            {"tundra.cvec.gate", 8u, "sometimes", 0, 0.0f}}, {t1}));
        CHECK(!load_additive_cvec_gguf(p_gate.string(), kDim, 8, 0, -1, d, err));

        GgufTensorSpec t2 = t1;
        t2.name = "direction.2";
        const auto p_csv_bad = tmp_dir / "bad_layers_csv.gguf";
        CHECK(write_synthetic_gguf(p_csv_bad, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                               {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                               {"tundra.cvec.scale", 6u, "", 0, 1.0f},
                                               {"tundra.cvec.layers", 8u, "1,3", 0, 0.0f}}, {t1, t2}));
        CHECK(!load_additive_cvec_gguf(p_csv_bad.string(), kDim, 8, 1, 1, d, err));

        const auto p_csv_ok = tmp_dir / "ok_layers_csv.gguf";
        CHECK(write_synthetic_gguf(p_csv_ok, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                              {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                              {"tundra.cvec.scale", 6u, "", 0, 1.0f},
                                              {"tundra.cvec.layers", 8u, "1,2", 0, 0.0f},
                                              {"tundra.cvec.t_start", 8u, "16", 0, 0.0f},
                                              {"tundra.cvec.t_ramp", 8u, "4", 0, 0.0f},
                                              {"tundra.cvec.deadline_remaining", 8u, "12", 0, 0.0f}}, {t1, t2}));
        CHECK(load_additive_cvec_gguf(p_csv_ok.string(), kDim, 8, 1, 1, d, err));
        CHECK(d.active_layers == 1);
        CHECK(d.raw_layer_count == 2);
        CHECK(d.raw_min_layer == 1);
        CHECK(d.raw_max_layer == 2);
        CHECK(d.default_t_start == 16);
        CHECK(d.default_t_ramp == 4);
        CHECK(d.default_deadline == 12);
    }

    // validate_cvec_family_compat checks scope, target_family, Inkling raw layer bounds, and vocab bounds.
    {
        GgufTensorSpec t24 = t1;
        t24.name = "direction.24";
        const auto p_ink_bad = tmp_dir / "ink_layer_24.gguf";
        CHECK(write_synthetic_gguf(p_ink_bad, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                               {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                               {"tundra.cvec.scale", 6u, "", 0, 1.0f},
                                               {"tundra.cvec.scope", 8u, "layer", 0, 0.0f},
                                               {"tundra.cvec.target_family", 8u, "inkling2-mini", 0, 0.0f}}, {t1, t24}));
        AdditiveCvecData d;
        // Even with --cvec-layers 1:10 filtering active layers to 1..10, raw_max_layer == 24 must fail Inkling layer validation (phys_layers=24)!
        CHECK(load_additive_cvec_gguf(p_ink_bad.string(), kDim, 48, 1, 10, d, err));
        CHECK(!validate_cvec_family_compat(d, ReasoningDialect::InklingChannel, 24, 200000, err));

        // Scope=block rejected for Qwen4, Muse, Inkling; accepted for MistralThink (Nano).
        const auto p_blk = tmp_dir / "scope_blk.gguf";
        CHECK(write_synthetic_gguf(p_blk, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                           {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                           {"tundra.cvec.scale", 6u, "", 0, 1.0f},
                                           {"tundra.cvec.scope", 8u, "block", 0, 0.0f}}, {t1}));
        CHECK(load_additive_cvec_gguf(p_blk.string(), kDim, 40, 0, -1, d, err));
        CHECK(!validate_cvec_family_compat(d, ReasoningDialect::QwenThink, 40, 250000, err));
        CHECK(!validate_cvec_family_compat(d, ReasoningDialect::MuseAtem, 52, 262144, err));
        CHECK(!validate_cvec_family_compat(d, ReasoningDialect::InklingChannel, 24, 200000, err));
        CHECK(validate_cvec_family_compat(d, ReasoningDialect::MistralThink, 40, 131072, err));

        // Muse rejects non-ATEM think_open_id; out-of-vocab delimiter IDs rejected for all families.
        const auto p_bad_open = tmp_dir / "bad_open.gguf";
        CHECK(write_synthetic_gguf(p_bad_open, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                                {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                                {"tundra.cvec.scale", 6u, "", 0, 1.0f},
                                                {"tundra.cvec.think_open_id", 5u, "", 500000, 0.0f}}, {t1}));
        CHECK(load_additive_cvec_gguf(p_bad_open.string(), kDim, 52, 0, -1, d, err));
        CHECK(!validate_cvec_family_compat(d, ReasoningDialect::MuseAtem, 52, 600000, err));
        CHECK(!validate_cvec_family_compat(d, ReasoningDialect::QwenThink, 40, 250000, err));
        CHECK(validate_cvec_family_compat(d, ReasoningDialect::QwenThink, 40, 600000, err));

        const auto p_bad_close = tmp_dir / "bad_close.gguf";
        CHECK(write_synthetic_gguf(p_bad_close, {{"general.architecture", 8u, "tundra.controlvector.add", 0, 0.0f},
                                                 {"tundra.cvec.mode", 8u, "add", 0, 0.0f},
                                                 {"tundra.cvec.scale", 6u, "", 0, 1.0f},
                                                 {"tundra.cvec.think_close_id", 5u, "", 300000, 0.0f}}, {t1}));
        CHECK(load_additive_cvec_gguf(p_bad_close.string(), kDim, 52, 0, -1, d, err));
        CHECK(!validate_cvec_family_compat(d, ReasoningDialect::MuseAtem, 52, 262144, err));
        CHECK(validate_cvec_family_compat(d, ReasoningDialect::MuseAtem, 52, 600000, err));
    }

    // scale=0 (active_alpha == 0.0f) disables deadline completely (100% parity with unloaded).
    {
        ReasoningGate g;
        g.configure(ReasoningDialect::MuseAtem, CvecGateMode::Think, 0.0f, 0.0f, 0, 24, true, 0);
        g.reset(64);
        const int32_t mp[] = {kMuseStartId, kMuseAssistantId, kMuseSpaceToId, kMuseEqSelfId, kMuseMessageId};
        g.ingest_prompt(mp, 5);
        CHECK(g.in_reasoning());
        CHECK(g.cache_key(0x1234ULL) == 0ULL);
        CHECK(g.max_tokens_before_deadline() == -1);
        CHECK(!g.near_deadline(16));
        for (int i = 0; i < 64; ++i) {
            int32_t forced = -1;
            bool trig = false;
            CHECK(!g.poll_deadline_token(forced, trig));
            g.on_generated_token(1000 + i);
        }
    }

    // Muse deadline=3 < exit_len=6 must emit full 6-token exit without truncation.
    {
        ReasoningGate g;
        g.configure(ReasoningDialect::MuseAtem, CvecGateMode::Think, 1.5f, 1.0f, 0, 3, true, 0);
        g.reset(24);
        const int32_t mp[] = {kMuseStartId, kMuseAssistantId, kMuseSpaceToId, kMuseEqSelfId, kMuseMessageId};
        g.ingest_prompt(mp, 5);
        std::vector<int32_t> emitted;
        for (int i = 0; i < 24; ++i) {
            int32_t forced = -1;
            bool trig = false;
            int32_t tok = 500 + i;
            if (g.poll_deadline_token(forced, trig)) tok = forced;
            emitted.push_back(tok);
            g.on_generated_token(tok);
        }
        CHECK(emitted.size() == 24u);
        // Full 6-token exit occupies indices 18..23 (remaining == 6..1).
        CHECK(emitted[17] == 517);
        CHECK(emitted[18] == kMuseEomId);
        CHECK(emitted[19] == kMuseStartId);
        CHECK(emitted[20] == kMuseAssistantId);
        CHECK(emitted[21] == kMuseSpaceToId);
        CHECK(emitted[22] == kMuseEqUserId);
        CHECK(emitted[23] == kMuseMessageId);

        // If max_tokens < exit_len (e.g. 4 < 6), never emit a truncated partial exit sequence.
        g.reset(4);
        g.ingest_prompt(mp, 5);
        for (int i = 0; i < 4; ++i) {
            int32_t forced = -1;
            bool trig = false;
            CHECK(!g.poll_deadline_token(forced, trig));
            g.on_generated_token(600 + i);
        }
    }

    // Simulated Nano MTP draft clamp hits exact exit indices 2, 5, 6, 8, 10 with zero overshoot.
    {
        const int thresholds[] = {2, 5, 6, 8, 10};
        constexpr int kMaxNew = 16;
        for (int target_idx : thresholds) {
            const int dl = kMaxNew - target_idx;
            ReasoningGate g;
            g.configure(ReasoningDialect::MistralThink, CvecGateMode::Think, 1.0f, 1.0f, 0, dl, true, 0);
            g.reset(kMaxNew);
            const int32_t p[1] = {kMistralThinkOpenId};
            g.ingest_prompt(p, 1);

            int next_id = 700;
            std::vector<int32_t> out;
            while (static_cast<int>(out.size()) < kMaxNew) {
                out.push_back(next_id);
                g.on_generated_token(next_id);
                if (static_cast<int>(out.size()) >= kMaxNew) break;
                int32_t forced = -1;
                bool trig = false;
                if (g.poll_deadline_token(forced, trig)) {
                    next_id = forced;
                    continue;
                }
                const int rem_dl = g.max_tokens_before_deadline();
                const int step_max_drafts = (rem_dl >= 0) ? (std::max)(0, rem_dl - 1) : 3;
                const int drafts = (std::min)(3, step_max_drafts);
                // Simulate MTP accepting all `drafts` tokens -> produces `1 + drafts` normal tokens.
                const int produced = 1 + drafts;
                for (int k = 0; k + 1 < produced && static_cast<int>(out.size()) < kMaxNew; ++k) {
                    const int tid = 700 + static_cast<int>(out.size());
                    out.push_back(tid);
                    g.on_generated_token(tid);
                }
                next_id = 700 + static_cast<int>(out.size());
            }
            CHECK(static_cast<int>(out.size()) == kMaxNew);
            CHECK(out[static_cast<size_t>(target_idx)] == kMistralThinkCloseId);
            for (int j = 0; j < target_idx; ++j) {
                CHECK(out[static_cast<size_t>(j)] != kMistralThinkCloseId);
            }
        }
    }
}

} // namespace

int main() {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "tundra_additive_cvec_test_tmp";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    test_parser_and_validation(tmp_dir);
    test_muse_atem_gate_and_deadline();
    test_other_three_dialects_and_cache_keys();
    test_synthetic_all_four_families_post_ffn_math();
    test_modular_cli_flags();
    test_all_three_scopes_and_no_double_scaling(tmp_dir);
    test_t_ramp_linear_warmup_and_delimiters(tmp_dir);
    test_v2_strict_contract_and_deadline_fixes(tmp_dir);

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("additive_cvec_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
