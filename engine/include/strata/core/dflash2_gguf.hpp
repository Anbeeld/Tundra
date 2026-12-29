// include/strata/core/dflash2_gguf.hpp - pure-host parser/validator for native GGUF DFlash2
// drafters (general.architecture == "dflash", e.g. Unsloth dflash-Qwen4-35B-A3B-*.gguf).
//
// Header-only and CUDA-free so host unit tests (ASan+UBSan) can exercise every metadata,
// shape, bounds, and error path directly without a GPU.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

// Single source of truth shared with Dflash2Drafter::kMaxLayers (kring_/vring_/ev_ctx_/kpool_/kdraft_).
inline constexpr int kDflash2MaxLayers = 8;

struct Dflash2GgufTensor {
    std::string df2_name;     // canonical DF2P tensor name consumed by Dflash2Drafter
    std::string gguf_name;    // source tensor name inside the GGUF file
    uint32_t gguf_type = 0;   // source GGUF ggml_type id
    int rows = 0;             // DF2P row count (GGUF ne1 for 2D, or flattened rows)
    int cols = 0;             // DF2P col count (GGUF ne0 for 2D, or elements)
    bool is_matrix = false;
    bool is_codebook = false;
    uint64_t file_off = 0;    // byte offset from start of GGUF file
    uint64_t file_bytes = 0;  // exact byte length in GGUF file
};

struct Dflash2GgufSpec {
    int hidden = 0;
    int layers = 0;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int inter = 0;
    int window = 2048;
    int conv_group = 16;
    int conv_kernel = 2;
    int block_size = 8;
    int rank = 256;
    int top_k = 16;
    int mask_token = -1;
    int64_t vocab = 0;
    float rope_theta = 10000000.0f;
    float eps = 1e-6f;
    bool causal = true;
    std::vector<int> taps;          // 0-based target layer indices (GGUF target_layers - 1)
    std::string pack_tap = "block-input";
    std::string pack_source;
    std::vector<Dflash2GgufTensor> tensors;
};

inline bool parse_dflash2_gguf(const strata::GgufFile& gf, Dflash2GgufSpec& out, std::string& err) {
    out = Dflash2GgufSpec{};

    const auto* arch = gf.get("general.architecture");
    if (arch == nullptr || arch->type != strata::MetaType::STRING || arch->s != "dflash") {
        const std::string got = (arch && arch->type == strata::MetaType::STRING) ? arch->s : "<missing>";
        err = "dflash2: GGUF general.architecture is '" + got + "', expected 'dflash'";
        return false;
    }

    auto is_int_type = [](strata::MetaType t) -> bool {
        switch (t) {
        case strata::MetaType::U8:
        case strata::MetaType::I8:
        case strata::MetaType::U16:
        case strata::MetaType::I16:
        case strata::MetaType::U32:
        case strata::MetaType::I32:
        case strata::MetaType::U64:
        case strata::MetaType::I64:
            return true;
        default:
            return false;
        }
    };
    auto extract_nonneg_int = [&](const strata::MetaValue& v, int& dst) -> bool {
        switch (v.type) {
        case strata::MetaType::U8:
        case strata::MetaType::U16:
        case strata::MetaType::U32:
        case strata::MetaType::U64:
            if (v.u > (uint64_t) INT_MAX) return false;
            dst = (int) v.u;
            return true;
        case strata::MetaType::I8:
        case strata::MetaType::I16:
        case strata::MetaType::I32:
        case strata::MetaType::I64: {
            const int64_t sv = (int64_t) v.u;
            if (sv < 0 || sv > (int64_t) INT_MAX) return false;
            dst = (int) sv;
            return true;
        }
        default:
            return false;
        }
    };
    auto need_int = [&](const char* key, int& dst) -> bool {
        const auto* v = gf.get(key);
        if (v == nullptr) {
            err = std::string("dflash2: GGUF missing integer metadata ") + key;
            return false;
        }
        if (!extract_nonneg_int(*v, dst)) {
            err = std::string("dflash2: GGUF invalid or out-of-range integer metadata ") + key;
            return false;
        }
        return true;
    };
    auto opt_int = [&](const char* key, int def, int& dst) -> bool {
        const auto* v = gf.get(key);
        if (v == nullptr) {
            dst = def;
            return true;
        }
        if (!extract_nonneg_int(*v, dst)) {
            err = std::string("dflash2: GGUF invalid or out-of-range integer metadata ") + key;
            return false;
        }
        return true;
    };
    auto opt_pos_float = [&](const char* key, float def, float& dst) -> bool {
        const auto* v = gf.get(key);
        if (v == nullptr) {
            dst = def;
            return true;
        }
        double d = 0.0;
        if (v->type == strata::MetaType::F32 || v->type == strata::MetaType::F64) {
            d = v->f;
        } else if (is_int_type(v->type)) {
            int iv = 0;
            if (!extract_nonneg_int(*v, iv)) {
                err = std::string("dflash2: GGUF invalid numeric metadata ") + key;
                return false;
            }
            d = (double) iv;
        } else {
            err = std::string("dflash2: GGUF non-numeric metadata ") + key;
            return false;
        }
        if (!std::isfinite(d) || d <= 0.0 || d > (double) FLT_MAX) {
            err = std::string("dflash2: GGUF non-positive or non-finite float metadata ") + key;
            return false;
        }
        const float fv = (float) d;
        if (!std::isfinite(fv) || fv <= 0.0f) {
            err = std::string("dflash2: GGUF float metadata underflow/overflow ") + key;
            return false;
        }
        dst = fv;
        return true;
    };

    if (!need_int("dflash.embedding_length", out.hidden) ||
        !need_int("dflash.block_count", out.layers) ||
        !need_int("dflash.attention.head_count", out.heads) ||
        !need_int("dflash.attention.head_count_kv", out.kv_heads) ||
        !need_int("dflash.feed_forward_length", out.inter)) {
        return false;
    }
    int value_len = 0;
    int rope_dim = 0;
    float logit_scale = 1.0f;
    if (!opt_int("dflash.attention.key_length", 128, out.head_dim) ||
        !opt_int("dflash.attention.value_length", out.head_dim, value_len) ||
        !opt_int("dflash.rope.dimension_count", out.head_dim, rope_dim) ||
        !opt_int("dflash.attention.sliding_window", 2048, out.window) ||
        !opt_int("dflash.conv_group_size", 16, out.conv_group) ||
        !opt_int("dflash.conv_kernel_size", 2, out.conv_kernel) ||
        !opt_int("dflash.block_size", 8, out.block_size) ||
        !opt_int("dflash.selector_rank", 256, out.rank) ||
        !opt_int("dflash.selector_top_k", 16, out.top_k) ||
        !opt_pos_float("dflash.rope.freq_base", 10000000.0f, out.rope_theta) ||
        !opt_pos_float("dflash.attention.layer_norm_rms_epsilon", 1e-6f, out.eps) ||
        !opt_pos_float("dflash.logit_scale", 1.0f, logit_scale)) {
        return false;
    }
    if (value_len != out.head_dim || rope_dim != out.head_dim) {
        err = "dflash2: GGUF value_length and rope.dimension_count must match key_length";
        return false;
    }
    if (std::fabs(logit_scale - 1.0f) > 1e-5f) {
        err = "dflash2: GGUF sets unsupported dflash.logit_scale (expected 1.0)";
        return false;
    }

    if (const auto* causal_kv = gf.get("dflash.attention.causal")) {
        if (causal_kv->type != strata::MetaType::BOOL) {
            err = "dflash2: GGUF dflash.attention.causal must be a boolean";
            return false;
        }
        out.causal = (causal_kv->u != 0);
    }
    if (!out.causal) {
        err = "dflash2: GGUF sets dflash.attention.causal=false, which Dflash2Drafter does not support";
        return false;
    }

    if (!need_int("tokenizer.ggml.mask_token_id", out.mask_token)) return false;

    const auto* tl = gf.get("dflash.target_layers");
    if (tl == nullptr || tl->type != strata::MetaType::ARRAY || tl->count == 0) {
        err = "dflash2: GGUF missing dflash.target_layers array";
        return false;
    }
    if (tl->count > 64 || tl->count != (uint64_t) tl->items.size()) {
        err = "dflash2: GGUF dflash.target_layers length out of range or truncated";
        return false;
    }
    if (!is_int_type(tl->elem)) {
        err = "dflash2: GGUF dflash.target_layers must be an integer array";
        return false;
    }
    out.taps.reserve(tl->items.size());
    for (const auto& item : tl->items) {
        int one_based = 0;
        if (!extract_nonneg_int(item, one_based) || one_based < 1) {
            err = "dflash2: GGUF dflash.target_layers entry invalid or out of range";
            return false;
        }
        // DFlash GGUF stores 1-based layer outputs (target_layer_id + 1), which equals
        // block-input of layer (target_layer_id + 1) when indexing 0-based hidden states,
        // and matches DF2P's 0-based `taps` with `pack_tap = "block-input"` (e.g. [20,24,28,32,36] -> [19,23,27,31,35]).
        out.taps.push_back(one_based - 1);
    }
    auto sorted_taps = out.taps;
    std::sort(sorted_taps.begin(), sorted_taps.end());
    if (std::adjacent_find(sorted_taps.begin(), sorted_taps.end()) != sorted_taps.end()) {
        err = "dflash2: GGUF dflash.target_layers contains duplicates";
        return false;
    }

    if (const auto* swp = gf.get("dflash.attention.sliding_window_pattern")) {
        if (swp->type != strata::MetaType::ARRAY || swp->elem != strata::MetaType::BOOL ||
            swp->count != (uint64_t) out.layers || swp->count != (uint64_t) swp->items.size()) {
            err = "dflash2: GGUF dflash.attention.sliding_window_pattern length or type invalid";
            return false;
        }
        for (const auto& item : swp->items) {
            if (item.type != strata::MetaType::BOOL || item.u == 0) {
                err = "dflash2: GGUF dflash.attention.sliding_window_pattern must enable sliding window on every layer";
                return false;
            }
        }
    }

    const strata::TensorInfo* pred_ti = gf.find("selector_predecessor.weight");
    const strata::TensorInfo* succ_ti = gf.find("selector_successor.weight");
    if (pred_ti == nullptr || succ_ti == nullptr || pred_ti->shape.size() != 2 || succ_ti->shape.size() != 2) {
        err = "dflash2: GGUF missing 2D selector_predecessor.weight / selector_successor.weight";
        return false;
    }
    if (pred_ti->shape[1] == 0 || pred_ti->shape[1] > (uint64_t) INT_MAX ||
        succ_ti->shape[1] != pred_ti->shape[1] ||
        pred_ti->shape[0] != (uint64_t) out.rank || succ_ti->shape[0] != (uint64_t) out.rank) {
        err = "dflash2: GGUF selector codebook shape disagrees with selector_rank/vocab";
        return false;
    }
    out.vocab = (int64_t) pred_ti->shape[1];

    if (const auto* base_name = gf.get("general.base_model.0.name");
        base_name != nullptr && base_name->type == strata::MetaType::STRING) {
        out.pack_source = base_name->s;
    } else if (const auto* nm = gf.get("general.name");
               nm != nullptr && nm->type == strata::MetaType::STRING) {
        out.pack_source = nm->s;
    }
    out.pack_tap = "block-input";

    // Validate all base dimensions BEFORE deriving conv_stride, NH*HD, NKV*HD, taps*N.
    if (out.layers < 1 || out.layers > kDflash2MaxLayers ||
        out.head_dim != 128 || out.heads < 4 || (out.heads % 4) != 0 ||
        out.kv_heads < 1 || ((out.heads / 4) % out.kv_heads) != 0 ||
        (int64_t) out.heads + out.kv_heads > 65535 ||
        (int64_t) out.heads * (int64_t) out.head_dim > INT_MAX ||
        (int64_t) out.kv_heads * (int64_t) out.head_dim > INT_MAX ||
        out.hidden < 512 || out.hidden > 3072 || (out.hidden % 512) != 0 ||
        (int64_t) out.taps.size() * (int64_t) out.hidden > INT_MAX ||
        out.inter <= 0 || out.inter > INT_MAX / 2 || (out.inter % 512) != 0 ||
        out.conv_group <= 0 || (out.hidden % out.conv_group) != 0 ||
        out.window < 1 || out.window > 2048 ||
        out.conv_kernel != 2 || out.block_size != 8 || out.top_k != 16 || out.rank != 256 ||
        out.vocab <= 0 || out.vocab > INT_MAX ||
        out.mask_token < 0 || out.mask_token >= out.vocab) {
        err = "dflash2: unsupported GGUF geometry (check hidden, layers<=8, heads, conv, block, window, selector, mask_token)";
        return false;
    }
    const int conv_stride = 4 * (out.hidden / out.conv_group);
    if (conv_stride <= 0 || (conv_stride % 16) != 0) {
        err = "dflash2: unsupported GGUF conv_stride (must be a positive multiple of 16)";
        return false;
    }

    const uint64_t file_sz = gf.file_size();
    const uint64_t data_st = gf.data_start();
    if (data_st > file_sz) {
        err = "dflash2: GGUF data_start exceeds file size";
        return false;
    }
    const uint64_t avail = file_sz - data_st;
    const uint64_t align = gf.alignment();

    auto tensor_nbytes = [&](uint32_t ggml_type, int64_t rows, int64_t cols, uint64_t& bytes) -> bool {
        if (rows <= 0 || cols <= 0) return false;
        const uint64_t ur = (uint64_t) rows;
        const uint64_t uc = (uint64_t) cols;
        if (ggml_type == 0) {  // F32
            if (uc > UINT64_MAX / 4u || ur > UINT64_MAX / (uc * 4u)) return false;
            bytes = ur * (uc * 4u);
            return true;
        }
        if (ggml_type == 1 || ggml_type == 30) {  // F16/BF16
            if (uc > UINT64_MAX / 2u || ur > UINT64_MAX / (uc * 2u)) return false;
            bytes = ur * (uc * 2u);
            return true;
        }
        const size_t rb = strata::quant::row_bytes((int) ggml_type, cols);
        if (rb == 0 || ur > UINT64_MAX / (uint64_t) rb) return false;
        bytes = ur * (uint64_t) rb;
        return true;
    };

    auto add_tensor = [&](const std::string& df2_name, const std::string& gguf_name,
                          int rows, int cols, bool is_matrix, bool is_codebook) -> bool {
        if (rows <= 0 || cols <= 0) {
            err = "dflash2: invalid expected tensor dimensions for '" + gguf_name + "'";
            return false;
        }
        const strata::TensorInfo* ti = gf.find(gguf_name);
        if (ti == nullptr) {
            err = "dflash2: GGUF missing required tensor '" + gguf_name + "'";
            return false;
        }
        if (is_matrix || is_codebook) {
            if (ti->shape.size() != 2 || ti->shape[0] != (uint64_t) cols || ti->shape[1] != (uint64_t) rows) {
                err = "dflash2: GGUF tensor '" + gguf_name + "' has unexpected shape";
                return false;
            }
            const bool is_float = (ti->type == 0 || ti->type == 1 || ti->type == 30);
            const bool can_dq = strata::quant::can_dequant(static_cast<strata::quant::Type>(ti->type));
            if (!is_float && !can_dq) {
                err = "dflash2: GGUF tensor '" + gguf_name + "' has unsupported quant type " +
                      std::string(strata::gguf_type_name(ti->type));
                return false;
            }
            if (is_matrix && ((cols % 512) != 0 || (rows % 16) != 0)) {
                err = "dflash2: GGUF matrix '" + gguf_name + "' dimensions incompatible with 512x16 tiles";
                return false;
            }
            if (is_codebook && !is_float && (cols % 32) != 0) {
                err = "dflash2: GGUF quantized codebook '" + gguf_name + "' cols must be a multiple of 32";
                return false;
            }
        } else {
            const uint64_t want_ne = (uint64_t) rows * (uint64_t) cols;
            bool shape_ok = false;
            if (ti->shape.size() == 1 && ti->shape[0] == want_ne) {
                shape_ok = true;
            } else if (ti->shape.size() == 2 && ti->shape[0] == (uint64_t) cols && ti->shape[1] == (uint64_t) rows) {
                shape_ok = true;
            } else if (rows == 4 && ti->shape.size() == 3 &&
                       ti->shape[0] == (uint64_t) cols && ti->shape[1] == 2u && ti->shape[2] == 2u) {
                // Unsloth DFlash GGUF stores conv base_kernel as 3D [hidden, 2, 2] (= 4 * hidden floats).
                shape_ok = true;
            }
            if (!shape_ok) {
                err = "dflash2: GGUF vector '" + gguf_name + "' has unexpected shape";
                return false;
            }
            if (ti->type != 0 && ti->type != 1 && ti->type != 30) {
                err = "dflash2: GGUF vector '" + gguf_name + "' must be F32/F16/BF16, got " +
                      std::string(strata::gguf_type_name(ti->type));
                return false;
            }
        }
        uint64_t nb = 0;
        if (!tensor_nbytes(ti->type, rows, cols, nb)) {
            err = "dflash2: GGUF cannot compute byte size for '" + gguf_name + "'";
            return false;
        }
        if (align > 1 && (ti->offset % align) != 0) {
            err = "dflash2: GGUF tensor '" + gguf_name + "' offset is misaligned";
            return false;
        }
        if (ti->offset > avail || nb > avail - ti->offset) {
            err = "dflash2: GGUF tensor '" + gguf_name + "' extends past end of file";
            return false;
        }
        Dflash2GgufTensor dt;
        dt.df2_name = df2_name;
        dt.gguf_name = gguf_name;
        dt.gguf_type = ti->type;
        dt.rows = rows;
        dt.cols = cols;
        dt.is_matrix = is_matrix;
        dt.is_codebook = is_codebook;
        dt.file_off = data_st + ti->offset;
        dt.file_bytes = nb;
        out.tensors.push_back(std::move(dt));
        return true;
    };

    const int N = out.hidden;
    const int HD = out.head_dim;
    const int NH = out.heads;
    const int NKV = out.kv_heads;
    const int I = out.inter;

    if (!add_tensor("fc.weight", "fc.weight", N, (int) out.taps.size() * N, true, false) ||
        !add_tensor("hidden_norm.weight", "enc.output_norm.weight", 1, N, false, false) ||
        !add_tensor("norm.weight", "output_norm.weight", 1, N, false, false)) {
        return false;
    }

    for (int l = 0; l < out.layers; ++l) {
        const std::string dp = "layers." + std::to_string(l) + ".";
        const std::string gp = "blk." + std::to_string(l) + ".";
        if (!add_tensor(dp + "attention_conv.kernel_projection.weight", gp + "attn_conv_proj.weight", conv_stride, N, true, false) ||
            !add_tensor(dp + "attention_conv.base_kernel", gp + "attn_conv_base", 4, N, false, false) ||
            !add_tensor(dp + "mlp_conv.kernel_projection.weight", gp + "ffn_conv_proj.weight", conv_stride, N, true, false) ||
            !add_tensor(dp + "mlp_conv.base_kernel", gp + "ffn_conv_base", 4, N, false, false) ||
            !add_tensor(dp + "input_layernorm.weight", gp + "attn_norm.weight", 1, N, false, false) ||
            !add_tensor(dp + "post_attention_layernorm.weight", gp + "ffn_norm.weight", 1, N, false, false) ||
            !add_tensor(dp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight", 1, HD, false, false) ||
            !add_tensor(dp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight", 1, HD, false, false) ||
            !add_tensor(dp + "self_attn.q_proj.weight", gp + "attn_q.weight", NH * HD, N, true, false) ||
            !add_tensor(dp + "self_attn.k_proj.weight", gp + "attn_k.weight", NKV * HD, N, true, false) ||
            !add_tensor(dp + "self_attn.v_proj.weight", gp + "attn_v.weight", NKV * HD, N, true, false) ||
            !add_tensor(dp + "self_attn.o_proj.weight", gp + "attn_output.weight", N, NH * HD, true, false) ||
            !add_tensor(dp + "mlp.gate_proj.weight", gp + "ffn_gate.weight", I, N, true, false) ||
            !add_tensor(dp + "mlp.up_proj.weight", gp + "ffn_up.weight", I, N, true, false) ||
            !add_tensor(dp + "mlp.down_proj.weight", gp + "ffn_down.weight", N, I, true, false)) {
            return false;
        }
    }

    if (!add_tensor("candidate_selector.hidden_projection.weight", "selector_hidden.weight", out.rank, N, true, false) ||
        !add_tensor("candidate_selector.predecessor_codebook", "selector_predecessor.weight", (int) out.vocab, out.rank, false, true) ||
        !add_tensor("candidate_selector.successor_codebook", "selector_successor.weight", (int) out.vocab, out.rank, false, true)) {
        return false;
    }

    return true;
}

}  // namespace strata::core
