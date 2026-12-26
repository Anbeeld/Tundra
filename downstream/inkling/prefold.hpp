// MIT License
// Copyright (c) 2026 alesha-pro
// Mainline DSpark layout as in maya-inkling-mini 262540e4, ik2_draft.cu.
#pragma once

inline bool allow_prefold = false;
#include "dense_planar_load.hpp"

// Use the existing tensor directory after validating the new layout.
// Keep the original GGUF unchanged. All vector weights are already F32.
template<class Map>
bool ink_import_prefold(Map& dir, std::vector<uint8_t>& arena) {
    using Shape = std::vector<int64_t>;
    using Info = typename Map::mapped_type;
    auto valid = [&](const std::string& name, const Shape& shape, int fmt = 101) {
        auto it = dir.find("dspark." + name);
        if (it == dir.end()) return false;
        const auto& t = it->second;
        size_t bytes = fmt == 101 ? 4 : 2;
        for (auto n : shape) bytes *= n;
        return t.shape == shape && t.fmt == fmt && t.bytes == bytes &&
               t.off <= arena.size() && bytes <= arena.size() - t.off;
    };
    if (!valid("markov_w2.weight", {200058,256}, 102) || !valid("markov_w2.bias", {200058}) ||
        !valid("markov_head.markov_w1.weight", {200058,256}, 102) ||
        !valid("markov_head.rnn_proj.weight", {768,5120}, 102) || !valid("markov_head.rnn_proj.bias", {768}) ||
        !valid("mask_embed", {7,2304}) || !valid("norm.weight", {2304})) return false;
    float mix[16];
    for (int i = 0; i < 4; ++i) {
        const std::string n = i == 3 ? "markov_ctx_" : "blk." + std::to_string(i) + ".ctx_";
        if (!valid(n + "mix.weight", {4}) || !valid(n + "norm.weight", {2304})) return false;
        std::memcpy(mix + 4*i, arena.data() + dir.at("dspark." + n + "mix.weight").off, 16);
        if (i == 3) break;
        const auto p = "layers." + std::to_string(i) + ".";
        const auto a = p + "self_attn.";
        for (const char* key : {"q_norm", "k_norm", "k_norm_ctx"})
            if (!valid(a + key + ".weight", {128})) return false;
        for (const char* key : {"k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"})
            if (!valid(a + key + ".weight", {1024,2304}, 102)) return false;
        if (!valid(a + "q_proj.weight", {3072,2304}, 102) || !valid(a + "o_proj.weight", {2304,3072}, 102) ||
            !valid(p + "input_layernorm.weight", {2304}) || !valid(p + "post_attention_layernorm.weight", {2304}) ||
            !valid(p + "mlp.gate_proj.weight", {9216,2304}, 102) ||
            !valid(p + "mlp.up_proj.weight", {9216,2304}, 102) ||
            !valid(p + "mlp.down_proj.weight", {2304,9216}, 102)) return false;
    }
    auto alias = [&](const std::string& from, const std::string& to) {
        auto t = dir.at("dspark." + from);
        t.name = "dspark." + to;
        dir[t.name] = t;
    };
    for (int i = 0; i < 3; ++i)
        alias("blk." + std::to_string(i) + ".ctx_norm.weight", "layers." + std::to_string(i) + ".dflare_norm.weight");
    alias("markov_ctx_norm.weight", "markov_head.dflare_norm.weight");
    alias("markov_w2.weight", "markov_head.hidden_out.weight");
    alias("markov_w2.bias", "markov_head.hidden_out.bias");
    Info f{};
    f.name = "dspark.fuse_weight";
    f.shape = {4,4};
    f.fmt = 101;
    f.off = (arena.size() + 63) & ~size_t(63);
    f.bytes = sizeof(mix);
    arena.resize(f.off + f.bytes);
    std::memcpy(arena.data() + f.off, mix, sizeof(mix));
    dir[f.name] = f;
    return true;
}
