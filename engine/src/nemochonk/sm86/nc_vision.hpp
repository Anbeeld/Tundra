// Adapt the original BF16 Pixtral tensors to NCX's in-memory Vision reader.
#pragma once
#include "nc_safetensors.hpp"
#include "../ncx/ncx_pack.hpp"
#include "../ncx/ncx_vision.hpp"

namespace strata::nemochonk {
inline bool load_nano_vision(const SafetensorsDir& st, NcxVision& encoder, bool gpu, std::string& err) {
    ncx::Pack pk;
    auto add = [&](const std::string& name, std::vector<int64_t> dims) {
        const auto* src = st.find(name);
        if (!src || src->shape != dims || src->dtype != "BF16") {
            err = "Missing or incompatible BF16 Pixtral tensor: " + name;
            return false;
        }
        ncx::Tensor t;
        t.name = name;
        t.shape = std::move(dims);
        const bool norm = t.shape.size() == 1;
        t.code = norm ? ncx::C_F32 : ncx::C_BF16;
        t.fmt = norm ? "F32" : "BF16";
        t.bytes = t.numel() * (norm ? 4 : 2);
        t.synth_idx = (int)pk.synth_bufs.size();
        pk.synth_bufs.emplace_back(t.bytes);
        auto* dst = pk.synth_bufs.back().data();
        if (norm) {
            std::vector<float> values;
            if (!st.read_as_f32(name, values, t.numel(), err)) return false;
            std::memcpy(dst, values.data(), t.bytes);
        } else if (!st.read_bf16(name, dst, t.numel(), err)) return false;
        pk.index[name] = (int)pk.tensors.size();
        pk.tensors.push_back(std::move(t));
        return true;
    };
    if (!add("vision_encoder.patch_conv.weight", {2048,3,14,14}) ||
        !add("vision_encoder.ln_pre.weight", {2048}) ||
        !add("pre_mm_projector_norm.weight", {2048}) ||
        !add("patch_merger.merging_layer.weight", {2048,8192}) ||
        !add("vision_language_adapter.w_in.weight", {3072,2048}) ||
        !add("vision_language_adapter.w_out.weight", {3072,3072})) return false;
    for (int i = 0; i < 30; ++i) {
        const auto p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        if (!add(p+"attention_norm.weight", {2048}) || !add(p+"ffn_norm.weight", {2048}) ||
            !add(p+"feed_forward.w1.weight", {6144,2048}) ||
            !add(p+"feed_forward.w2.weight", {2048,6144}) ||
            !add(p+"feed_forward.w3.weight", {6144,2048})) return false;
        for (const auto* key : {"wq","wk","wv","wo"})
            if (!add(p+"attention."+key+".weight", {2048,2048})) return false;
    }
    return encoder.load_weights(pk, gpu, err);
}
} // namespace strata::nemochonk
