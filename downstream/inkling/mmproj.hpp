// MIT License
// Copyright (c) 2026 alesha-pro
#pragma once

// The 23-block Inkling 2 Mini BF16 projector. Offsets below are relative
// to a packed section shared by the existing CUDA and host readers.
inline bool ink_mmproj(const std::string& path, VisionShardInfo& vi,
                       std::vector<uint8_t>* section, std::string& err) {
    try {
        strata::GgufFile file(path);
        const auto* kind = file.get("clip.vision.projector_type");
        if (!kind || kind->s != "inkling2v" || file.data_start() > file.file_size())
            throw std::runtime_error("expected Inkling 2 vision GGUF");
        const uint64_t limit = file.file_size() - file.data_start();
        vi.path = path;
        size_t size = 0;
        using Shape = std::vector<uint64_t>;
        auto add = [&](const std::string& src, const std::string& dst, Shape shape, bool bf = false) {
            const auto* t = file.find(src);
            size_t bytes = bf ? 2 : 4;
            for (auto d : shape) bytes *= d;
            if (!t || t->type != (bf ? 30u : 0u) || t->shape != shape ||
                t->offset > limit || bytes > limit - t->offset)
                throw std::runtime_error("invalid Inkling 2 projector tensor " + src);
            auto& v = vi.T["model.visual." + dst];
            v.fmt = bf ? F_BF16 : F_F32;
            v.shape.assign(shape.rbegin(), shape.rend());
            v.off = size;
            v.bytes = bytes;
            size += bytes;
            if (!section) return;
            section->resize(size);
            auto* out = section->data() + v.off;
            const auto* in = file.tensor_data(*t);
            if (src == "v.patch_embd.weight") {
                // GGUF uses planar RGB filters. Both readers flatten interleaved RGB patches.
                for (int r = 0; r < 1024; ++r)
                    for (int x = 0; x < 400; ++x)
                        for (int c = 0; c < 3; ++c)
                            std::memcpy(out + 4*(1200*r + 3*x + c), in + 4*(1200*r + 400*c + x), 4);
            } else std::memcpy(out, in, bytes);
        };
        const std::string emb = "backbone.embeddings.";
        add("v.patch_embd.weight", emb + "patch_embedding.weight", {20,20,3,1024});
        add("v.position_embd.weight", emb + "position_embedding", {1024,1024});
        add("v.class_embd", emb + "class_embedding", {1024});
        add("v.class_position_embd.weight", emb + "cls_position_embedding", {1024});
        add("v.pre_ln.weight", "backbone.ln_pre.weight", {1024});
        add("v.pre_ln.bias", "backbone.ln_pre.bias", {1024});
        add("mm.1.weight", "proj_in.weight", {4096,4096}, true);
        add("mm.2.weight", "proj_out.weight", {4096,2304}, true);
        for (int i = 0; i < 23; ++i) {
            const auto a = "v.blk." + std::to_string(i) + ".";
            const auto b = "backbone.layers." + std::to_string(i) + ".";
            for (const std::string j : {"1","2"}) {
                add(a+"ls"+j+".weight", b+"ls_"+j+".gamma", {1024});
                for (const std::string s : {".weight",".bias"})
                    add(a+"ln"+j+s, b+"ln_"+j+s, {1024});
            }
            auto linear = [&](std::string from, std::string to, uint64_t k, uint64_t n) {
                add(a+from+".weight", b+to+".weight", {k,n}, true);
                add(a+from+".bias", b+to+".bias", {n});
            };
            for (const std::string q : {"q","k","v","out"})
                linear("attn_"+q, "self_attn."+q+"_proj", 1024, 1024);
            linear("ffn_up", "mlp.c_fc", 1024, 4096);
            linear("ffn_down", "mlp.c_proj", 4096, 1024);
        }
        vi.sec1_len = size;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}
inline bool ink_read_visual(const std::string& path, VisionShardInfo& info,
                            std::vector<uint8_t>& data, std::string& err) {
    if (path.size() >= 5 && path.compare(path.size()-5, 5, ".gguf") == 0)
        return ink_mmproj(path, info, &data, err);
    strata::artifact::StrataFileReader reader;
    return reader.open(path, err) && reader.read_section(1, data, err);
}
