// MIT License
// Copyright (c) 2026 alesha-pro
// CPU-only loader checks against the public sidecars. No model generation.
#include "ink_manifest.h"
#include "ink_vision.h"
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: test_sidecars projector.gguf dspark.gguf\n";
        return 2;
    }
    ink2::VisionShardInfo vi;
    std::vector<uint8_t> section;
    std::string err;
    if (!ink2::ink_mmproj(argv[1], vi, nullptr, err) ||
        !ink2::ink_mmproj(argv[1], vi, &section, err)) {
        std::cerr << err << '\n';
        return 3;
    }
    if (vi.T.size() != 422 || vi.sec1_len != section.size()) return 4;
    if (ink2::ink_mmproj(argv[2], vi, nullptr, err)) return 5;
    // Validate every public DSpark shape in loader order without dequantizing
    // any matrix. Only the four mix vectors have their payload read here.
    strata::GgufFile f(argv[2]);
    section.resize(1u << 30);
    std::unordered_map<std::string, ink2::TInfo> dir;
    size_t need = 0;
    float expected[16] = {};
    for (const auto& t : f.tensors()) {
        auto name = strata::core::ink_dspark_plain_from_gguf(t.name);
        auto& v = dir["dspark." + name];
        v.name = "dspark." + name;
        v.shape.assign(t.shape.rbegin(), t.shape.rend());
        v.fmt = v.shape.size() == 1 || name == "mask_embed" ? 101 : 102;
        v.bytes = v.fmt == 101 ? 4 : 2;
        for (uint64_t d : t.shape) {
            if (!d || d > section.size() / v.bytes) return 6;
            v.bytes *= d;
        }
        v.off = need;
        if (v.bytes > section.size() - need) return 7;
        if (name.find("mix.weight") != std::string::npos) {
            if (t.type != 0 || v.bytes != 16 ||
                f.data_start() > f.file_size() || t.offset > f.file_size() - f.data_start() ||
                v.bytes > f.file_size() - f.data_start() - t.offset) return 8;
            int row = name == "markov_ctx_mix.weight" ? 3 : name.at(4) - '0';
            if (row < 0 || row > 3) return 9;
            std::memcpy(expected + 4 * row, f.tensor_data(t), 16);
            std::memcpy(section.data() + need, f.tensor_data(t), 16);
        }
        need += v.bytes;
    }
    section.resize(need);
    auto& head = dir.at("dspark.markov_w2.weight");
    head.shape[0]--;
    if (ink2::gguf_detail::ink_import_prefold(dir, section)) return 10;
    head.shape[0]++;
    const size_t off = head.off;
    head.off = section.size();
    if (ink2::gguf_detail::ink_import_prefold(dir, section)) return 11;
    head.off = off;
    if (!ink2::gguf_detail::ink_import_prefold(dir, section)) return 12;
    const auto& mix = dir.at("dspark.fuse_weight");
    if (mix.bytes != sizeof(expected) || mix.off % 64 ||
        std::memcmp(section.data() + mix.off, expected, sizeof(expected))) return 13;
    if (dir.at("dspark.markov_head.hidden_out.weight").off != off) return 14;
    std::cout << "422 projector tensors, DSpark mix, aliases and malformed input checks passed\n";
}
