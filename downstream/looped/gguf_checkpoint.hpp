// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/plugins/gguf_module_manifest.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace ampere::looped {
// The CUDA loader consumes safetensors plus a JSON sidecar. Keep the tensor
// names and payload bytes unchanged; GGUF lists the fastest dimension first.
// Conversion is on attachment only, never on the token path.
class Checkpoint {
    std::filesystem::path dir_;
public:
    Checkpoint() {
        namespace fs = std::filesystem;
        std::random_device rnd;
        const auto dir = fs::temp_directory_path() /
            ("shuntmod-loop-" + std::to_string(rnd()) + "-" + std::to_string(rnd()));
        if (!fs::create_directory(dir)) throw std::runtime_error("loop scratch directory already exists");
        dir_ = dir;
    }
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;
    ~Checkpoint() {
        std::error_code ec;
        std::filesystem::remove(dir_ / "loop.safetensors", ec);
        std::filesystem::remove(dir_ / "loop.json", ec);
        std::filesystem::remove(dir_, ec);
    }
    std::string unpack(const std::string& path, const shuntmod::plugins::ModuleManifest& m, int passes) {
        using namespace shuntmod::plugins;
        namespace fs = std::filesystem;
        fs::permissions(dir_, fs::perms::owner_all, fs::perm_options::replace);
        std::ifstream in(path, std::ios::binary);
        std::ostringstream header;
        header << '{';
        std::uint64_t offset = 0;
        const auto hc = std::uint64_t(m.hidden_dim) * 4;
        std::uint64_t rank = 0;
        for (const auto& t : m.tensors) {
            const char* dtype = t.type == kTensorF32 ? "F32" : t.type == kTensorF16 ? "F16" :
                                t.type == kTensorBF16 ? "BF16" : nullptr;
            if (!dtype || !t.byte_size || t.name.empty() || t.name == "__metadata__" ||
                t.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != std::string::npos ||
                t.byte_size > (2ull << 30) - offset)
                throw std::invalid_argument("unsupported loop tensor: " + t.name);
            // The native workspace adds pass conditioning elementwise to
            // these vectors. Validate before it indexes the host arrays.
            const auto& name = t.name;
            if (name.ends_with(".gamma") || name.ends_with(".delta_kappa") || name.ends_with("_base")) {
                if (t.element_count() != hc) throw std::invalid_argument("wrong loop gate width: " + name);
            }
            if (name.ends_with("_pass") || name.ends_with("_rem")) {
                if (t.n_dims != 2 || t.dims[0] != hc || !t.dims[1])
                    throw std::invalid_argument("wrong loop conditioning shape: " + name);
            }
            if (name.ends_with(".mix_a")) {
                if (t.n_dims != 2 || t.dims[1] > 128 || (rank && rank != t.dims[1]))
                    throw std::invalid_argument("wrong mixer rank: " + name);
                rank = t.dims[1]; // native scratch and GEMMs share a single mixer rank
            }
            if (offset) header << ',';
            header << '"' << name << R"(":{"dtype":")" << dtype << R"(","shape":[)";
            for (auto d = t.n_dims; d > 0; --d) {
                if (d != t.n_dims) header << ',';
                header << t.dims[d - 1];
            }
            header << R"(],"data_offsets":[)" << offset << ',' << offset + t.byte_size << "]}";
            offset += t.byte_size;
        }
        header << '}';
        auto json = header.str();
        json.resize((json.size() + 7) & ~std::size_t(7), ' ');
        std::uint64_t n = json.size();
        const auto file = dir_ / "loop.safetensors";
        std::ofstream out(file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&n), sizeof(n));
        out.write(json.data(), std::streamsize(n));
        std::array<char, 65536> buffer;
        for (const auto& t : m.tensors) {
            in.seekg(std::streamoff(m.data_offset + t.offset));
            for (auto left = t.byte_size; left;) {
                const auto count = std::min<std::uint64_t>(left, buffer.size());
                if (!in.read(buffer.data(), count) || !out.write(buffer.data(), count))
                    throw std::runtime_error("loop tensor I/O failed: " + t.name);
                left -= count;
            }
        }
        out.close();
        std::ofstream config(dir_ / "loop.json");
        config << R"({"core_start":)" << m.loop_core_begin << R"(,"core_end":)" << m.loop_core_end
               << R"(,"t_max":)" << passes << '}';
        config.close();
        if (!out || !config) throw std::runtime_error("failed to stage native loop checkpoint");
        return file.string();
    }
};
} // namespace ampere::looped
