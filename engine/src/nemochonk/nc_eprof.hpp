#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace strata::nemochonk {
inline bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8] = {};
    uint32_t nl = 0, ne = 0;
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(&nl), 4);
    f.read(reinterpret_cast<char*>(&ne), 4);
    if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
    out.resize((size_t)n_layers * n_exp);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
    return f && f.peek() == std::ifstream::traits_type::eof();
}

inline void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
    if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
    // Only the automatic cache is writable. Never replace a text routing profile,
    // another model's dimensions, a partial file or a symbolic link.
    std::error_code ec;
    auto status = std::filesystem::symlink_status(path, ec);
    if (status.type() != std::filesystem::file_type::not_found) {
        std::vector<uint64_t> old;
        if (!std::filesystem::is_regular_file(status) || !read_eprof_file(path, n_layers, n_exp, old)) {
            std::fprintf(stderr, "[nc] refusing to replace incompatible expert profile %s\n", path.c_str());
            return;
        }
    }
    std::string tmp = path + ".tmp";
    if (std::filesystem::symlink_status(tmp, ec).type() != std::filesystem::file_type::not_found) {
        std::fprintf(stderr, "[nc] profile staging file exists or is inaccessible: %s\n", tmp.c_str());
        return;
    }
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
        uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
        f.write(magic, 8);
        f.write(reinterpret_cast<const char*>(&nl), 4);
        f.write(reinterpret_cast<const char*>(&ne), 4);
        f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
        if (!f) return;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) std::filesystem::remove(tmp, ec);
}

} // namespace strata::nemochonk
