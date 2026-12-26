// SPDX-License-Identifier: MIT
#include "shuntmod/experts/expert_profile.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace shuntmod::experts {
namespace {
static_assert(std::endian::native == std::endian::little);

void require(bool condition) {
    if (!condition) throw std::invalid_argument("invalid expert profile or model dimensions");
}

void json_matrix(std::string_view s, int layers, int experts, std::vector<uint64_t>& prior) {
    auto skip = [&] { s.remove_prefix(std::min(s.size(), s.find_first_not_of(" \r\n\t"))); };
    auto take = [&](char c) {
        skip();
        require(!s.empty() && s.front() == c);
        s.remove_prefix(1);
    };
    take('[');
    for (int l = 0; l < layers; ++l) {
        if (l) take(',');
        take('[');
        for (int e = 0; e < experts; ++e) {
            if (e) take(',');
            skip();
            auto result = std::from_chars(s.data(), s.data() + s.size(), prior[l * experts + e]);
            require(result.ec == std::errc{} && (s.front() != '0' || result.ptr == s.data() + 1));
            s.remove_prefix(result.ptr - s.data());
        }
        take(']');
    }
    take(']');
    skip();
    require(s.empty());
}
} // namespace

ExpertProfile::ExpertProfile(int layers, int experts, const std::string& path) {
    require(layers > 0 && experts > 0 && layers <= INT_MAX / experts);
    const std::size_t n = layers * experts;
    order_.resize(n);
    std::iota(order_.begin(), order_.end(), 0);
    heat_.resize(n);
    if (path.empty()) return;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open expert profile for reading");
    const auto length = in.tellg();
    require(length > 0 && uint64_t(length) <= 64 * n + 4096);
    std::string data(static_cast<std::size_t>(length), '\0');
    in.seekg(0);
    require(bool(in.read(data.data(), length)));
    std::vector<uint64_t> prior(n);
    if (data.starts_with("STRP")) {
        uint32_t header[5];
        require(data.size() >= 24);
        std::memcpy(header, data.data() + 4, sizeof header);
        const auto [version, nl, ne, slots, ranked] = header;
        require(version == 1 && nl == uint32_t(layers) && ne == uint32_t(experts));
        require(ranked <= slots && ranked <= n && data.size() >= 24 + 4ull * ranked);
        slots_ = std::min<std::size_t>(n, slots);
        for (uint32_t i = 0; i < ranked; ++i) {
            uint16_t pair[2];
            std::memcpy(pair, data.data() + 24 + 4ull * i, 4);
            require(pair[0] < layers && pair[1] < experts);
            const int key = pair[0] * experts + pair[1];
            require(prior[key] == 0);
            prior[key] = ranked - i;
        }
    } else if (data.size() == n * 8 && data.find('\0') != std::string::npos) {
        std::memcpy(prior.data(), data.data(), data.size());
    } else if (data.find_first_not_of(" \r\n\t") == data.find('[') && data.find('[') != data.npos) {
        json_matrix(data, layers, experts, prior);
    } else {
        require(data.size() == n * 8);
        std::memcpy(prior.data(), data.data(), data.size());
    }
    std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return prior[a] > prior[b]; });
}

void ExpertProfile::observe(int key) {
    std::lock_guard lock(mutex_);
    auto& count = heat_.at(key);
    if (count != UINT64_MAX) ++count;
}

void ExpertProfile::save_recorded_heat(const std::string& path) const {
    if (path.empty()) throw std::invalid_argument("explicit heat output path required");
    std::lock_guard lock(mutex_);
    // Exclusive creation, not a path comparison followed by a truncating open.
    auto* f = std::fopen(path.c_str(), "wbx");
    if (!f) throw std::runtime_error("cannot create new expert heat file");
    const auto n = std::fwrite(heat_.data(), sizeof(uint64_t), heat_.size(), f);
    if (std::fclose(f) != 0 || n != heat_.size()) throw std::runtime_error("writing expert heat failed");
}

} // namespace shuntmod::experts
