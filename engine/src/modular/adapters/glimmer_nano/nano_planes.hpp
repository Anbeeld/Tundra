// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/experts/nvme_direct_stream.hpp"
#include <map>
#include <vector>

namespace shuntmod::adapters::detail {
struct NanoPlanes {
    bool direct = false;
    std::map<std::string,std::unique_ptr<experts::NvmeDirectStream>> files;
    std::shared_ptr<const uint8_t> read(const std::string& path, uint64_t offset, std::size_t bytes) {
        auto& file = files[path];
        if (!file) file = std::make_unique<experts::NvmeDirectStream>(path, 2u<<20, direct);
        auto data = file->read(offset, bytes);
        if (!file->direct()) return data;
        // NcEngine retains all four planes per expert until teardown. Never
        // pin a lease from the bounded direct-I/O staging ring that long.
        auto copy = std::make_shared<std::vector<uint8_t>>(data.get(), data.get() + bytes);
        return {copy, copy->data()};
    }
};
} // namespace shuntmod::adapters::detail
