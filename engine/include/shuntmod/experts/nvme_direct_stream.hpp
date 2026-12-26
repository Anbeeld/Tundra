// SPDX-License-Identifier: MIT
#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>
#include <memory>
#include <string>

namespace shuntmod::experts {

// Read-only byte ranges shared by expert blobs, PLE and Engram tables.
// The CPU pointer owns a lease on its staging page (or the mapping).
// Release a lease before requesting more than two simultaneous direct reads.
class NvmeDirectStream {
public:
    NvmeDirectStream(const std::string& path, std::size_t max_read, bool direct = true);
    std::uint64_t size() const noexcept;
    bool direct() const noexcept;
    std::uint64_t direct_reads() const noexcept;
    std::shared_ptr<const std::uint8_t> read(std::uint64_t offset, std::size_t bytes) const;
    void upload_async(std::uint64_t offset, std::size_t bytes, void* dst, cudaStream_t stream) const;
    void rows_async(std::uint64_t base, std::uint64_t rows, std::size_t row_bytes,
                    const std::uint64_t* ids, std::size_t count, void* dst, cudaStream_t stream) const;

private:
    struct State;
    std::shared_ptr<State> p_;
};

} // namespace shuntmod::experts
