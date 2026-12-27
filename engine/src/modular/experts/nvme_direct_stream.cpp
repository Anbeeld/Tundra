// SPDX-License-Identifier: MIT
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "shuntmod/experts/nvme_direct_stream.hpp"
#include "shuntmod/experts/vram_hot_cache.cuh"
#include <atomic>
#include <cerrno>
#include "shuntmod/experts/device_guard.hpp"
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace shuntmod::experts {
namespace {
constexpr std::size_t page = 4096;
constexpr std::size_t mask = page - 1;
constexpr int kStageSlots = 8;
[[noreturn]] void fail() { throw std::runtime_error("expert table I/O failed"); }

struct Stage {
    int device = -1;
    void* allocation = nullptr;
    uint8_t* data = nullptr;
    cudaEvent_t consumed = nullptr;
    bool busy = false;
#ifdef _WIN32
    HANDLE completion = nullptr;
#endif
    void setup(std::size_t capacity) {
        detail::check(cudaGetDevice(&device));
        detail::check(cudaHostAlloc(&allocation, capacity + mask, cudaHostAllocPortable));
        data = reinterpret_cast<uint8_t*>((uintptr_t(allocation) + mask) & ~mask);
        detail::check(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
#ifdef _WIN32
        completion = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!completion) fail();
#endif
    }
    ~Stage() {
        detail::DeviceGuard guard(device);
        if (consumed) {
            cudaEventSynchronize(consumed);
            cudaEventDestroy(consumed);
        }
        if (allocation) cudaFreeHost(allocation);
#ifdef _WIN32
        if (completion) CloseHandle(completion);
#endif
    }
};
} // namespace

struct NvmeDirectStream::State : std::enable_shared_from_this<State> {
    uint64_t length = 0;
    std::size_t limit = 0;
    const uint8_t* mapping = nullptr;
    bool unbuffered = false;
    std::atomic<uint64_t> reads{0};
    std::mutex mutex;
    Stage stages[kStageSlots];
    int next = 0;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE, map_handle = nullptr;
#else
    int file = -1;
#endif

    void open(const std::string& path, std::size_t max_read, bool direct) {
        // One request, including the two rounded edges, must fit one OS read.
        if (!max_read || max_read > (1u << 30)) throw std::invalid_argument("invalid staging capacity");
        limit = max_read;
#ifdef _WIN32
        if (direct)
            file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        unbuffered = file != INVALID_HANDLE_VALUE;
        if (!unbuffered)
            file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER size;
        if (file == INVALID_HANDLE_VALUE || !GetFileSizeEx(file, &size) || size.QuadPart <= 0) fail();
        length = size.QuadPart;
        if (!unbuffered) {
            map_handle = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!map_handle) fail();
            mapping = static_cast<const uint8_t*>(MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0));
            if (!mapping) fail();
        }
#else
#ifdef O_DIRECT
        if (direct) file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
#else
        (void)direct;
#endif
        unbuffered = file >= 0;
        if (!unbuffered) file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (file < 0 || fstat(file, &st) || st.st_size <= 0 || !S_ISREG(st.st_mode)) fail();
        length = st.st_size;
        if (!unbuffered) {
            auto* map = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, file, 0);
            if (map == MAP_FAILED) fail();
            mapping = static_cast<const uint8_t*>(map);
        }
#endif
    }
    ~State() {
#ifdef _WIN32
        if (mapping) UnmapViewOfFile(mapping);
        if (map_handle) CloseHandle(map_handle);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
        if (mapping) munmap(const_cast<uint8_t*>(mapping), length);
        if (file >= 0) ::close(file);
#endif
    }
    void bounds(uint64_t offset, std::size_t n) const {
        if (!n || n > limit || offset > length || n > length - offset)
            throw std::out_of_range("expert table byte range");
    }
    std::shared_ptr<Stage> acquire() {
        std::unique_lock lock(mutex);
        Stage* s = nullptr;
        for (int i = 0; i < kStageSlots; ++i) {
            auto& candidate = stages[next];
            next = (next + 1) % kStageSlots;
            if (!candidate.busy) { s = &candidate; break; }
        }
        if (!s) {
            // A single caller may own all leases. Never wait on itself.
            lock.unlock();
            auto extra = std::make_shared<Stage>();
            extra->setup((limit + 2 * mask) & ~mask);
            return extra;
        }
        s->busy = true;
        lock.unlock();
        std::shared_ptr<Stage> lease(s, [self = shared_from_this()](Stage* slot) {
            {
                std::lock_guard guard(self->mutex);
                slot->busy = false;
            }
        });
        if (!s->allocation) s->setup((limit + 2 * mask) & ~mask);
        detail::check(cudaEventSynchronize(s->consumed));
        return lease;
    }
    const uint8_t* fill(Stage& s, uint64_t offset, std::size_t n) {
        if (mapping) {
            std::memcpy(s.data, mapping + offset, n);
            return s.data;
        }
        const auto skip = std::size_t(offset & mask);
        const auto begin = offset - skip;
        const auto bytes = (n + skip + mask) & ~mask;
#ifdef _WIN32
        OVERLAPPED ov{};
        ov.Offset = DWORD(begin);
        ov.OffsetHigh = DWORD(begin >> 32);
        ov.hEvent = s.completion;
        DWORD got = 0;
        if (!ReadFile(file, s.data, DWORD(bytes), nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) fail();
        if (!GetOverlappedResult(file, &ov, &got, TRUE) || got < n + skip) fail();
#else
        std::size_t done = 0;
        while (done < n + skip) {
            const auto got = pread(file, s.data + done, bytes - done, off_t(begin + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) fail();
            done += std::size_t(got);
        }
#endif
        ++reads;
        return s.data + skip;
    }
};

NvmeDirectStream::NvmeDirectStream(const std::string& path, std::size_t max_read, bool direct)
    : p_(std::make_shared<State>()) { p_->open(path, max_read, direct); }
uint64_t NvmeDirectStream::size() const noexcept { return p_->length; }
bool NvmeDirectStream::direct() const noexcept { return p_->unbuffered; }
uint64_t NvmeDirectStream::direct_reads() const noexcept { return p_->reads.load(); }

std::shared_ptr<const uint8_t> NvmeDirectStream::read(uint64_t offset, std::size_t n) const {
    p_->bounds(offset, n);
    if (p_->mapping) return {p_, p_->mapping + offset};
    auto stage = p_->acquire();
    return {stage, p_->fill(*stage, offset, n)};
}

void NvmeDirectStream::upload_async(uint64_t offset, std::size_t n, void* dst, cudaStream_t stream) const {
    p_->bounds(offset, n);
    auto stage = p_->acquire();
    const auto* src = p_->fill(*stage, offset, n);
    detail::check(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream));
    auto status = cudaEventRecord(stage->consumed, stream);
    if (status != cudaSuccess) cudaStreamSynchronize(stream);
    detail::check(status);
}

void NvmeDirectStream::rows_async(uint64_t base, uint64_t rows, std::size_t width,
                                  const uint64_t* ids, std::size_t count, void* dst, cudaStream_t stream) const {
    if (!width || width > p_->limit || base > size() || rows > (size() - base) / width ||
        count > SIZE_MAX / width || (count && (!ids || !dst))) throw std::invalid_argument("invalid table");
    for (std::size_t i = 0; i < count; ++i)
        if (ids[i] >= rows) throw std::out_of_range("invalid table row");
    for (std::size_t i = 0; i < count; ++i)
        upload_async(base + ids[i] * width, width, static_cast<uint8_t*>(dst) + i * width, stream);
}

} // namespace shuntmod::experts
