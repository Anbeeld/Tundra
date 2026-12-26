// SPDX-License-Identifier: MIT
#define SHUNTMOD_EXPERT_KERNELS
#include "shuntmod/experts/ram_cpu_lane.hpp"
#include "strata/platform/aux_cpus.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#define SM_X86_SIMD
#include <immintrin.h>
#endif

namespace shuntmod::experts {
namespace {
using namespace detail;

template<class F>
auto dispatch(Quant type, F fn) {
    switch (type) {
#define CASE(Q) case Quant::Q: return fn.template operator()<Quant::Q>()
    CASE(Q8_0); CASE(Q3_K); CASE(Q4_K); CASE(Q5_K); CASE(Q6_K);
    CASE(IQ3_XXS); CASE(IQ3_S); CASE(IQ4_XS);
#undef CASE
    default: throw std::invalid_argument("unknown expert quantization");
    }
}

using Dot = int (*)(const int8_t*, const int8_t*);
int scalar(const int8_t* a, const int8_t* b) {
    int sum = 0;
    for (int i = 0; i < 16; ++i) sum += int(a[i]) * int(b[i]);
    return sum;
}

#ifdef SM_X86_SIMD
// Sign-extend both operands first: even (-128)*(-128) in adjacent lanes
// must not saturate a 16-bit intermediate.
__attribute__((target("avx2"))) inline __m256i widen(const int8_t* p) {
    return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}
__attribute__((target("avx2"))) inline int reduce(__m256i sums) {
    auto v = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_srli_si128(v, 4)));
}
__attribute__((target("avx2"))) int avx2(const int8_t* a, const int8_t* b) {
    return reduce(_mm256_madd_epi16(widen(a), widen(b)));
}
__attribute__((target("avx2,avx512vl,avx512vnni"))) int vnni(const int8_t* a, const int8_t* b) {
    return reduce(_mm256_dpwssd_epi32(_mm256_setzero_si256(), widen(a), widen(b)));
}
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
__attribute__((target("avx2,avxvnni"))) int avx_vnni(const int8_t* a, const int8_t* b) {
    return reduce(_mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), widen(a), widen(b)));
}
#endif
#endif

template<Quant T>
float row_dot(const uint8_t* row, const Act32* x, int cols, Dot dot) {
    alignas(64) float lane[32]{};
    for (int group = 0; group < cols / 16; ++group) {
        const auto* b = block<T>(row, group);
        const int h = group & (T == Quant::Q8_0 ? 1 : 15);
        const auto& act = x[group >> 1];
        const auto* a = act.q + 16 * (group & 1);
        const auto coeff = affine<T>(b, h);
        int sum = 0;
        alignas(16) int8_t q[16];
        for (int i = 0; i < 16; ++i) {
            q[i] = int8_t(code<T>(b, h, i));
            if constexpr (T == Quant::Q4_K || T == Quant::Q5_K) sum += a[i];
        }
        lane[group & 31] += (coeff.scale * dot(q, a) - coeff.minimum * sum) * act.scale;
    }
    // Same summation tree as the device warp, including rows >512 wide.
    for (int offset = 16; offset; offset >>= 1)
        for (int i = 0; i < offset; ++i) lane[i] += lane[i + offset];
    return lane[0];
}

std::vector<int> cores() {
    std::vector<int> result;
#ifdef __linux__
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof mask, &mask) == 0) {
        std::vector<int> allowed;
        for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &mask)) allowed.push_back(i);
        std::set<std::pair<long, long>> used;
        for (auto cpu : strata::aux_cpus::read_topology(allowed))
            if (cpu.core < 0 || used.emplace(cpu.pkg, cpu.core).second) result.push_back(cpu.cpu);
    }
#endif
    if (result.empty()) result.resize(std::max(1u, std::thread::hardware_concurrency()), -1);
    return result;
}
} // namespace

std::size_t Projection::row_bytes() const {
    const int elems = type == Quant::Q8_0 ? 32 : 256;
    if (cols <= 0 || cols % elems || rows <= 0) throw std::invalid_argument("invalid expert matrix shape");
    return dispatch(type, [&]<Quant T>() { return std::size_t(cols / elems) * block_size<T>; });
}
std::size_t Projection::end() const {
    const auto stride = row_bytes();
    if (std::size_t(rows) > (SIZE_MAX - offset) / stride) throw std::overflow_error("expert matrix size");
    return offset + stride * rows;
}

std::size_t SwiGLU::end() const {
    if (up.cols != gate.cols || up.rows != gate.rows || down.cols != gate.rows)
        throw std::invalid_argument("incompatible gated expert planes");
    return std::max({gate.end(), up.end(), down.end()});
}

struct RamCpuLane::Pool {
    std::vector<std::thread> workers;
    std::mutex submit, mutex;
    std::mutex gated;
    std::vector<float> gate, up;
    std::vector<Act32> hidden;
    std::condition_variable wake, done;
    uint64_t epoch = 0;
    bool stop = false;
    std::size_t remaining = 0;
    const char* isa = "scalar";
    Dot dot = scalar;
    decltype(&row_dot<Quant::Q8_0>) row = nullptr;
    const uint8_t* weights = nullptr;
    const Act32* input = nullptr;
    float* output = nullptr;
    float weight = 0;
    std::size_t stride = 0;
    int cols = 0, rows = 0;
    alignas(64) std::atomic<std::size_t> cursor{0};

    void run(int cpu) {
#ifdef __linux__
        if (cpu >= 0) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpu, &mask);
            (void)sched_setaffinity(0, sizeof mask, &mask);
        }
#else
        (void)cpu;
#endif
        uint64_t seen = 0;
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait(lock, [&] { return stop || seen != epoch; });
            if (stop) return;
            seen = epoch;
            lock.unlock();
            for (;;) {
                const auto first = cursor.fetch_add(16, std::memory_order_relaxed);
                if (first >= std::size_t(rows)) break;
                const auto end = std::min(first + 16, std::size_t(rows));
                for (auto i = first; i < end; ++i)
                    output[i] += weight * row(weights + i * stride, input, cols, dot);
            }
            lock.lock();
            if (--remaining == 0) done.notify_one();
        }
    }
    ~Pool() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        wake.notify_all();
        for (auto& t : workers) t.join();
    }
};

RamCpuLane::RamCpuLane(int threads) : pool_(std::make_unique<Pool>()) {
    if (threads < 0) throw std::invalid_argument("negative CPU lane thread count");
    auto& p = *pool_;
#ifdef SM_X86_SIMD
    if (__builtin_cpu_supports("avx2")) {
        p.dot = avx2;
        p.isa = "AVX2";
        if (__builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl")) {
            p.dot = vnni;
            p.isa = "AVX512-VNNI";
        }
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
        if (__builtin_cpu_supports("avxvnni")) {
            p.dot = avx_vnni;
            p.isa = "AVX-VNNI";
        }
#endif
    }
#endif
    const auto cpus = cores();
    if (!threads) threads = int(cpus.size());
    for (int i = 0; i < threads; ++i)
        p.workers.emplace_back([&p, cpu = cpus[i % cpus.size()]] { p.run(cpu); });
}

RamCpuLane::~RamCpuLane() = default;
const char* RamCpuLane::isa() const noexcept { return pool_->isa; }

void RamCpuLane::accumulate(const uint8_t* blob, Projection op, const Act32* x, float weight, float* partial) {
    if (!blob || !x || !partial) throw std::invalid_argument("null CPU projection buffer");
    auto& p = *pool_;
    std::lock_guard submit(p.submit);
    std::unique_lock lock(p.mutex);
    p.stride = op.row_bytes();
    p.row = dispatch(op.type, []<Quant T>() { return &row_dot<T>; });
    p.weights = blob + op.offset;
    p.input = x;
    p.output = partial;
    p.cols = op.cols;
    p.rows = op.rows;
    p.weight = weight;
    p.cursor.store(0, std::memory_order_relaxed);
    p.remaining = p.workers.size();
    ++p.epoch;
    p.wake.notify_all();
    p.done.wait(lock, [&] { return p.remaining == 0; });
}

void RamCpuLane::accumulate(const uint8_t* blob, SwiGLU op, const Act32* x, float weight, float* partial) {
    op.end();
    auto& p = *pool_;
    std::lock_guard lock(p.gated);
    const int n = op.gate.rows;
    p.gate.assign(n, 0.f);
    p.up.assign(n, 0.f);
    p.hidden.resize(n / 32);
    accumulate(blob, op.gate, x, 1.f, p.gate.data());
    accumulate(blob, op.up, x, 1.f, p.up.data());
    for (int i = 0; i < n; i += 32) {
        auto& block = p.hidden[i/32];
        float peak = 0;
        for (int j = i; j < i+32; ++j) {
            const float g = p.gate[j];
            p.up[j] *= g / (1.f + std::exp(-g));
            peak = std::max(peak, std::fabs(p.up[j]));
        }
        block.scale = peak / 127.f;
        const float inv = peak > 1e-30f ? 127.f / peak : 0.f;
        for (int j = 0; j < 32; ++j) block.q[j] = int8_t(std::nearbyint(p.up[i+j] * inv));
    }
    accumulate(blob, op.down, p.hidden.data(), weight, partial);
}

} // namespace shuntmod::experts
