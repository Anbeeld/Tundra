// SPDX-License-Identifier: MIT
#include "shuntmod/experts/tiered_expert_store.hpp"
#include "shuntmod/core/execution_config.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <stdexcept>

using namespace shuntmod::experts;
using shuntmod::core::ExecutionConfig;
using shuntmod::core::OffloadTier;
using detail::check;
namespace fs = std::filesystem;

namespace {
void expect(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
template<class F> void reject(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid operation accepted");
}

struct Stream {
    cudaStream_t s;
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
    void sync() { check(cudaStreamSynchronize(s)); }
};
struct Event {
    cudaEvent_t e;
    Event() { check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
    ~Event() { cudaEventDestroy(e); }
};
template<class T> struct Device {
    T* ptr;
    explicit Device(std::size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Device() { cudaFree(ptr); }
};
using Bytes = std::vector<uint8_t>;
Bytes read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    expect(bool(in), "cannot read test vector");
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
void write(const fs::path& path, const Bytes& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), data.size());
    out.close();
    expect(bool(out), "test fixture write failed");
}

void profiles(const fs::path& dir) {
    const auto out = (dir / "record.bin").string();
    ExpertProfile heat(1, 4, SM_TEST_PROFILE);
    expect(heat.ranked() == std::vector<int>({2, 0, 1, 3}), "JSON ranking");
    heat.observe(1);
    heat.observe(1);
    heat.observe(0);
    heat.save_recorded_heat(out);
    expect(ExpertProfile(1, 4, out).ranked()[0] == 1, "recording did not round-trip");
    reject([&] { heat.save_recorded_heat(out); });
    reject([&] { heat.save_recorded_heat(""); });
    reject([&] { heat.save_recorded_heat(SM_TEST_PROFILE); });
    const auto alias = dir / "alias";
    fs::create_hard_link(SM_TEST_PROFILE, alias);
    reject([&] { heat.save_recorded_heat(alias.string()); });
    reject([&] { ExpertProfile wrong_shape(4, 1, SM_TEST_PROFILE); });
    const auto binary = dir / "legacy.bin";
    write(binary, {'S','T','R','P', 1,0,0,0, 1,0,0,0, 4,0,0,0, 2,0,0,0, 2,0,0,0, 0,0,3,0, 0,0,1,0});
    ExpertProfile legacy(1, 4, binary.string());
    expect(legacy.suggested_slots() == 2 && legacy.ranked()[0] == 3 && legacy.ranked()[1] == 1, "STRP");
    fs::resize_file(binary, 31);
    reject([&] { ExpertProfile truncated(1, 4, binary.string()); });
}

void tables(const fs::path& dir, bool direct) {
    constexpr int width = 4997, base = 4091, rows = 7;
    const auto file = dir / "rows.bin";
    Bytes bytes(base + width * rows);
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i * 31 + i / 813);
    write(file, bytes);
    NvmeDirectStream reader(file.string(), width, direct);
    expect(reader.direct() == direct, "requested I/O mode unavailable");
    const uint64_t ids[] = {6, 3, 0, 4, 5, 1, 2, 3, 6};
    Bytes got(width * std::size(ids));
    Device<uint8_t> dest(got.size());
    Stream stream;
    reader.rows_async(base, rows, width, ids, std::size(ids), dest.ptr, stream.s);
    check(cudaMemcpyAsync(got.data(), dest.ptr, got.size(), cudaMemcpyDeviceToHost, stream.s));
    stream.sync();
    for (std::size_t i = 0; i < std::size(ids); ++i)
        expect(!std::memcmp(got.data() + i*width, bytes.data() + base + ids[i]*width, width), "wrong table row");
    auto tail = reader.read(bytes.size()-width, width);
    expect(!std::memcmp(tail.get(), bytes.data() + bytes.size()-width, width), "unaligned EOF read");
    reject([&] { reader.read(UINT64_MAX, 4); });
    reject([&] { reader.read(bytes.size() - 1, 2); });
    reject([&] { reader.rows_async(base, rows-1, width, ids, 1, dest.ptr, stream.s); });
    expect(reader.direct_reads() == (direct ? std::size(ids)+1 : 0), "direct reads not issued");
    std::vector<std::shared_ptr<const uint8_t>> leases;
    for (int i=0;i<12;++i) leases.push_back(reader.read(base+i,width));
    for (int i=0;i<12;++i)
        expect(!std::memcmp(leases[i].get(),bytes.data()+base+i,width),"staging lease overwritten");
    std::printf("PLE/Engram %s: byte-exact, direct reads=%llu\n", direct ? "direct" : "mapped",
                static_cast<unsigned long long>(reader.direct_reads()));
}

struct Case { Quant type; const char* name; };
void parity(const fs::path& dir, Case c) {
    const auto path = (fs::path(SM_VECTOR_DIR) / c.name).string();
    const Bytes original = read(path + ".bin");
    std::ifstream in(path + ".expected.txt");
    std::vector<double> values;
    double value, peak = 0;
    while (in >> value) {
        values.push_back(value);
        peak = std::max(peak, std::abs(value));
    }
    constexpr int rows = 37, cols = 1024;
    const Projection op{c.type, cols, rows, 13};
    const auto stride = op.row_bytes();
    expect(!original.empty() && peak > 0 && original.size() * cols == values.size() * stride, "vector size");
    std::vector<Act32> x(cols/32);
    for (int i = 0; i < cols; ++i) {
        x[i/32].scale = float((1 + (i/32)%3) / (peak * 1024));
        x[i/32].q[i%32] = int8_t((i * 43 + i/37) % 256 - 128);
    }
    Device<Act32> dx(x.size());
    check(cudaMemcpy(dx.ptr, x.data(), x.size()*sizeof(Act32), cudaMemcpyHostToDevice));
    Device<float> out(rows);
    Stream stream, dma;
    Event ready;
    Bytes file(4083, 0);
    const auto size = op.end();
    const auto group = c.type == Quant::Q8_0 ? 32 : 256;
    for (int e = 0; e < 4; ++e) {
        file.insert(file.end(), op.offset, uint8_t(e));
        for (int r = 0; r < rows; ++r) {
            const auto shift = (e+r) * (stride * group / cols);
            for (std::size_t i = 0; i < stride; ++i) file.push_back(original[(shift+i) % original.size()]);
        }
    }
    const auto path_on_disk = (dir / "experts.bin").string();
    write(path_on_disk, file);
    const Route routes[] = {{2, 0.625f}, {1, -0.375f}};
    std::vector<float> baseline(rows);
    double err = 0, referr = 0;
    for (auto tier : {OffloadTier::VRAM, OffloadTier::RAM, OffloadTier::NVMe}) {
        ExecutionConfig cfg;
        cfg.offload_tier = tier;
        cfg.vram_hot_slots = 1;
        cfg.vram_live_ring_slots = 1;
        cfg.cpu_lane_threads = 3;
        cfg.expert_profile_path = SM_TEST_PROFILE;
        std::vector<ExpertSource> src;
        std::shared_ptr<NvmeDirectStream> direct;
        if (tier == OffloadTier::NVMe) direct = std::make_shared<NvmeDirectStream>(path_on_disk, size);
        for (int e = 0; e < 4; ++e) {
            const auto start = 4083 + e*size;
            if (direct) src.push_back({size, nullptr, false, direct, start});
            else src.push_back({size, file.data() + start});
        }
        TieredExpertStore store(cfg, 1, 4, std::move(src));
        expect(store.slot(0, 2) == 0, "profile slot");
        const auto misses = store.project(0, routes, 2, op, x.data(), dx.ptr, out.ptr, stream.s);
        expect(misses == (tier == OffloadTier::VRAM ? 0 : 1), "wrong CPU/GPU split");
        std::vector<float> got(rows);
        check(cudaMemcpyAsync(got.data(), out.ptr, rows*sizeof(float), cudaMemcpyDeviceToHost, stream.s));
        stream.sync();
        if (tier == OffloadTier::VRAM) baseline = got;
        for (int r = 0; r < rows; ++r) {
            double reference = 0;
            for (auto route : routes) for (int i = 0; i < cols; ++i)
                reference += route.weight * values[((route.expert+r)*group + i) % values.size()] *
                             x[i/32].scale * x[i/32].q[i%32];
            expect(std::isfinite(got[r]), "nonfinite projection");
            referr = std::max(referr, std::abs(reference - got[r]));
            err = std::max(err, std::abs(double(got[r]) - baseline[r]));
        }
        store.project(0, routes, 2, op, x.data(), dx.ptr, out.ptr, stream.s, true);
        std::vector<__half> half(rows);
        check(cudaMemcpyAsync(half.data(), out.ptr, rows*sizeof(__half), cudaMemcpyDeviceToHost, stream.s));
        stream.sync();
        for (int r = 0; r < rows; ++r)
            expect(__half2float(half[r]) == __half2float(__float2half_rn(baseline[r])), "FP16 fusion");
        const int ids[] = {1, 1, 3};
        store.prefetch_async(0, ids, 3, dma.s, ready.e);
        check(cudaStreamWaitEvent(stream.s, ready.e, 0));
        expect(store.slot(0, 1) != MISS && store.slot(0, 2) == 0, "pinned expert evicted");
        expect(store.project(0, routes, 2, op, x.data(), dx.ptr, out.ptr, stream.s) == 0, "miss after promotion");
        check(cudaMemcpyAsync(got.data(), out.ptr, rows*sizeof(float), cudaMemcpyDeviceToHost, stream.s));
        stream.sync();
        expect(got == baseline, "wrong payload after promotion");
        if (direct) expect(direct->direct() && direct->direct_reads() >= 4, "expected NVMe cold misses");
        if (tier == OffloadTier::RAM) std::printf("CPU %s ", store.cpu_isa());
    }
    std::printf("%s: max_abs_err=%.9g reference_err=%.9g\n", c.name, err, referr);
    expect(err < 1e-4 && referr < 1e-4, "quantized projection parity");
}

void gated(const fs::path& dir) {
    constexpr int width = 256, rows = 67;
    Projection gate{Quant::Q8_0, width, width};
    Projection up{Quant::Q8_0, width, width, gate.end()};
    Projection down{Quant::Q8_0, width, rows, up.end()};
    const SwiGLU op{gate, up, down};
    const auto n = op.end();
    Bytes payload(4*n);
    for (std::size_t i = 0; i < payload.size(); i += 34) {
        payload[i+1] = 0x20; // scale 1/128
        for (int j = 0; j < 32; ++j)
            payload[i+2+j] = uint8_t(int((i/34 + i/839 + j*3) % 19) - 9);
    }
    auto path = (dir / "gated.bin").string();
    write(path, payload);
    std::vector<Act32> x(width/32);
    for (auto& b : x) {
        b.scale = 1.f/64;
        for (int j = 0; j < 32; ++j) b.q[j] = int8_t(4*j-58);
    }
    Device<Act32> dx(x.size());
    check(cudaMemcpy(dx.ptr, x.data(), x.size()*sizeof(Act32), cudaMemcpyHostToDevice));
    Device<float> out(rows);
    Stream stream;
    const Route routes[] = {{2, 0.25f}, {1, 0.5f}, {0, 0.25f}};
    std::vector<float> baseline, got(rows);
    float worst = 0;
    for (auto tier : {OffloadTier::VRAM, OffloadTier::RAM, OffloadTier::NVMe}) {
        ExecutionConfig cfg;
        cfg.offload_tier = tier;
        cfg.vram_hot_slots = 1;
        cfg.vram_live_ring_slots = 1;
        cfg.cpu_lane_threads = 3;
        cfg.expert_profile_path = SM_TEST_PROFILE;
        std::vector<ExpertSource> sources;
        for (int k = 0; k < 4; ++k) {
            if (k == 1 && tier == OffloadTier::NVMe)
                sources.push_back({n, nullptr, false, {}, n, path});
            else sources.push_back({n, payload.data()+k*n});
        }
        TieredExpertStore store(cfg, 1, 4, std::move(sources));
        auto misses = store.swiglu(0, routes, 3, op, x.data(), dx.ptr, out.ptr, stream.s);
        expect(misses == (tier == OffloadTier::VRAM ? 0 : 2), "SwiGLU split");
        check(cudaMemcpyAsync(got.data(), out.ptr, rows*sizeof(float), cudaMemcpyDeviceToHost, stream.s));
        stream.sync();
        if (baseline.empty()) baseline = got;
        expect(std::any_of(got.begin(), got.end(), [](float v) { return std::abs(v) > 1e-6f; }), "zero FFN");
        for (int i = 0; i < rows; ++i) {
            expect(std::isfinite(got[i]), "nonfinite FFN");
            worst = std::max(worst, std::abs(got[i]-baseline[i]));
        }
    }
    std::printf("SwiGLU (VRAM/RAM/disk in one route): max_abs_err=%.9g\n", worst);
    expect(worst < 1e-4f, "SwiGLU parity");
}

__host__ __device__ uint8_t pattern(int key, int i) {
    return i == 0 ? 0 : i == 1 ? 0x3c : i < 34 ? uint8_t(key+1) : uint8_t(17*key + 3*i);
}
__global__ void inspect(DeviceCache view, int* errors) {
    const int key = blockIdx.x;
    const int slot = view.lookup(key/5, key%5);
    if (slot < MISS || slot > 2 || (key == 0 && slot != 0) || (key && slot == 0)) {
        atomicAdd(errors, 1);
        return;
    }
    if (slot == MISS) return;
    const auto* data = view.address(slot);
    for (int i = threadIdx.x; i < 16384; i += blockDim.x)
        if (data[i] != pattern(key, i)) atomicAdd(errors, 1);
}

void stress() {
    ExecutionConfig cfg;
    cfg.offload_tier = OffloadTier::RAM;
    cfg.vram_hot_slots = 1;
    cfg.vram_live_ring_slots = 2;
    cfg.cpu_lane_threads = 2;
    std::vector<Bytes> payload(10, Bytes(16384));
    std::vector<ExpertSource> src;
    for (int k = 0; k < 10; ++k) {
        for (int i = 0; i < 16384; ++i) payload[k][i] = pattern(k, i);
        src.push_back({16384, payload[k].data()});
    }
    TieredExpertStore store(cfg, 2, 5, std::move(src));
    Device<int> errors(1);
    Act32 x{1.f};
    std::fill_n(x.q, 32, int8_t(1));
    Device<Act32> dx(1);
    check(cudaMemcpy(dx.ptr, &x, sizeof(x), cudaMemcpyHostToDevice));
    check(cudaMemset(errors.ptr, 0, sizeof(int)));
    check(cudaDeviceSynchronize());
    auto run = [&](int thread) {
        check(cudaSetDevice(0));
        Stream dma, compute;
        Event ready;
        Device<float> output(1000);
        std::vector<float> got(1000);
        for (int i = 0; i < 1000; ++i) {
            const int ids[] = {(i+thread)%5, (i+2+thread)%5};
            store.prefetch_async((i+thread)%2, ids, 2, dma.s, ready.e);
            check(cudaStreamWaitEvent(compute.s, ready.e, 0));
            const Route route{ids[0], 1.f};
            store.project((i+thread)%2, &route, 1, {Quant::Q8_0,32,1}, &x, dx.ptr, output.ptr+i, compute.s);
            store.with_device_view(compute.s, [&](DeviceCache v) {
                inspect<<<10,128,0,compute.s>>>(v, errors.ptr);
                check(cudaGetLastError());
            });
        }
        check(cudaMemcpyAsync(got.data(), output.ptr, got.size()*sizeof(float), cudaMemcpyDeviceToHost, compute.s));
        compute.sync();
        dma.sync();
        for (int i = 0; i < 1000; ++i)
            expect(got[i] == 32.f * (1 + 5*((i+thread)%2) + (i+thread)%5), "slot reused during projection");
    };
    auto t = std::async(std::launch::async, run, 1);
    run(0);
    t.get();
    int n = -1;
    check(cudaMemcpy(&n, errors.ptr, sizeof(int), cudaMemcpyDeviceToHost));
    expect(n == 0, "stale device lookup or torn slot");
    std::puts("prefetch: 2 concurrent writers/readers x 1000 iterations, 0 bad slots/bytes");
}
} // namespace

int main() try {
    const auto dir = fs::current_path() / ("tiered-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    expect(fs::create_directory(dir), "create scratch directory");
    const auto prior = read(SM_TEST_PROFILE);
    profiles(dir);
    tables(dir, false);
    tables(dir, true);
    const Case cases[] = {{Quant::Q3_K,"hy4-vectors/q3k_gate"}, {Quant::Q4_K,"hy4-vectors/q4k_gate"},
                   {Quant::Q5_K,"format-vectors/q5_k"}, {Quant::Q6_K,"hy4-vectors/q6k_down"},
                   {Quant::Q8_0,"hy4-vectors/q8_0_ffn"}, {Quant::IQ3_XXS,"format-vectors/iq3_xxs"},
                   {Quant::IQ3_S,"format-vectors/iq3_s"}, {Quant::IQ4_XS,"format-vectors/iq4_xs"}};
    for (Case c : cases) parity(dir, c);
    gated(dir);
    {
        Stream dma;
        Event ready;
        int uploads=0;
        auto upload=[&](int key,void* dst,cudaStream_t s) {
            ++uploads;
            check(cudaMemsetAsync(dst,key,256,s));
        };
        VramHotCache cache(1,4,256,{},2,upload);
        int seed[]={1,2}, batch[]={3,1};
        cache.prefetch_async(0,seed,2,dma.s,ready.e,upload);
        uploads=0;
        cache.prefetch_async(0,batch,2,dma.s,ready.e,upload);
        dma.sync();
        expect(uploads==1,"prefetch evicted a later hit");
        std::printf("batch {3,1}: uploads=%d\n",uploads);
    }
    stress();
    expect(read(SM_TEST_PROFILE) == prior, "profile mutated on exit");
    fs::remove_all(dir);
    std::puts("tiered_experts_test PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "tiered_experts_test FAIL: %s\n", e.what());
    return 1;
}
