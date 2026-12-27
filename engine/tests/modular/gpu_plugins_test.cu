// SPDX-License-Identifier: MIT
#include "shuntmod/experts/tiered_expert_store.hpp"
#include "shuntmod/gpu_plugins/control_bank_gpu.hpp"
#include "shuntmod/gpu_plugins/expert_predictor_gpu.hpp"
#include "shuntmod/gpu_plugins/specdec_engine.hpp"
#include "shuntmod/gpu_plugins/tree_ancestry_sm86.cuh"
#include "shuntmod/plugins/hook_chain.hpp"
#include "shuntmod/plugins/core_bridge.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
using namespace shuntmod;
using namespace shuntmod::gpu_plugins;
#define REQUIRE(test) do { if (!(test)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + ": " #test); } while (false)
void check(cudaError_t e) {
    if (e) throw std::runtime_error(cudaGetErrorString(e));
}
struct Stream {
    cudaStream_t s;
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
    operator cudaStream_t() const { return s; }
    void sync() const { check(cudaStreamSynchronize(s)); }
};
template<class T>
struct Buffer {
    T* p;
    explicit Buffer(size_t n) { check(cudaMallocManaged(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    T& operator[](int i) const { return p[i]; }
};

// Minimal GGUF v3 fixtures. Real tensor directory, aligned payloads and the
// same reader used when loading a user-supplied file.
template<class T>
std::vector<uint8_t> bytes(const std::vector<T>& v) {
    auto p = reinterpret_cast<const uint8_t*>(v.data());
    return {p, p + sizeof(T) * v.size()};
}
struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type;
    std::vector<uint8_t> data;
};
struct Fixture {
    std::string path;
    Fixture(const std::string& name, const std::string& arch, const std::vector<Tensor>& tensors) {
        path = (std::filesystem::temp_directory_path() / (name + "-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf")).string();
        std::ofstream f(path, std::ios::binary);
        auto put = [&](auto x) { f.write(reinterpret_cast<const char*>(&x), sizeof(x)); };
        auto str = [&](const std::string& v) { put(uint64_t(v.size())); f.write(v.data(), v.size()); };
        auto pad = [&] { while (f && (uint64_t(f.tellp()) % 32)) f.put(0); };
        put(0x46554747u); put(3u); put(uint64_t(tensors.size())); put(uint64_t(arch == "expertnet" ? 6 : 2));
        str("general.architecture"); put(8u); str(arch);
        if (arch != "expertnet") { str("shuntmod.cvec.mode"); put(8u); str("add"); }
        if (arch == "expertnet") {
            str("shuntmod.module_kind"); put(8u); str("expert_predictor");
            str("shuntmod.base.layer_count"); put(4u); put(3u);
            str("shuntmod.base.hidden_dim"); put(4u); put(32u);
            str("shuntmod.base.expert_count"); put(4u); put(4u);
            str("shuntmod.predictor.top_k"); put(4u); put(2u);
        }
        uint64_t offset = 0;
        for (const auto& t : tensors) {
            str(t.name); put(uint32_t(t.shape.size()));
            for (auto d : t.shape) put(d);
            put(t.type); put(offset);
            offset += (t.data.size() + 31) & ~size_t(31);
        }
        for (const auto& t : tensors) {
            pad();
            f.write(reinterpret_cast<const char*>(t.data.data()), t.data.size());
        }
        f.close();
        REQUIRE(f);
    }
    ~Fixture() { std::filesystem::remove(path); }
};

template<class T>
void steering(HiddenType type, int offset, int width, const std::vector<core::ControlVecSpec>& specs,
              const std::vector<float>& a, const std::vector<float>& b) {
    ControlBankGPU bank(specs, 4, int(a.size()), offset, width);
    int stride = width + 5, n = stride * 3;
    REQUIRE(!bank.covers(0) && bank.covers(1) && !bank.covers(2) && !bank.covers(3));
    Buffer<T> buf(n);
    std::vector<T> expected(n);
    for (int i = 0; i < n; ++i) {
        expected[i] = buf[i] = T(float(i % 13) / 7);
        if (i % stride >= width) continue;
        int j = offset + i % stride;
        float d = float(double(a[j]) * specs[0].scale + double(b[j]) * specs[1].scale);
        expected[i] = T(float(buf[i]) + d);
    }
    Stream s;
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < 4; ++l) check(bank.apply(l, buf.p, type, 3, stride, s));
    cudaGraph_t graph;
    check(cudaStreamEndCapture(s, &graph));
    size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    REQUIRE(nodes == 1);
    check(cudaGraphDestroy(graph));
    check(bank.apply(1, buf.p, type, 3, stride, s));
    s.sync();
    REQUIRE(!std::memcmp(expected.data(), buf.p, n * sizeof(T)));
}

// Optional real-file regression: NHT, Glimmer, Hy4.1, Inkling (visit order).
void control_file(const char* path,int points,int width,int rank,int active) {
    plugins::ModuleManifest m;
    REQUIRE(plugins::inspect_gguf_file(path,m).ok());
    REQUIRE(m.cvec_mode==(rank ? "ablate" : "add"));
    plugins::ControlVector cv;
    std::string error;
    REQUIRE(plugins::load_control_vector(path,m,cv,&error));
    plugins::ControlBank bank(points,width);
    REQUIRE(bank.add(std::move(cv),1.f,0,-1,&error));
    ControlBankGPU gpu(std::vector<core::ControlVecSpec>{{path,1.f}},points,width);
    Buffer<float> x(width);
    Stream stream;
    int seen=0;
    double worst=0;
    for (int l=0;l<points;++l) {
        const auto* add=bank.additive_row(l);
        const int n=bank.projection_count(l);
        REQUIRE(gpu.covers(l)==bool(add || n));
        if (!gpu.covers(l)) continue;
        ++seen;
        REQUIRE(n==rank && bool(add)==!rank);
        // Every source direction, not merely their sum, must be removed.
        for (int k=0;k<std::max(n,1);++k) {
            if (rank) std::copy_n(bank.projection(l,k).direction,width,x.p);
            else std::fill_n(x.p,width,0.f);
            check(gpu.apply(l,x.p,HiddenType::FP32,1,width,stream));
            stream.sync();
            for (int j=0;j<width;++j) {
                REQUIRE(std::isfinite(x[j]));
                worst=std::max(worst,double(std::fabs(x[j]-(add ? add[j] : 0.f))));
            }
        }
    }
    std::printf("real control width=%d rank=%d active=%d max_error=%g\n",width,rank,seen,worst);
    REQUIRE(seen==active && worst<2e-5);
    if (rank==3) {
        REQUIRE(!gpu.covers(0) && gpu.covers(1) && gpu.covers(41));
        ControlBankGPU override_bank(std::vector<core::ControlVecSpec>{{path,1.f,0,0}},points,width);
        REQUIRE(override_bank.covers(0) && !override_bank.covers(1));
    }
}

void test_controls() {
    std::vector<float> a(514), b(514);
    for (int i = 0; i < 514; ++i) { a[i] = (i - 100.f) / 79; b[i] = float(i % 7) / 11; }
    Fixture x("a", "controlvector", {{"direction.1", {514}, 0, bytes(a)},
                                      {"direction.2", {514}, 0, bytes(a)}});
    Fixture y("b", "controlvector", {{"direction.1", {514}, 0, bytes(b)}});
    std::vector<core::ControlVecSpec> specs{{x.path, -.63f, 1, 1}, {y.path, .37f}};
    for (int off : {-1, 0, 257}) {
        int width = off < 0 ? 514 : 257;
        steering<float>(HiddenType::FP32, std::max(0, off), width, specs, a, b);
        steering<__half>(HiddenType::FP16, std::max(0, off), width, specs, a, b);
        steering<__nv_bfloat16>(HiddenType::BF16, std::max(0, off), width, specs, a, b);
    }
    ControlBankGPU cancelled({{x.path, 1}, {x.path, -1}}, 4, 514);
    REQUIRE(!cancelled.covers(1) && !cancelled.covers(2));
    plugins::ControlBank projected(2, 3);
    std::string error;
    REQUIRE(projected.add({"basis", plugins::ControlMode::Ablate, 3, {1, 1}, {2, 0, 0, 1, 1, 0}},
                          1.f, 0, -1, &error));
    REQUIRE(projected.add({"bias", plugins::ControlMode::Add, 3, {1}, {1, 2, 3}}, 1, 0, -1, &error));
    ControlBankGPU gpu(projected);
    Buffer<float> residual(3);
    std::fill_n(residual.p, 3, 5.f);
    Stream s;
    gpu.on_layer_residual(1, residual.p, 1, 3, plugins::kHiddenF32, s);
    s.sync();
    REQUIRE(residual[0] == 1 && residual[1] == 2 && residual[2] == 8);
    std::puts("control: FP32/FP16/BF16 replicated + two shards, padded rows, bit parity, one graph node, projection");
}

__global__ void delayed_reader(experts::DeviceCache cache, int layer, int expert, int* result) {
    int slot = cache.lookup(layer, expert);
    auto ptr = cache.address(slot);
    unsigned long long start = clock64();
    while (clock64() - start < 2000000ull) __nanosleep(128);
    *result = ptr ? *reinterpret_cast<const volatile uint8_t*>(ptr) : -1;
}

void test_predictor() {
    constexpr int layers = 3, experts_n = 4;
    core::ExecutionConfig cfg;
    cfg.offload_tier = core::OffloadTier::RAM;
    cfg.vram_hot_slots = 5; // layer 1 expert 0 is hot
    cfg.vram_live_ring_slots = 1;
    cfg.cpu_lane_threads = 1;
    std::vector<uint8_t> payload(layers * experts_n * 256);
    std::vector<experts::ExpertSource> sources;
    for (int i = 0; i < layers * experts_n; ++i) {
        auto p = payload.data() + 256 * i;
        std::fill_n(p, 256, uint8_t(i + 1));
        sources.push_back({256, p});
    }
    experts::TieredExpertStore store(cfg, layers, experts_n, std::move(sources));
    std::vector<__half> linear(32 * experts_n);
    std::fill(linear.begin(), linear.end(), __half(0.f));
    linear[32] = __half(1.f);
    linear[64] = __half(-1.f);
    std::vector<uint8_t> q8(68);
    __half scale(.5f);
    std::memcpy(q8.data(), &scale, 2);
    std::memcpy(q8.data() + 34, &scale, 2);
    q8[2] = 4;
    q8[36] = 1;
    std::vector<__half> head(8, __half(0.f));
    head[2] = __half(1.f);
    head[6] = __half(2.f);
    Fixture model("predictor", "expertnet", {
        {"blk.1.weight", {32, 4}, 1, bytes(linear)},
        {"blk.1.bias", {4}, 0, bytes(std::vector<float>{3, 0, 0, 0})},
        {"blk.2.w1.weight", {32, 2}, 8, q8},
        {"blk.2.w2.weight", {2, 4}, 1, bytes(head)}});
    plugins::PluginRegistry registry;
    std::string error;
    REQUIRE(register_gpu_plugins(registry, &error));
    plugins::PluginHost host(registry);
    GPUPluginContext ctx{&store};
    cfg.expert_predictor_path = model.path;
    Fixture cv("cv", "controlvector", {{"direction.1", {32}, 0, bytes(std::vector<float>(32, 2))}});
    cfg.control_vectors.push_back({cv.path, .5f});
    {
        // Queue one valid upload, then reject a later incompatible head.
        Fixture broken("broken", "expertnet", {
            {"blk.1.weight", {32,4}, 1, bytes(linear)},
            {"blk.2.weight", {16,8}, 1, bytes(linear)}});
        bool rejected=false;
        try { ExpertPredictorGPU bad(broken.path,{layers,32,experts_n,1,1},store); }
        catch (const std::invalid_argument&) { rejected=true; }
        REQUIRE(rejected);
        check(cudaGetLastError());
    }
    int devices=0;
    check(cudaGetDeviceCount(&devices));
    if (devices>1) {
        check(cudaSetDevice(1));
        {
            std::vector<experts::ExpertSource> remote;
            for (int i=0;i<layers*experts_n;++i) remote.push_back({256,payload.data()+256*i});
            experts::TieredExpertStore second(cfg,layers,experts_n,std::move(remote));
            ExpertPredictorGPU predictor(model.path,{layers,32,experts_n,1,1},second);
            ControlBankGPU bank(cfg.control_vectors,layers,32);
            check(cudaSetDevice(0));
        }
        int restored=-1;
        check(cudaGetDevice(&restored));
        REQUIRE(restored==0);
        check(cudaGetLastError());
        std::puts("cross-device teardown: owner=1 restored=0");
    }
    int device = 0;
    if (!host.load(plugins::requests_from(cfg, core::SpecDecKind::Off),
                   {"test", layers, 32, experts_n, 1, 128}, &device, 1, &ctx, &error))
        throw std::runtime_error(error);
    auto& hooks = host.hooks();
    REQUIRE(hooks.predictor_wants(0) && !hooks.predictor_wants(2) && hooks.steers_layer(1));
    auto& predict = static_cast<ExpertPredictorGPU&>(*hooks.predictor());
    Stream compute, reader;
    Buffer<int> observed(24);
    Buffer<float> x(32);
    int hot = store.slot(1, 0);
    REQUIRE(hot != experts::MISS && !predict.predict(2, x.p, HiddenType::FP32, compute));
    for (int i = 0; i < 24; ++i) {
        std::fill_n(x.p, 32, 0.f);
        x[0] = (i % 2) ? -1.f : 1.f;
        int want = 1 + i % 2;
        auto prediction = hooks.layer_lookahead(0, x.p, 1, compute);
        REQUIRE(prediction.prefetch_submitted && prediction.target_layer == 1 && prediction.count == 0);
        check(cudaMemsetAsync(x.p, 0, 32 * sizeof(float), compute));
        predict.join(compute);
        REQUIRE(store.slot(1, 0) == hot && store.slot(1, want) != experts::MISS);
        store.with_device_view(reader, [&](experts::DeviceCache view) {
            delayed_reader<<<1, 1, 0, reader>>>(view, 1, want, observed.p + i);
            check(cudaGetLastError());
        });
        compute.sync();
    }
    reader.sync();
    for (int i = 0; i < 24; ++i) REQUIRE(observed[i] == 6 + i % 2);
    hooks.layer_residual(1, x.p, 1, 32, plugins::kHiddenF32, compute);
    compute.sync();
    for (int i = 0; i < 32; ++i) REQUIRE(x[i] == 1);
    ExpertPredictorGPU ahead(model.path, {layers, 32, experts_n, 1, 2}, store);
    x[0] = 1;
    REQUIRE(ahead.predict(0, x.p, HiddenType::FP32, compute));
    ahead.join(compute);
    compute.sync();
    REQUIRE(store.slot(2, 3) != experts::MISS);
    std::puts("predictor: F16 linear + Q8_0/F16 MLP, L+1/L+2, hot dedup, 24 delayed ring reads");
}

struct Proposal final : plugins::ISpecDrafterPlugin {
    bool committed = false;
    std::string_view name() const noexcept override { return "mtp"; }
    plugins::DrafterTraits traits() const noexcept override {
        return {plugins::DrafterKind::MTP, 8, 6, true, false};
    }
    int propose_tree(const plugins::DraftRequest& request, plugins::DraftTree* tree) override {
        REQUIRE(request.max_nodes == 3 && request.max_depth == 3);
        tree->nodes[0] = {1, -1, 0, 1};
        tree->nodes[1] = {2, -1, 0, 1};
        tree->nodes[2] = {3, 1, 0, 2};
        return tree->count = 3;
    }
    void commit_accepted(const plugins::DraftTree&, const int32_t* nodes, int n, int32_t bonus) override {
        REQUIRE(n == 2 && nodes[0] == 1 && nodes[1] == 2 && bonus == 1);
        committed = true;
    }
};

void test_drafter_hook() {
    Proposal native;
    plugins::PluginRegistry registry;
    std::string error;
    REQUIRE(register_gpu_plugins(registry, &error));
    plugins::PluginHost host(registry);
    GPUPluginContext ctx{nullptr, &native};
    core::ExecutionConfig cfg;
    int device = 0;
    if (!host.load(plugins::requests_from(cfg, core::SpecDecKind::MTP),
                   {"test", 3, 32, 4, 1, 4}, &device, 1, &ctx, &error)) throw std::runtime_error(error);
    REQUIRE(host.hooks().has_drafter());
    auto& engine = static_cast<SpecDecEngineGPU&>(*host.hooks().drafter());
    plugins::DraftNode nodes[8]{};
    plugins::DraftTree tree{nodes, 8};
    Stream s;
    plugins::DraftRequest req;
    req.max_nodes = req.max_depth = 6;
    req.cuda_stream = s;
    REQUIRE(engine.propose_tree(req, &tree) == 3);
    Buffer<int> parent(4), token(4), work(4);
    Buffer<float> p(16);
    Buffer<AcceptedPath> out(1);
    std::fill_n(p.p, 16, -1.f);
    int32_t target[4] = {2, 0, 3, 1};
    for (int i = 0; i < 4; ++i) p[i * 4 + target[i]] = 1;
    check(engine.upload_tree(tree, 0, parent.p, token.p, s));
    check(engine.verify({4, 4, parent.p, token.p, p.p}, work.p, 16, out.p, s));
    s.sync();
    int32_t reference[3], next;
    REQUIRE(plugins::select_accepted_path(tree, target, reference, 3, &next) == out[0].accepted);
    for (int i = 0; i < out[0].accepted; ++i) REQUIRE(reference[i] + 1 == out[0].indices[i+1]);
    REQUIRE(next == out[0].tokens[out[0].accepted]);
    engine.advance(tree, out[0]);
    REQUIRE(native.committed);
    host.reset(0);
    REQUIRE(engine.budget() == 3);
    std::puts("hooks: native MTP proposal, root-inclusive upload, host greedy parity and draft commit");
}

template<class Bits>
void test_tree(int rows, core::SpecDecKind kind, bool chain = false) {
    constexpr int vocab = 513;
    core::ExecutionConfig cfg;
    SpecDecEngineGPU engine(cfg, kind);
    REQUIRE(engine.backend() == kind);
    Stream s;
    Buffer<int> parent(rows), tokens(rows), staging(rows), kv(32), swa(2), gdn(1);
    Buffer<Bits> masks(rows);
    Buffer<float> logits(rows * vocab), proposal(rows * vocab), random(2 * rows);
    Buffer<AcceptedPath> path(1);
    std::fill_n(logits.p, rows * vocab, -100.f);
    std::fill_n(proposal.p, rows * vocab, -100.f);
    std::fill_n(random.p, 2 * rows, .75f);
    std::fill_n(kv.p, 32, -1);
    for (int i = 0; i < rows; ++i) {
        parent[i] = i ? (chain ? i - 1 : (i - 1) / 2) : -1;
        tokens[i] = 490 + i;
        staging[i] = 4000 + i;
        logits[i * vocab + 510] = 0;
        proposal[i * vocab + tokens[i]] = 10;
    }
    std::vector<int> cpu;
    for (int i = rows - 1; i >= 0; i = parent[i]) {
        cpu.push_back(i);
        if (i) logits[parent[i] * vocab + tokens[i]] = 100;
    }
    std::reverse(cpu.begin(), cpu.end());
    check(build_ancestry(parent.p, rows, masks.p, s));
    s.sync();
    for (int i = 0; i < rows; ++i) {
        unsigned mask = 0;
        for (int j = i; j >= 0; j = parent[j]) mask |= 1u << j;
        REQUIRE(masks[i] == mask);
    }
    DraftTree t{rows, vocab, parent.p, tokens.p, logits.p, proposal.p, random.p};
    Buffer<float> scratch(2 * rows * vocab);
    for (float temperature : {0.f, .7f}) {
        t.temperature = temperature;
        t.top_p = .92f;
        check(engine.verify(t, scratch.p, engine.workspace_bytes(t), path.p, s));
        check(engine.commit(path.p, {StateKind::KV, staging.p, kv.p, sizeof(int), 32, 3}, s));
        check(engine.commit(path.p, {StateKind::SWA, staging.p, swa.p, sizeof(int), 2, 1}, s));
        check(engine.commit(path.p, {StateKind::GDN, staging.p, gdn.p, sizeof(int), 1}, s));
        s.sync();
        REQUIRE(path[0].valid == 1 && path[0].accepted == int(cpu.size()) - 1);
        for (int j = 0; j < int(cpu.size()); ++j) {
            REQUIRE(path[0].indices[j] == cpu[j] && kv[j + 3] == staging[cpu[j]]);
            if (j) REQUIRE(path[0].tokens[j - 1] == tokens[cpu[j]]);
            if (j + 2 >= int(cpu.size())) REQUIRE(swa[(1 + j) % 2] == staging[cpu[j]]);
        }
        REQUIRE(kv[2] == -1 && kv[int(cpu.size()) + 3] == -1);
        REQUIRE(gdn[0] == staging[rows - 1] && path[0].tokens[path[0].accepted] == 510);
    }
    Buffer<int> written(1);
    written[0] = -1;
    kv[0] = 123;
    check(engine.commit(path.p, {StateKind::KV, staging.p, kv.p, sizeof(int), 1, 0, written.p}, s));
    s.sync();
    REQUIRE(written[0] == 0 && kv[0] == 123);
    parent[1] = 1;
    check(engine.verify(t, scratch.p, engine.workspace_bytes(t), path.p, s));
    s.sync();
    REQUIRE(!path[0].valid);
    std::printf("specdec: %d rows / %zu-bit ancestry, greedy + sampled parity, KV/SWA/GDN commit\n",
                rows, sizeof(Bits) * 8);
}

void test_sampling() {
    Stream s;
    core::ExecutionConfig cfg;
    SpecDecEngineGPU engine(cfg, core::SpecDecKind::MTP);
    Buffer<float> p(9), q(9), u(6), work(18);
    Buffer<int> parent(3), token(3);
    Buffer<AcceptedPath> result(1);
    parent[0] = -1; parent[1] = parent[2] = 0;
    token[0] = token[1] = 0; token[2] = 2;
    std::fill_n(p.p, 9, 0.f);
    std::fill_n(q.p, 9, -100.f);
    std::fill_n(u.p, 6, .9f);
    p[0] = std::log(.2f); p[1] = std::log(.5f); p[2] = std::log(.3f);
    q[3] = std::log(.8f); q[4] = std::log(.2f); q[8] = 0;
    DraftTree t{2, 3, parent.p, token.p, p.p, q.p, u.p, 1, 1};
    auto run = [&] {
        check(engine.verify(t, work.p, sizeof(float) * 18, result.p, s));
        s.sync();
        REQUIRE(result[0].valid == 1);
    };
    // Reject token 0; residual is [0,.5,.5], not the original target.
    u[2] = .35f;
    run();
    REQUIRE(result[0].accepted == 0 && result[0].tokens[0] == 1);
    u[2] = .55f;
    run();
    REQUIRE(result[0].accepted == 0 && result[0].tokens[0] == 2);
    t.rows = 3;
    u[2] = .4f; // second sibling accepted only under the updated residual
    run();
    REQUIRE(result[0].accepted == 1 && result[0].indices[1] == 2);
    t.rows = 1;
    p[0] = p[1] = p[2] = 0;
    t.top_p = .5f;
    run();
    REQUIRE(result[0].tokens[0] == 1); // deterministic tie cutoff, two of three
    for (int i = 0; i < 32; ++i) engine.observe(15, 15);
    REQUIRE(engine.budget() == 15 && engine.budget(5) == 5);
    for (int i = 0; i < 31; ++i) engine.observe(15, 0, 0);
    REQUIRE(engine.budget() == 0);
    engine.observe(0, 0);
    REQUIRE(engine.budget() == 1);
    cfg.specdec_kind = core::SpecDecKind::Off;
    REQUIRE(SpecDecEngineGPU(cfg, core::SpecDecKind::MTP).budget(10) == 0);
    std::puts("specdec: residual and sibling rejection, nucleus ties, adaptive K=0..15 and off");
}
} // namespace

int main(int argc,char** argv) {
    try {
        if (argc==5) {
            control_file(argv[1],40,2048,0,39);
            control_file(argv[2],52,6656,1,51);
            control_file(argv[3],42,3072,3,41);
            control_file(argv[4],48,2304,2,22);
        }
        test_predictor();
        test_controls();
        test_drafter_hook();
        test_tree<uint8_t>(8, core::SpecDecKind::DFlash2);
        test_tree<uint16_t>(16, core::SpecDecKind::DFly);
        test_tree<uint32_t>(16, core::SpecDecKind::DSpark, true);
        test_sampling();
        check(cudaDeviceSynchronize());
        std::puts("gpu_plugins_test: PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gpu_plugins_test: %s\n", e.what());
        return 1;
    }
}
