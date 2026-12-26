// SPDX-License-Identifier: MIT
#include "glimmer_adapter.hpp"
#include "nano_adapter.hpp"
#include "session.hpp"
#ifdef SM_GN_CORE
#include "shuntmod/core/adapter_registry.hpp"
#include "shuntmod/core/cli_parser.hpp"
#endif
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace shuntmod;
using namespace shuntmod::adapters;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> void invalid(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid configuration accepted");
}

struct Trace : detail::Session {
    std::vector<int> input;
    int rounds = 0;
    Trace() : Session(64, 16) {}
    int start(const std::vector<int>& ids) override { input = ids; return 7; }
    bool round(std::vector<int>& ids) override { ++rounds; ids = {8, 9, 10}; return true; }
    void clear() override { input.clear(); }
};

#ifdef SM_GN_PLUGINS
struct Draft final : plugins::ISpecDrafterPlugin {
    int resets = 0, committed = 0;
    std::string_view name() const noexcept override { return "test"; }
    plugins::DrafterTraits traits() const noexcept override {
        return {plugins::DrafterKind::MTP, 3, 2, true, false};
    }
    int propose_tree(const plugins::DraftRequest& request, plugins::DraftTree* tree) override {
        check(request.history_len == 2 && request.history[1] == 7, "draft anchor");
        tree->nodes[0] = {1,-1,0,1};
        tree->nodes[1] = {8,-1,0,1};
        tree->nodes[2] = {12,1,0,2};
        tree->count = 3;
        return 3;
    }
    void commit_accepted(const plugins::DraftTree&, const int* path, int count, int bonus) override {
        check(count == 1 && path[0] == 1 && bonus == 9, "rejected branch committed");
        ++committed;
    }
    void on_reset(std::size_t keep) override { check(keep == 1, "reset length"); ++resets; }
};

struct Target final : Trace {
    using Trace::bind;
    bool round(std::vector<int>& ids) override { ids.assign(1, 8+rounds++); return true; }
};

void hooks() {
    core::ExecutionConfig c;
    c.specdec_kind = core::SpecDecKind::MTP;
    Draft d;
    plugins::HookChain chain;
    check(chain.attach(&d), "attach drafter");
    Target t;
    int id = 3;
    std::vector<int> span;
    check(t.bind({&c, nullptr, nullptr, &chain}, c), "hook binding");
    check(t.prefill(&id,1) && t.decode_step() == 7 && t.decode_step(&span) == 8, "hooked decode");
    t.reset_kv(1);
    check(span == std::vector<int>({8,9}) && d.resets == 1 && d.committed == 1, "hooked span");
}
#endif

void contracts() {
    GlimmerAdapter glimmer;
    NanoAdapter nano;
    core::ExecutionConfig c;
    core::RuntimeContext ctx{&c};
#ifdef SM_GN_CORE
    auto& registry = core::AdapterRegistry::instance();
    check(registry.find_by_family("glimmer") && registry.find_by_family("nano"), "missing registrar");
    const char* argv[] = {"test", "--tp", "2", "--parallel", "tp", "--offload", "ram", "--specdec", "auto"};
    const auto parsed = core::parse_cli(9, argv, {.check_files=false, .read_environment=false});
    check(parsed.ok() && parsed.passthrough.empty(), "modular CLI parse");
    auto g2 = glimmer.plan({&parsed.config}), n2 = nano.plan({&parsed.config});
    check(g2.ranks.size() == 2 && g2.ranks[1].query_begin == 16 && g2.ranks[1].kv_begin == 1 &&
          n2.ranks.size() == 2 && n2.ranks[1].query_begin == 8 && n2.ranks[1].kv_begin == 0 &&
          n2.config.offload_tier == core::OffloadTier::RAM, "CLI --tp 2");
#endif
#ifdef SM_GN_PLUGINS
    hooks();
#endif
    check(c.defaults.vision && c.defaults.prompt_cache && c.defaults.tools && c.defaults.thinking, "defaults");
    for (auto cap : {glimmer.capabilities(), nano.capabilities()})
        check(cap.supports_vision && cap.supports_prompt_cache && cap.supports_tools &&
              cap.supports_thinking && cap.supports_tp && cap.supports_hybrid_parallel, "capability");
    check(glimmer.capabilities().family_id == "glimmer" && !glimmer.capabilities().is_moe, "dense Glimmer");
    check(nano.capabilities().family_id == "nano" && nano.capabilities().is_moe, "Nano MoE");
    check(glimmer.probe_gguf("muse-glimmer", "") && !glimmer.probe_gguf("dflash", "Muse-Glimmer-1.5"), "arch");
    check(nano.probe_gguf("nemochonk", "") && !nano.probe_gguf("nemochonk", "NemoChonk-Flash-422B"), "arch");
    for (int tp : {1, 2, 4}) for (int ep : {1, 2, 4}) {
        c.tp_degree = tp;
        c.ep_degree = ep;
        const auto g = glimmer.plan(ctx), n = nano.plan(ctx);
        check(int(g.ranks.size()) == (tp*ep <= 4 ? tp*ep : std::max(tp,ep)), "world size");
        check(g.ranks.size() == n.ranks.size(), "different topology");
        for (std::size_t i = 0; i < n.ranks.size(); ++i) {
            const auto a = g.ranks[i], b = n.ranks[i];
            check(a.query_count * tp == 32 && a.query_begin == int(i%tp)*a.query_count, "Glimmer heads");
            check(a.ffn_begin == int(i)*a.ffn_count && a.ffn_count*g.ranks.size() == 19968, "SwiGLU");
            check(a.kv_begin == int(i%tp)*2/tp && a.kv_count == std::max(1,2/tp), "GQA replication");
            check(b.kv_count == 1 && !b.kv_begin && b.query_count * tp == 16, "MQA replication");
            check(b.expert_count*ep == 512 && b.expert_begin == int(i*ep/n.ranks.size())*b.expert_count, "EP");
        }
    }
    c = {};
    c.tp_degree = 2;
    c.device_ids = {2, 3};
    check(nano.plan(ctx).ranks[1].device == 3, "device ordering");
    check(nano.plan(ctx).layout == NativeLayout::Split, "TP2 is not the four-way butterfly");
    c.device_ids = {2, 2};
    invalid([&]{ nano.plan(ctx); });
    c = {};
    c.ep_degree = 2;
    check(nano.plan(ctx).layout == NativeLayout::PeerExperts, "peer expert dispatch");
    c = {};
    c.tp_degree = 4;
    check(nano.plan(ctx).layout == NativeLayout::TensorFour, "TP4 dispatch");
    c = {};
    c.tp_degree = 3;
    invalid([&]{ glimmer.plan(ctx); });
    c = {};
    c.drafter_path = "draft.gguf";
    check(glimmer.plan(ctx).config.specdec_kind == core::SpecDecKind::DFlash2, "DFlash auto");
    c.specdec_kind = core::SpecDecKind::Off;
    check(glimmer.plan(ctx).config.drafter_path.empty() && !c.drafter_path.empty(), "off leaves config intact");
    c.specdec_kind = core::SpecDecKind::MTP;
    invalid([&]{ glimmer.plan(ctx); });
    c.specdec_kind = core::SpecDecKind::DFlash2;
    invalid([&]{ nano.plan(ctx); });
    c = {};
    c.expert_profile_path = "heat";
    c.vram_hot_slots = 203;
    for (auto tier : {core::OffloadTier::VRAM, core::OffloadTier::RAM, core::OffloadTier::NVMe}) {
        c.offload_tier = tier;
        auto p = nano.plan(ctx).config;
        check(p.offload_tier == tier && p.expert_profile_path == "heat" && p.vram_hot_slots == 203, "prior");
        check(p.specdec_kind == core::SpecDecKind::MTP && p.specdec_max_draft == 3, "MTP-3");
    }
    Trace s;
    std::vector<int> out{5};
    const int ids[] = {1,2,3,-1};
    check(s.decode_step(&out) == -1 && out.empty() && !s.prefill(ids,4), "unready session");
    check(s.prefill(ids,3) && s.decode_step() == 7 && s.decode_step() == 8, "scalar decode");
    check(s.decode_step(&out) == 9 && out == std::vector<int>({9,10}) && s.rounds == 1, "drain span");
    s.reset_kv(4);
    check(s.prefill(ids,1) && s.input == std::vector<int>({1,2,3,7,1}), "partial reset");
    s.reset_kv();
    check(s.decode_step() == -1 && s.input.empty(), "full reset");
}

// Optional hardware test: pass the model and the identical prompt to both
// modes. Never manufacture tokens or compare a draft against itself.
void live(bool glimmer, const std::string& model, const std::string& companion, const char* prompt) {
    GlimmerAdapter g;
    NanoAdapter n;
    core::IModelAdapter* adapter = glimmer ? static_cast<core::IModelAdapter*>(&g) : &n;
    core::ExecutionConfig c;
    c.model_path = model;
    if (glimmer) c.drafter_path = companion;
    else {
        c.offload_tier = core::OffloadTier::RAM;
        c.expert_profile_path = companion;
        c.vram_hot_slots = 203;
        c.cpu_lane_threads = 8;
    }
    std::ifstream f(prompt);
    std::string text((std::istreambuf_iterator<char>(f)), {});
    for (char& ch : text) if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
    std::istringstream input(text);
    std::vector<int> tokens, baseline;
    for (int id; input >> id;) tokens.push_back(id);
    check(input.eof() && !tokens.empty(), "missing token fixture");
    const std::size_t count = glimmer ? 128 : 400;
    for (auto mode : {core::SpecDecKind::Off, adapter->capabilities().native_specdec}) {
        c.specdec_kind = mode;
        auto session = adapter->create_session({&c});
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        check(session->prefill(tokens.data(), tokens.size()), "prefill");
        std::vector<int> ids{session->decode_step()}, span;
        check(ids.front() >= 0, "missing first id");
        auto first = Clock::now();
        while (ids.size() < count) {
            const int token = session->decode_step(&span);
            check(!span.empty() && span.front() == token, "short output");
            ids.insert(ids.end(), span.begin(), span.end());
        }
        auto end = Clock::now();
        ids.resize(count);
        std::cout << (mode == core::SpecDecKind::Off ? "base" : "spec")
                  << " PP=" << tokens.size()/std::chrono::duration<double>(first-start).count()
                  << " TG=" << (count-1)/std::chrono::duration<double>(end-first).count() << "\nids:";
        for (int v : ids) std::cout << " " << v;
        std::cout << std::endl;
        if (baseline.empty()) baseline = ids;
        else check(ids == baseline, "base/spec ID mismatch");
    }
    std::cout << count << "/" << count << " matching IDs\n";
}
} // namespace

int main(int argc, char** argv) try {
    contracts();
    if (argc != 1) {
        check(argc == 5 && (std::string(argv[1]) == "glimmer" || std::string(argv[1]) == "nano"),
              "expected: glimmer|nano MODEL DRAFT_OR_PROFILE IDS");
        live(std::string(argv[1]) == "glimmer", argv[2], argv[3], argv[4]);
    }
    std::cout << "adapter_glimmer_nano_test PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "adapter_glimmer_nano_test FAIL: " << e.what() << '\n';
    return 1;
}
