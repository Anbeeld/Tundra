// SPDX-License-Identifier: MIT
// Host launch only. The native process retains its CUDA graph, sampling,
// image protocol, checkpoint journal and prompt-cache ownership.
#include "qwen4_adapter.hpp"
#include "shuntmod/core/cli_parser.hpp"
#include "shuntmod/core/adapter_registry.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>

int shuntmod_qwen4_native_main(int, char**);

int main(int argc, char** argv) {
    using namespace shuntmod;
    std::string_view model, draft;
    bool serve = false, native_policy = false, modular = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key(argv[i]);
        if (key == "--native" && i+1 < argc) model = argv[i+1];
        if (key == "--draft-model" && i+1 < argc) draft = argv[i+1];
        if (key == "--serve") serve = true;
        if (key == "--draft" || key == "--mtp" || key == "--spec") native_policy = true;
        const auto flag = key.substr(0, key.find('='));
        if (flag == "--specdec" || flag == "--offload" || flag == "--cvec" || flag == "--expert-predictor" ||
            flag == "--tp" || flag == "--ep" || flag == "--no-vision" || flag == "--no-prompt-cache") modular = true;
    }
    for (const char* name : {"SHUNTMOD_SPECDEC", "SHUNTMOD_CVEC", "SHUNTMOD_EXPERT_PREDICTOR",
                             "SHUNTMOD_TP", "SHUNTMOD_EP", "SHUNTMOD_OFFLOAD"})
        if (std::getenv(name)) modular = true;
    const auto native = [&] { return shuntmod_qwen4_native_main(argc, argv); };
    if (model.empty() || (!modular && (!serve || native_policy))) return native();
    try {
        auto arch = core::read_gguf_architecture(model);
        if (!arch || !adapters::Qwen4Adapter{}.probe_gguf(*arch, model)) return native();
        auto parsed = core::parse_cli(argc, argv);
        if (!parsed.ok()) {
            for (const auto& err : parsed.errors) std::fprintf(stderr, "qwen4: %s\n", err.c_str());
            return 2;
        }
        auto& c = parsed.config;
        c.model_path = model;
        c.drafter_path = draft;
        if (c.tp_degree != 1 || c.ep_degree != 1 || !c.expert_predictor_path.empty() || !c.router_plugin_spec.empty()) {
            std::fprintf(stderr, "qwen4: TP/EP and predictor/router hooks need an in-process modular host\n");
            return 2;
        }
        auto plan = adapters::qwen4_plan(c);
        auto args = adapters::qwen4_native_args(plan, std::move(parsed.passthrough));
        std::vector<char*> translated{argv[0]};
        for (auto& arg : args) translated.push_back(arg.data());
        translated.push_back(nullptr);
        return shuntmod_qwen4_native_main(static_cast<int>(args.size()+1), translated.data());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "qwen4: %s\n", error.what());
        return 2;
    }
}
