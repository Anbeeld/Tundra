// SPDX-License-Identifier: MIT
// Host launch only. The native process retains its CUDA graph, sampling,
// image protocol, checkpoint journal and prompt-cache ownership.
#include "qwen4_adapter.hpp"
#include "tundra/core/cli_parser.hpp"
#include "tundra/core/adapter_registry.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>

int tundra_qwen4_native_main(int, char**);

int main(int argc, char** argv) {
    using namespace tundra;
    std::vector<std::string> words;
    for (int i = 1; i < argc; ++i) {
        const std::string_view word(argv[i]);
        const auto eq = word.find('=');
        const auto key = word.substr(0, eq);
        if (eq != word.npos && (key == "--native" || key == "--pack" || key == "--max-context" ||
                               key == "--context" || key == "--draft-model" || key == "--expert-profile" ||
                               key == "--kv" || key == "--kv-type")) {
            words.emplace_back(key);
            words.emplace_back(word.substr(eq + 1));
        } else words.emplace_back(word);
    }
    const auto run = [&](std::vector<std::string>& args) {
        std::vector<char*> translated{argv[0]};
        for (auto& arg : args) translated.push_back(arg.data());
        translated.push_back(nullptr);
        return tundra_qwen4_native_main(static_cast<int>(args.size()+1), translated.data());
    };
    auto value = [&](std::string_view key) -> std::string_view {
        auto it = std::find(words.begin(), words.end(), key);
        return it != words.end() && ++it != words.end() ? std::string_view(*it) : std::string_view{};
    };
    auto has = [&](std::string_view key) {
        return std::any_of(words.begin(), words.end(), [&](std::string_view w) {
            return w.substr(0, w.find('=')) == key;
        });
    };
    auto requested = [&](std::string_view flag, const char* suffix) {
        if (has(flag)) return true;
        for (auto prefix : {"TUNDRA_", "STRATA_"})
            if (const char* v = std::getenv((std::string(prefix) + suffix).c_str()); v && *v) return true;
        return false;
    };
    const auto model = value("--native"), pack = value("--pack"), draft = value("--draft-model");
    if ((model.empty() && pack.empty()) || has("--hy41-direct")) return run(words);
    const bool spec = requested("--specdec", "SPECDEC");
    const bool offload = requested("--offload", "OFFLOAD");
    const bool modular = spec || offload || requested("--parallel", "PARALLEL") ||
        requested("--tp", "TP") || requested("--ep", "EP") || requested("--cvec", "CVEC") ||
        requested("--expert-predictor", "EXPERT_PREDICTOR") || requested("--router-plugin", "ROUTER_PLUGIN") ||
        requested("--looped-adapter", "LOOPED_ADAPTER") || requested("--no-vision", "DISABLE") ||
        has("--no-tools") || has("--no-thinking") || has("--no-prompt-cache") ||
        has("--cvec-scale") || has("--cvec-layers") || has("--cvec-start") ||
        has("--cvec-gate") || has("--cvec-deadline") || has("--context") ||
        (!has("--max-context") && requested("--max-context", "MAX_CONTEXT"));
    if (!modular && (!has("--serve") || has("--draft") || has("--mtp") || has("--spec"))) return run(words);
    try {
        if (!model.empty()) {
            auto arch = core::read_gguf_architecture(model);
            if (arch && !adapters::Qwen4Adapter{}.probe_gguf(*arch, model)) return run(words);
        }
        std::vector<std::string_view> views(words.begin(), words.end());
        auto parsed = core::parse_cli(views, core::process_environment());
        if (!parsed.ok()) {
            for (const auto& err : parsed.errors) std::fprintf(stderr, "qwen4: %s\n", err.c_str());
            return 2;
        }
        auto& c = parsed.config;
        c.model_path = model.empty() ? pack : model;
        if (!draft.empty()) c.drafter_path = draft;
        if (c.tp_degree > 1 || c.ep_degree > 1)
            throw std::invalid_argument("only --tp 1 and --ep 1 are supported by the native runner");
        if (!c.expert_predictor_path.empty() || !c.router_plugin_spec.empty())
            throw std::invalid_argument("--expert-predictor and --router-plugin need an in-process modular host");
        // A profile can already contain native options. Do not let its
        // defaults shadow an explicit modular policy from the launcher.
        auto& a = parsed.passthrough;
        std::replace(a.begin(), a.end(), std::string("--context"), std::string("--max-context"));
        auto drop = [&](std::string_view key) {
            for (auto it = a.begin(); it != a.end();)
                if (*it == key) it = a.erase(it, it + std::min<std::ptrdiff_t>(2, a.end() - it));
                else ++it;
        };
        if (offload) {
            drop("--ple-io");
            std::erase(a, "--mmap-experts");
        }
        if (spec && c.specdec_kind != core::SpecDecKind::Auto) {
            drop("--draft");
            if (c.specdec_kind != core::SpecDecKind::MTP) drop("--mtp");
            if (c.specdec_kind != core::SpecDecKind::DFlash2) {
                drop("--draft-model");
                drop("--draft-tap");
                c.drafter_path.clear();
            }
            if (c.specdec_kind == core::SpecDecKind::Off) {
                drop("--lookup-max-t");
                drop("--suffix-draft");
            }
        }
        auto plan = adapters::qwen4_plan(c);
        auto args = adapters::qwen4_native_args(plan, std::move(a));
        return run(args);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "qwen4: %s\n", error.what());
        return 2;
    }
}
