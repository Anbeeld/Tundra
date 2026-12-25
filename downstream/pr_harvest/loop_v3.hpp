#pragma once
#include <string>

// A missing v3 mixer means identity. A partial mixer is a corrupt checkpoint.
// All rows share the same rank and the same fixed scratch space.
namespace strata::kernels::loop_v3 {
template<class Tensors>
bool absent(const Tensors& ts, const std::string& prefix) {
    auto it = ts.lower_bound(prefix);
    return it == ts.end() || it->first.compare(0, prefix.size(), prefix) != 0;
}

template<class Tensors>
bool valid(const Tensors& ts, int steps, int width, int max_rank) {
    auto vector_ok = [&](const std::string& name) {
        auto it = ts.find(name);
        return it != ts.end() && it->second.data.size() == static_cast<size_t>(width);
    };
    auto tables_ok = [&](const std::string& prefix, const char* left, const char* right) {
        int rows = 0, count = 0;
        for (auto stem : {left, right}) for (auto suffix : {"_pass", "_rem"}) {
            auto it = ts.find(prefix + stem + suffix);
            if (it == ts.end()) continue;
            const auto& shape = it->second.shape;
            if (shape.size() != 2 || shape[0] < 1 || shape[0] > 2147483647 || shape[1] != width ||
                (rows && rows != shape[0]) || it->second.data.size() != size_t(shape[0]) * width) return false;
            rows = int(shape[0]);
            ++count;
        }
        return count == 0 || count == 4;
    };
    const auto entry = ts.find("workspace_entry.entry_a");
    if (entry == ts.end() || entry->second.shape.size() != 2 ||
        entry->second.shape[0] < 1 || entry->second.shape[0] > max_rank) return false;
    // Both conditioning tables use the same slot indices. Reject mismatched
    // shapes before the loader folds the selected rows into each LoRA.
    for (const auto& [key, tensor] : ts) {
        constexpr char suffix[] = ".pass_delta";
        constexpr size_t n = sizeof(suffix) - 1;
        if (key.size() <= n || key.compare(key.size() - n, n, suffix)) continue;
        const auto other = ts.find(key.substr(0, key.size() - n) + ".rem_delta");
        if (other == ts.end() || tensor.shape.size() != 2 || tensor.shape[0] < 1 ||
            tensor.shape[0] > 2147483647 || tensor.shape[1] < 1 || tensor.shape[1] > max_rank ||
            tensor.shape != other->second.shape) return false;
    }
    if (!vector_ok("workspace_entry.g_state_base") || !vector_ok("workspace_entry.g_mix_base") ||
        !tables_ok("workspace_entry.", "g_state", "g_mix")) return false;
    int rank = 0;
    for (int i = 0; i < steps; ++i) {
        const auto prefix = "core_steps." + std::to_string(i) + ".mixer.";
        if (absent(ts, prefix)) continue;
        auto a = ts.find(prefix + "mix_a"), b = ts.find(prefix + "mix_b");
        if (a == ts.end() || b == ts.end() || !vector_ok(prefix + "norm.weight") ||
            !vector_ok(prefix + "gamma") || !vector_ok(prefix + "delta_kappa") ||
            !tables_ok(prefix, "gamma", "dkappa")) return false;
        const auto& shape = a->second.shape;
        const auto& out = b->second.shape;
        if (shape.size() != 2 || shape[0] < 1 || shape[0] > max_rank || shape[1] != width ||
            out.size() != 2 || out[0] != width || out[1] != shape[0] || (rank && rank != shape[0])) return false;
        rank = int(shape[0]);
    }
    return rank != 0;
}
}  // namespace strata::kernels::loop_v3
