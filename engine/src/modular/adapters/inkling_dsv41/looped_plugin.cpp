// SPDX-License-Identifier: MIT
#include "looped_plugin.hpp"
#include <algorithm>
#include <atomic>
#include <stdexcept>
#ifdef SHUNTMOD_LOOPED_CUDA
#include "gguf_checkpoint.hpp"
#include "identity.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include <cuda_runtime_api.h>
#endif

namespace shuntmod::adapters {
using namespace plugins;
#ifdef SHUNTMOD_LOOPED_CUDA
namespace sk = strata::kernels;
namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
}
struct LoopedPlugin::Runtime {
    // The original Looped loader owns one global set of per-device stores.
    inline static std::atomic_flag occupied = ATOMIC_FLAG_INIT;
    static constexpr int max_rows = 2048;
    int width = 0, rows = 0, device = -1;
    float* anchor = nullptr;
    float* previous = nullptr;
    Runtime() {
        if (occupied.test_and_set()) throw std::runtime_error("a Looped session is already active");
        if (sk::loop_adapter().loaded()) {
            occupied.clear();
            throw std::runtime_error("a native Looped checkpoint is already active");
        }
    }
    ~Runtime() {
        ampere::looped::origin = {};
        int original = -1;
        cudaGetDevice(&original);
        if (device >= 0) cudaSetDevice(device);
        if (anchor) cudaFree(anchor);
        if (previous) cudaFree(previous);
        sk::loop_adapter_free();
        if (original >= 0) cudaSetDevice(original);
        occupied.clear();
    }
};
#else
struct LoopedPlugin::Runtime {};
#endif

LoopedPlugin::LoopedPlugin(const PluginCreateInfo& info) {
    if (!info.model || info.path.empty() || info.kind != PluginKind::LoopedAdapter)
        throw std::invalid_argument("a loop adapter and target geometry are required");
    ModuleManifest m;
    auto status = inspect_gguf_file(std::string(info.path), m);
    if (!status) throw std::invalid_argument(status.message);
    auto compatible = check_module_compatibility(m, ModuleKind::LoopedAdapter, *info.model);
    if (!compatible) throw std::invalid_argument(compatible.message);
    if (m.tensors.empty() || m.hidden_dim <= 0 || m.hidden_dim > 65536 || m.loop_max_passes > 8 ||
        info.device_count > 1 || (info.device_count && !info.device_ids))
        throw std::invalid_argument("expected a single-device Looped GGUF with 2 to 8 passes");
    max_passes_ = m.loop_max_passes < 0 ? 2 : int(m.loop_max_passes);
    plan_ = {int(m.loop_core_begin), int(m.loop_core_end), 2};
#ifdef SHUNTMOD_LOOPED_CUDA
    ampere::looped::Checkpoint checkpoint;
    auto file = checkpoint.unpack(std::string(info.path), m, max_passes_);
    runtime_ = std::make_unique<Runtime>();
    auto& r = *runtime_;
    check(cudaGetDevice(&r.device));
    if (info.device_count && info.device_ids[0] != r.device)
        throw std::invalid_argument("select the Looped device before attachment");
    std::string summary, err;
    if (!sk::loop_adapter_load(file, max_passes_, 0, m.layer_count, m.hidden_dim, 4, summary, err))
        throw std::runtime_error(err);
    ampere::looped::origin = {&sk::loop_adapter(), std::string(info.path)};
    r.width = int(m.hidden_dim) * 4;
    auto bytes = std::size_t(r.width) * Runtime::max_rows * sizeof(float);
    check(cudaMalloc(reinterpret_cast<void**>(&r.anchor), bytes));
    check(cudaMalloc(reinterpret_cast<void**>(&r.previous), bytes));
#else
    throw std::runtime_error("Looped requires the CUDA Flash-Next backend");
#endif
}
LoopedPlugin::~LoopedPlugin() = default;
LoopPlan LoopedPlugin::plan_loop(int requested) const noexcept {
    auto result = plan_;
    if (requested) result.passes = std::clamp(requested, 1, max_passes_);
    return result;
}
void LoopedPlugin::on_reset(std::size_t) {
#ifdef SHUNTMOD_LOOPED_CUDA
    runtime_->rows = 0;
#endif
}
void LoopedPlugin::on_block_residual(const LoopStep& s) {
    if (s.pass_count == 1 || s.block_idx < plan_.core_begin || s.block_idx >= plan_.core_end) return;
#ifdef SHUNTMOD_LOOPED_CUDA
    auto& r = *runtime_;
    if (s.dtype != kHiddenF32 || s.hidden_dim != r.width || !s.hidden_device_ptr ||
        s.num_tokens < 1 || s.num_tokens > Runtime::max_rows || s.pass_idx < 0 ||
        s.pass_idx >= s.pass_count || s.pass_count > max_passes_)
        throw std::invalid_argument("invalid Looped residual or pass");
    auto* x = static_cast<float*>(s.hidden_device_ptr);
    const auto bytes = std::size_t(r.width) * s.num_tokens * sizeof(float);
    auto stream = static_cast<cudaStream_t>(s.cuda_stream);
    const int block = s.block_idx - plan_.core_begin;
    if (!s.pass_idx) {
        if (!block) {
            check(cudaMemcpyAsync(r.anchor, x, bytes, cudaMemcpyDeviceToDevice, stream));
            r.rows = s.num_tokens;
        }
        return;
    }
    if (r.rows != s.num_tokens) throw std::logic_error("missing Looped anchor for this chunk");
    if (!block) {
        check(cudaMemcpyAsync(r.previous, x, bytes, cudaMemcpyDeviceToDevice, stream));
        sk::loop_workspace_entry(r.anchor, r.previous, x, s.pass_idx - 1, s.num_tokens, stream);
    }
    sk::loop_cross_pass_mixer(x, r.previous, x, s.pass_idx - 1, block, s.num_tokens, stream);
#endif
}
bool register_looped_plugin(PluginRegistry& registry) {
    return registry.add(PluginKind::LoopedAdapter, "looped",
        [](const PluginCreateInfo& info, std::string& error) -> std::unique_ptr<IPlugin> {
            try { return std::make_unique<LoopedPlugin>(info); }
            catch (const std::exception& e) { error = e.what(); return {}; }
        });
}
namespace {
const bool registered = register_looped_plugin(PluginRegistry::global());
}
} // namespace shuntmod::adapters
