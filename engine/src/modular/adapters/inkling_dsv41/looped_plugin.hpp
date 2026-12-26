// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/plugins/plugin_api.hpp"

namespace shuntmod::adapters {
class LoopedPlugin final : public plugins::ILoopedAdapterPlugin {
    struct Runtime;
    std::unique_ptr<Runtime> runtime_;
    plugins::LoopPlan plan_;
    int max_passes_;
public:
    explicit LoopedPlugin(const plugins::PluginCreateInfo&);
    ~LoopedPlugin() override;
    std::string_view name() const noexcept override { return "looped"; }
    plugins::LoopPlan plan_loop(int requested_passes) const noexcept override;
    // Invoke before each core block. The incoming four-stream residual on
    // entry to pass p>0 is the previous pass's exit, not the original anchor.
    void on_block_residual(const plugins::LoopStep&) override;
    void on_reset(std::size_t) override;
};
bool register_looped_plugin(plugins::PluginRegistry& registry);
} // namespace shuntmod::adapters
