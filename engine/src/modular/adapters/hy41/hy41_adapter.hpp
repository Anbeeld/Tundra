// SPDX-License-Identifier: MIT
#pragma once
#include "tundra/core/model_adapter.hpp"

namespace tundra::adapters {
class Hy41Adapter final : public core::IModelAdapter {
public:
    core::ModelCapabilities capabilities() const noexcept override;
    bool probe_gguf(std::string_view arch, std::string_view path) const override;
    std::unique_ptr<core::IModelSession> create_session(const core::RuntimeContext&) override;
    // Family-specific request without changing the shared ExecutionConfig ABI.
    // An empty selection inherits the environment; "auto" forces the preset.
    std::unique_ptr<core::IModelSession> create_session(const core::RuntimeContext&, std::string_view kv_type);
};
} // namespace tundra::adapters
