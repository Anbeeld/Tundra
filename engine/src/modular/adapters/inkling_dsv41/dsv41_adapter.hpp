// SPDX-License-Identifier: MIT
#pragma once
#include "tundra/core/model_adapter.hpp"

namespace tundra::adapters {
class DeepSeekV41Adapter final : public core::IModelAdapter {
public:
    core::ModelCapabilities capabilities() const noexcept override;
    bool probe_gguf(std::string_view arch, std::string_view path) const override;
    std::unique_ptr<core::IModelSession> create_session(const core::RuntimeContext&) override;
};
} // namespace tundra::adapters
