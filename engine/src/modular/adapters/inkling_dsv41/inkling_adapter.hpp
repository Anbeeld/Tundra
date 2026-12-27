// SPDX-License-Identifier: MIT
#pragma once
#include "shuntmod/core/model_adapter.hpp"

namespace shuntmod::adapters {
class InklingAdapter final : public core::IModelAdapter {
public:
    core::ModelCapabilities capabilities() const noexcept override;
    static bool native_bank(const core::ExecutionConfig&);
    bool probe_gguf(std::string_view arch, std::string_view path) const override;
    std::unique_ptr<core::IModelSession> create_session(const core::RuntimeContext&) override;
};
} // namespace shuntmod::adapters
