// SPDX-License-Identifier: MIT
#pragma once
#include "glimmer_adapter.hpp"

namespace shuntmod::adapters {

class NanoAdapter final : public core::IModelAdapter {
public:
    core::ModelCapabilities capabilities() const noexcept override;
    bool probe_gguf(std::string_view arch, std::string_view path) const override;
    AdapterPlan plan(const core::RuntimeContext&) const;
    std::unique_ptr<core::IModelSession> create_session(const core::RuntimeContext&) override;
};

} // namespace shuntmod::adapters
