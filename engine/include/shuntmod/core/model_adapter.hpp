// shuntmod v2 core contract: what a model family implements to plug into the
// modular engine. Frozen Wave 1 ABI, see execution_config.hpp for the data types.
#pragma once
#include "shuntmod/core/execution_config.hpp"

namespace shuntmod::core {

class IModelSession {
public:
    virtual ~IModelSession() = default;
    virtual bool prefill(const int32_t* tokens, std::size_t count) = 0;
    virtual int32_t decode_step(std::vector<int32_t>* accepted_out = nullptr) = 0;
    virtual void reset_kv(std::size_t keep_prefix = 0) = 0;
};

class IModelAdapter {
public:
    virtual ~IModelAdapter() = default;
    virtual ModelCapabilities capabilities() const noexcept = 0;
    virtual bool probe_gguf(std::string_view gguf_arch, std::string_view model_path) const = 0;
    virtual std::unique_ptr<IModelSession> create_session(const RuntimeContext& ctx) = 0;
};

} // namespace shuntmod::core
