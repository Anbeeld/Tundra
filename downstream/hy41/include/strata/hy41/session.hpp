// SPDX-License-Identifier: MIT
#pragma once
#include "strata/hy41/hooks.hpp"
#include "strata/hy41/presets.hpp"

namespace strata::hy41_flash {
// In-process entry to the same cache, drafter and verifier as --serve. The
// caller supplies token IDs, not protocol lines, and owns every callback.
struct SessionPort {
    virtual ~SessionPort() = default;
    virtual bool next(std::vector<int32_t>& prompt) = 0;
    virtual void token(int32_t id) = 0;
    virtual bool cancelled() = 0;
    bool cache_prompt = true;
    Hooks hooks;
    Settings settings;
};
int run_session(int argc, char** argv, SessionPort& port);
} // namespace strata::hy41_flash
