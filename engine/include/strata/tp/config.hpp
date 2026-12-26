// SPDX-License-Identifier: MIT
#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace strata::tp {
namespace detail {
inline int configured_size = 0;

inline int parse_size(std::string_view value) {
    if (value == "1") return 1;
    if (value == "2") return 2;
    if (value == "4") return 4;
    throw std::invalid_argument("--tp / STRATA_TP / SHUNTMOD_TP must be 1, 2 or 4");
}

inline int environment_size(int fallback = 1) {
    if (const char* v = std::getenv("STRATA_TP")) return parse_size(v);
    if (const char* v = std::getenv("SHUNTMOD_TP")) return parse_size(v);
    return fallback;
}
}  // namespace detail

// Call once before starting workers. Consumes the engine flag so model
// parsers never have to recognize it. Direct library users can use the env.
void configure(int& argc, char** argv);

// Adapters may supply a legacy rank count before worker startup.
// Explicit --tp (including --tp 1) and global environment settings win.
inline void set_model_default(std::string_view ranks) {
    if (!detail::configured_size)
        detail::configured_size = detail::environment_size(detail::parse_size(ranks));
}

inline int world_size() {
    return detail::configured_size ? detail::configured_size : detail::environment_size();
}

inline bool enabled() { return world_size() > 1; }
}  // namespace strata::tp

namespace shuntmod { namespace tp = ::strata::tp; }
