// SPDX-License-Identifier: MIT
#include "strata/tp/config.hpp"

namespace strata::tp {
void configure(int& argc, char** argv) {
    int pos = 0;
    int size = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--") break;
        if (arg != "--tp") continue;
        if (pos) throw std::invalid_argument("specify --tp only once");
        if (i + 1 >= argc) throw std::invalid_argument("--tp requires a rank count");
        pos = i;
        size = detail::parse_size(argv[++i]);
    }
    detail::configured_size = pos ? size : detail::environment_size(0);
    if (pos) {
        argc -= 2;
        for (int i = pos; i < argc; ++i) argv[i] = argv[i + 2];
        argv[argc] = nullptr;
    }
}
}  // namespace strata::tp
