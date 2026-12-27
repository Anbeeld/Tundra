// SPDX-License-Identifier: MIT
#include "session.hpp"
#include "../../../../include/strata/platform/product.hpp"
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
        std::puts(TUNDRA_PRODUCT "-glimmer-sm86 " TUNDRA_PRODUCT_VERSION);
        return 0;
    }
    return glimmer::runner_main(argc, argv);
}
