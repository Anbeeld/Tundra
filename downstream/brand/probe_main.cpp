// SPDX-License-Identifier: MIT
#include "../../engine/include/strata/platform/product.hpp"
#include <cstdio>
#include <cstring>

int tundra_probe_main(int argc, char** argv);

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
        std::puts(TUNDRA_PROBE_NAME " " TUNDRA_PRODUCT_VERSION);
        return 0;
    }
    return tundra_probe_main(argc, argv);
}
