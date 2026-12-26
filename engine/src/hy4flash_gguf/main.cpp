// Standalone CLI entry point for strata-hy4 (Hy4.1-Flash unified NVIDIA CUDA + CPU GGUF engine).
#include "strata/hy4flash_gguf/engine.hpp"
#ifdef SHUNTMOD_HAVE_MODULAR_HY41
#include "shuntmod/core/adapter_registry.hpp"
SHUNTMOD_USE_ADAPTER(hy41)
#endif

#include <cstdio>
#include <cstring>

#ifndef STRATA_ENGINE_VERSION
#define STRATA_ENGINE_VERSION "0.1.95"
#endif

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--version") == 0) {
            std::printf("strata-hy4 %s\n", STRATA_ENGINE_VERSION);
            return 0;
        }
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("usage: strata-hy4 --native MODEL.gguf [--pack PACK_DIR | --hy41-direct [--tp 1|2|4]] [--cvec FILE --cvec-scale N --cvec-layers FIRST:LAST] [--context N] [--expert-vram GIB] [--vision-shard MMPROJ.gguf] [--vision-mode cpu|gpu] [--draft dfly2.1 --draft-model DFLY.gguf] [--serve]\n");
            return 0;
        }
    }
#ifdef SHUNTMOD_HAVE_HY41
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--hy41-direct")) return strata::hy41_flash::run(argc, argv);
#endif
    return strata::hy4_flash::run(argc, argv);
}
