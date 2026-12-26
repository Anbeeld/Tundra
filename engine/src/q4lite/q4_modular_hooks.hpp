// SPDX-License-Identifier: MIT
#pragma once

namespace strata::q4lite {
// POD so the independent C++17/CUDA engine does not need the modular build.
// Set once before graph capture. The owner outlives all captured graphs.
struct LayerHooks {
    void* user = nullptr;
    void (*predict)(void*, int, const float*, int, void*) = nullptr;
    void (*residual)(void*, int, float*, int, int, void*) = nullptr;
};
}
