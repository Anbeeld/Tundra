// Native engine entry point for the hy_v4_flash GGUF architecture.
#pragma once

#include <cstdlib>
#include <stdexcept>

#ifdef TUNDRA_HAVE_HY41
namespace strata::hy41_flash { int run(int argc, char** argv); }
#endif

namespace strata::hy4_flash {

// Both Hy4 engines use GPU doorbell waiters. Loading a masked/window kernel
// while a spin-wait kernel is live can deadlock. Scope EAGER to Hy4 startup
// and execution, never to the process just because this engine is linked.
class ScopedEagerCudaModules {
    static constexpr const char* key = "CUDA_MODULE_LOADING";
    bool changed_ = false;
    bool was_empty_ = false;
public:
    ScopedEagerCudaModules() {
        const char* old = std::getenv(key);
        if (old && *old) return;
        was_empty_ = old != nullptr;
#if defined(_WIN32)
        const int rc = _putenv_s(key, "EAGER");
#else
        const int rc = setenv(key, "EAGER", was_empty_ ? 1 : 0);
#endif
        if (rc != 0) throw std::runtime_error("cannot set CUDA_MODULE_LOADING");
        changed_ = true;
    }
    ScopedEagerCudaModules(const ScopedEagerCudaModules&) = delete;
    ScopedEagerCudaModules& operator=(const ScopedEagerCudaModules&) = delete;
    ~ScopedEagerCudaModules() {
        if (!changed_) return;
#if defined(_WIN32)
        _putenv_s(key, "");
#else
        if (was_empty_) setenv(key, "", 1);
        else unsetenv(key);
#endif
    }
};

/// The engine's command line (strata's own flag names where they mean the same thing). Returns the process exit
/// code. Build-guarded: `strata` only calls this when STRATA_HAVE_HY4_FLASH is defined.
int run(int argc, char** argv);

}  // namespace strata::hy4_flash
