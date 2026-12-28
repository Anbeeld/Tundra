#include "strata/platform/brand_env.hpp"
#include "strata/core/rtx30_firstuse.hpp"
#include "../../engine/src/dsv41/ds4_flow_limits.hpp"
#include <cassert>
#include <cstring>

#ifdef _WIN32
#define unsetenv(name) _putenv_s(name, "")
#define setenv(name, value, overwrite) _putenv_s(name, value)
#endif

static const char* early_setting = std::getenv("STRATA_EARLY");
static const char* early_rtx30_exact = std::getenv("STRATA_RTX30_Q4_EXACT");

int main() {
    assert(early_setting && !std::strcmp(early_setting, "current"));
    assert(early_rtx30_exact && !std::strcmp(early_rtx30_exact, "1"));
    // Startup TUNDRA_RTX30_Q4_EXACT=1 must alias to STRATA_RTX30_Q4_EXACT=1 before CUDA init
    // and enable CUDA_MODULE_LOADING=LAZY without being pre-clobbered by any static constructor.
    assert(std::getenv("CUDA_MODULE_LOADING") == nullptr);
    assert(strata::core::rtx30_apply_lazy_module_loading_for(true, true));
    assert(std::getenv("CUDA_MODULE_LOADING") && !std::strcmp(std::getenv("CUDA_MODULE_LOADING"), "LAZY"));

    // Explicit or pre-set CUDA_MODULE_LOADING=EAGER overrides LAZY.
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    assert(!strata::core::rtx30_apply_lazy_module_loading_for(true, true));
    assert(!std::strcmp(std::getenv("CUDA_MODULE_LOADING"), "EAGER"));

    // Branded sub-switch TUNDRA_RTX30_LAZY_MODULES=0 disables LAZY cleanly after import_brand_env().
    unsetenv("CUDA_MODULE_LOADING");
    setenv(STRATA_BRAND_PREFIX "RTX30_LAZY_MODULES", "0", 1);
    using namespace strata::platform;
    import_brand_env();
    assert(!strata::core::rtx30_apply_lazy_module_loading_for(true, true));
    assert(std::getenv("CUDA_MODULE_LOADING") == nullptr);
    unsetenv(STRATA_BRAND_PREFIX "RTX30_LAZY_MODULES");
    unsetenv("STRATA_RTX30_LAZY_MODULES");

    unsetenv(STRATA_BRAND_PREFIX "TEST");
    setenv("STRATA_OLD", "legacy", 1);
    for (int i = 0; i < 2; ++i)
        assert(!std::strcmp(brand_getenv("TEST", "OLD"), "legacy"));
    setenv(STRATA_BRAND_PREFIX "TEST", "0", 1);
    assert(!std::strcmp(brand_getenv("TEST", "OLD"), "0"));
    setenv("STRATA_TEST", "wrong", 1);
    setenv("DS4_AI_RUN", "0", 1);
    setenv("DS4_FLOW_COPY_DMA", "1", 1);
    assert(strata::ds4::flow_option("STRATA_DS4_FLOW_COPY_DMA", "DS4_FLOW_COPY_DMA"));
    setenv(STRATA_BRAND_PREFIX "DS4_AI_RUN", "1", 1);
    setenv(STRATA_BRAND_PREFIX "DS4_FLOW_COPY_DMA", "0", 1);
    import_brand_env();
    assert(strata::ds4::size_index_by_run());
    assert(!strata::ds4::flow_option("STRATA_DS4_FLOW_COPY_DMA", "DS4_FLOW_COPY_DMA"));
    assert(!std::strcmp(std::getenv("STRATA_TEST"), "0"));
    for (const char* blank : {"", "  ", "\t\r\n\v\f"}) {
        setenv("STRATA_KV_TYPE", "fp8", 1);
        setenv(STRATA_BRAND_PREFIX "KV_TYPE", blank, 1);
        import_brand_env();
        assert(!std::getenv(STRATA_BRAND_PREFIX "KV_TYPE"));
        assert(!std::strcmp(std::getenv("STRATA_KV_TYPE"), "fp8"));
        assert(!std::strcmp(brand_getenv("KV_TYPE", "KV_TYPE"), "fp8"));
    }
    setenv(STRATA_BRAND_PREFIX "KV_TYPE", "q4", 1);
    import_brand_env();
    assert(!std::strcmp(std::getenv("STRATA_KV_TYPE"), "q4"));
}
