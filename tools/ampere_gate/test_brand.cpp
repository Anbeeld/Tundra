#include "strata/platform/brand_env.hpp"
#include "../../engine/src/dsv41/ds4_flow_limits.hpp"
#include <cassert>
#include <cstring>

#ifdef _WIN32
#define unsetenv(name) _putenv_s(name, "")
#define setenv(name, value, overwrite) _putenv_s(name, value)
#endif

static const char* early_setting = std::getenv("STRATA_EARLY");

int main() {
    assert(early_setting && !std::strcmp(early_setting, "current"));
    using namespace strata::platform;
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
}
