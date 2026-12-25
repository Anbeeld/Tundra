#include "strata/platform/brand_env.hpp"
#include <cassert>
#include <cstring>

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
    import_brand_env();
    assert(!std::strcmp(std::getenv("STRATA_TEST"), "0"));
}
