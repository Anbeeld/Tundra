// Direct launches also need aliases before static configuration snapshots.
#include "../../engine/include/strata/platform/brand_env.hpp"

#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((constructor(101))) static void initialize_brand_env() {
    strata::platform::import_brand_env();
}
#else
namespace {
struct BrandStartup {
    BrandStartup() { strata::platform::import_brand_env(); }
} startup;
}
#endif
