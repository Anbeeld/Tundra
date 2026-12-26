// Direct launches also need aliases before static configuration snapshots.
#include "../../engine/include/strata/platform/brand_env.hpp"

#if defined(__GNUC__) && !defined(_WIN32)
__attribute__((constructor(101))) static void initialize_brand_env() {
    strata::platform::import_brand_env();
}
#else
#ifdef _MSC_VER
// Import before ordinary user initializers, independent of object link order.
#pragma warning(disable : 4073)
#pragma init_seg(lib)
#endif
namespace {
struct BrandStartup {
    BrandStartup() { strata::platform::import_brand_env(); }
} startup;
}
#endif
