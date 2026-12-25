#include "hc_q8_bigblk.hpp"
#include <cstdio>
using namespace strata::kernels;
using bigblk::accepts;
using bigblk::switches;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d\n", __LINE__); return 1; } } while (0)

int main() {
    CHECK(!switches(nullptr, nullptr, nullptr, nullptr, nullptr));
    CHECK(!switches("10", "1", "0", "0", "0"));
    CHECK(switches("1", nullptr, nullptr, nullptr, nullptr));
    CHECK(switches("1", "1", "0", "0", "0"));
    CHECK(!switches("1", "2", "0", "0", "0"));
    CHECK(!switches("1", "0", "0", "0", "0"));
    CHECK(!switches("1", "1", "1", "0", "0"));
    CHECK(!switches("1", "1", "0", "2", "0"));
    CHECK(!switches("1", "1", "0", "0", "1"));
    alignas(16) float f[32]{};
    alignas(16) uint8_t bytes[128]{};
    unsigned count = 0;
    FusedGrArgs a[8];
    for (auto& x : a) {
        x.R = x.w_norm = f;
        x.lo = x.mixed = x.rs = f;
        x.q8_down = bytes;
        x.q8_up = bytes + 16;
        x.q8_mixed = bytes + 32;
        x.q8_cnt = &count;
    }
    for (int i = 1; i <= 8; ++i) CHECK(accepts(a, i, f));
    CHECK(!accepts(a, 0, f) && !accepts(a, 9, f) && !accepts(nullptr, 1, f));
    CHECK(!accepts(a, 8, f + 1));
    a[1].q8_mixed = nullptr;
    CHECK(!accepts(a, 2, f));
    a[1] = a[0];
    a[1].q8_up = bytes + 48;
    CHECK(!accepts(a, 2, f));
    a[1] = a[0];
    a[1].eps *= 2;
    CHECK(!accepts(a, 2, f));
    a[0].apply = true;
    CHECK(!accepts(a, 1, f));
    a[0].R_out = f;
    a[0].bo_prev = f;
    a[0].inj_prev = f + 4;
    CHECK(accepts(a, 1, f) && !accepts(a, 2, f));
    a[0].q8_inject = bytes + 48;
    CHECK(!accepts(a, 1, f));
    a[0].inject_out = f + 4;
    CHECK(!accepts(a, 1, f));
    a[0].inject_out = f + 8;
    CHECK(accepts(a, 1, f));
    a[0].q8_cnt = nullptr;
    CHECK(!accepts(a, 1, f));
}
