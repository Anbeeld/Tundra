#include "ds4_flow_limits.hpp"
#include <cassert>
using namespace strata::ds4;
int main() {
    using strata::ds4::explicitly_enabled;
    assert(explicitly_enabled("1"));
    for (const char* v : {"0", "", "1x", " 1", "2"}) assert(!explicitly_enabled(v));
    assert(!explicitly_enabled(nullptr));
    for(int rows:{16,32,64,96,128}) for(long long ss:{65536,262208,1048640})
        for(long long keys:{1,31,32,63,64,65,8192,65536,1048576,1}) {
            auto s=index_slab(rows,ss,keys,8192);
            assert(s.rows>=rows && s.rows<=128 && s.rows*s.stride<=rows*ss);
            assert(s.stride>=std::min(ss,std::max(keys,8192LL)));
        }
    assert(index_slab(32,1048640,512,0).rows==128);
    assert(index_slab(32,1048640,1048576,0).rows==32);
    assert(!contiguous_copy_dma(false,false,1,1));
    assert(!contiguous_copy_dma(true,true,2,1));
    assert(!contiguous_copy_dma(true,true,1,2));
    assert(contiguous_copy_dma(false,true,1,1));
}
