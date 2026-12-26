// MIT License, Copyright (c) 2026 alesha-pro
#include "lookup.hpp"
#include <cassert>
struct Tree {
    int M=0, tok[8]{}, parent[8]{}, depth[8]{};
    void build() {
        assert(M>=2 && M<=8);
        for (int i=0;i<M;i++) assert(parent[i]==i-1 && depth[i]==i);
    }
};
int main() {
    using strata::ink::lookup::propose;
    Tree t;
    std::vector<int32_t> h{9,1,2,3,4,5,6,7,8,9,1,2};
    assert(propose(h,12,3,10,t,false) && t.M==8 && t.tok[1]==4);
    assert(propose(h,12,3,1,t,false) && t.M==2);
    assert(!propose(h,12,3,0,t,false));
    assert(!propose(h,2,3,7,t,false) && h.size()==3);
    assert(!propose(h,10,3,7,t,false));
    h={1,2,3,4,1,2,3,5,1,2};
    assert(propose(h,10,3,7,t,false) && t.tok[1]==5 && t.M==4);
    h={9,1,2,3,4,1,2,3,5,9,1,2};
    assert(propose(h,12,3,7,t,false) && t.tok[1]==4);
    h={1,2,3,-1,1,2};
    assert(!propose(h,6,3,7,t,false));
    h={7,7,7};
    assert(propose(h,3,7,7,t,false) && t.M==2 && t.tok[1]==7);
    std::puts("PASS prefix lookup (tie, longest, rollback, gaps, room, overlap)");
}
