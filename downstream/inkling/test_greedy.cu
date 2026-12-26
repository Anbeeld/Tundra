// MIT License, Copyright (c) 2026 alesha-pro
#include "ink_cuda.cuh"
#include "ink_topk.cuh"
#include "greedy.cuh"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

struct Row {
    float val[1];
    int idx[1], finite[1], k;
};

int main() {
    using namespace strata::ink;
    constexpr int V=200058;
    float* d=nullptr;
    INK_CK(cudaMalloc(&d,V*sizeof(float)));
    InkTopkScratch scratch;
    if (!scratch.ensure(1)) return 1;
    std::mt19937 rng(683);
    std::vector<float> x(V);
    for (int n=0;n<32;n++) {
        for (float& a:x) a=(int(rng()%8193)-4096)/4096.f;
        if (n==0) std::fill(x.begin(),x.end(),-3.f);
        if (n==1) { x[193]=4.f; x[V-1]=4.f; }
        if (n==2) { std::fill(x.begin(),x.end(),-1.f); x[42]=-0.f; x[87]=0.f; }
        if (n==3) x[V-1]=8.f;
        if (n==4 || n==5) x[n==4?67:68]=NAN;
        if (n==6 || n==7) x[n==6?134:135]=INFINITY;
        INK_CK(cudaMemcpy(d,x.data(),V*sizeof(float),cudaMemcpyHostToDevice));
        INK_CK(scratch.run(d,1,V,nullptr));
        INK_CK(cudaDeviceSynchronize());
        const auto winner=scratch.h_out[0];
        const bool finite=scratch.h_fin[0]!=0;
        Row row{};
        greedy_row(scratch,d,V,nullptr,row);
        if (row.k!=1 || row.finite[0]!=finite || row.idx[0]!=ink_topk_key_index(winner) ||
            row.val[0]!=ink_topk_key_value(winner)) return 2;
    }
    INK_CK(cudaFree(d));
    std::puts("PASS 32 greedy rows vs top-128 (ID, value, finite)");
}
