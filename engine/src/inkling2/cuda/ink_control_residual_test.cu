#include "ink_rtx5090_bspec_kernels.cuh"
#include "strata/kernels/control_bank.cuh"
#include <cstdio>
#include <cstring>
#include <random>

using namespace strata::ink;

template<class T> static T* managed(int n) {
    T* p;
    INK_CK(cudaMallocManaged(&p, size_t(n)*sizeof(T)));
    return p;
}

// Compare mixed launches with the regular fused add on the same rows. Slot IDs
// are permuted. Poisoned scratch must never reach a disabled slot.
int main() {
    constexpr int D=kInkHidden, B=4, N=4*B;
    auto* pairs=managed<float>(N*kInkTopK*D);
    auto* taps=managed<float>(4*D);
    auto* h0=managed<float>(B*3*D);
    auto* h1=managed<float>(B*3*D);
    auto* stage=managed<float>(N*kInkSconvCh);
    auto* base=managed<float>(N*D);
    auto* mix=managed<float>(N*D);
    auto* pending=managed<float>(N*D);
    auto* dir=managed<float>(D);
    auto* slots=managed<int>(N);
    auto* enabled=managed<int>(B);
    std::mt19937 rng(312);
    auto fill=[&](float* p, int n) {
        for (int i=0; i<n; ++i) p[i]=(int(rng()%2001)-1000)*0.00091f;
    };
    fill(pairs,N*kInkTopK*D);
    fill(taps,4*D);
    for (int i=0;i<D;++i) dir[i]=(i==0);
    int checked=0;
    for (int k : {1,2,4}) for (int flip : {0,1}) {
        const int rows=B*k;
        for (int b=0;b<B;++b) enabled[b]=(b%2)^flip;
        for (int m=0;m<rows;++m) slots[m]=(m/k+1)%B;
        fill(h0,B*3*D);
        std::memcpy(h1,h0,B*3*D*sizeof(float));
        fill(base,rows*D);
        std::memcpy(mix,base,rows*D*sizeof(float));
        std::memset(pending,0xff,rows*D*sizeof(float));
        float first[N];
        for (int m=0;m<rows;++m) first[m]=mix[m*D];
        dim3 g((D+255)/256,rows);
        if (k==1) {
            k_ink_moe_reduce8_sconv_batched<<<g,256>>>(pairs,taps,h0,slots,base,B,nullptr,nullptr);
            k_ink_moe_reduce8_sconv_batched<<<g,256>>>(pairs,taps,h1,slots,mix,B,pending,enabled);
        } else {
            rtx5090::k_ink_sconv4_bspec<<<g,256>>>(pairs,taps,h0,slots,base,stage,0,rows,D,k,true,nullptr,nullptr);
            rtx5090::k_ink_sconv4_bspec<<<g,256>>>(pairs,taps,h1,slots,pending,stage,0,rows,D,k,false,mix,enabled);
        }
        strata::kernels::control_project<<<rows,256>>>(pending,dir,D,1,1,enabled,slots,0,1,D);
        k_ink_add_pending<<<g,256>>>(mix,pending,slots,enabled);
        INK_CK(cudaDeviceSynchronize());
        if (std::memcmp(h0,h1,B*3*D*sizeof(float))) return 2;
        for (int m=0;m<rows;++m) {
            if (enabled[slots[m]]) {
                if (mix[m*D]!=first[m]) return 3;
                for (int i=0;i<D;++i) if (!std::isfinite(mix[m*D+i])) return 4;
            } else if (std::memcmp(base+m*D,mix+m*D,D*sizeof(float))) return 5;
            ++checked;
        }
    }
    for (auto* p : {pairs,taps,h0,h1,stage,base,mix,pending,dir}) INK_CK(cudaFree(p));
    INK_CK(cudaFree(slots));
    INK_CK(cudaFree(enabled));
    std::printf("PASS mixed residuals and history: %d rows\n",checked);
}
