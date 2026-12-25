// Standalone: nvcc -std=c++20 -arch=sm_86 -O3 -Iengine/include -Xcompiler=-ffunction-sections
// -Xlinker=--gc-sections -Xptxas=-v engine/src/dsv41/q8_mv_tc_test.cu
#include "ds4_gguf.cu"
#include <random>
#include <vector>
using namespace strata::ds4::gguf;
#define CHECK(x) do { auto rc=(x); if(rc!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(rc)); exit(2);} } while(0)
template<class T> T* alloc(size_t n) {
    T* p;
    CHECK(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}
int main() {
    setenv("STRATA_DS4_Q8MV_TC","1",1);
    if (!q8_tc_dev()) return 77;
    std::mt19937 rng(42);
    int tested=0, tc=0;
    for (int n : {37,4097}) for (int k : {1280,1312}) for(int offset : {0,2,4}) {
        size_t ld=(k/32)*34;
        auto w=alloc<unsigned char>(n*ld+16);
        auto x=alloc<int8_t>(16*k);
        auto d=alloc<float>(16*k/32);
        auto bias=alloc<float>(n);
        auto y=alloc<float>(16*(n+1)), ref=alloc<float>(16*(n+1));
        for(size_t i=0;i<n*ld;i++) w[offset+i]=rng();
        for(size_t i=0;i<n*ld;i+=34) *(__half*)(w+offset+i)=__float2half((1+rng()%1100)*0.00013f);
        for(int i=0;i<16*k;i++) x[i]=rng();
        for(int i=0;i<16*k/32;i++) d[i]=(rng()%999)*0.00017f;
        for(int i=0;i<n;i++) bias[i]=i*0.017f;
        for(int c : {1,2,3,4,5,8,9,16}) {
            BfJobs J{};
            auto& j=J.j[0];
            j={w+offset,ld,nullptr,0,ref,size_t(n+1),bias,0.71f,k,n,c,x,d};
            bool vec=!(ld%4 || offset%4);
            bool eligible=q8_tc_ok(J,1);
            if(eligible!=(c>=3 && offset==0 && k%256==0)) return 3;
            tc+=eligible;
            q8_mv_kernel<16,false><<<(n+kWarps-1)/kWarps,kThreads>>>(J);
            j.y=y;
            mv_set(2,J,1,n,c,vec,nullptr);
            CHECK(cudaDeviceSynchronize());
            for(int a=0;a<c;a++) if(memcmp(y+a*(n+1),ref+a*(n+1),n*4)) {
                fprintf(stderr,"mismatch n=%d k=%d offset=%d c=%d\n",n,k,offset,c);
                return 1;
            }
            tested++;
        }
        CHECK(cudaFree(w)); CHECK(cudaFree(x)); CHECK(cudaFree(d));
        CHECK(cudaFree(bias)); CHECK(cudaFree(y)); CHECK(cudaFree(ref));
    }
    printf("bitwise PASS %d cases, %d TC\n",tested,tc);
}
