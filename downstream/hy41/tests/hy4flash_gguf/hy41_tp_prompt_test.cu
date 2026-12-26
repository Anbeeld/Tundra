// SPDX-License-Identifier: MIT
// Compare the TP prompt readers, packed input and bank mapping with
// the independent unsharded reader for identical physical weights.
#include "own/hy41_moe.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::hy41_flash;
using namespace strata::hy41_flash::sm86;

static void checked(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class T> struct Device {
    T* p{};
    explicit Device(size_t n) { checked(cudaMalloc(&p,n*sizeof(T))); }
    explicit Device(const std::vector<T>& v): Device(v.size()) {
        checked(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    Device(const Device&)=delete;
    ~Device() { cudaFree(p); }
};

int main() {
#ifdef _WIN32
    _putenv_s("STRATA_HY41_MOE_TC","int8");
#else
    setenv("STRATA_HY41_MOE_TC","int8",1);
#endif
    constexpr int rows=257, slots=3, size=rows*K*D;
    std::mt19937 rng(377);
    auto weights=[&](int type) {
        std::vector<unsigned char> a(bytes(type)*slots+2);
        for (auto& b:a) b=static_cast<unsigned char>(rng());
        for (size_t at=0;at<slots*bytes(type);at+=block_bytes(type)) {
            if (type==11) a[at+109]=0x10;
            else a[at+1]=a[at+3]=0x08;
        }
        return a;
    };
    auto wg=weights(11),wu=weights(11),wd=weights(12);
    std::vector<float> x(rows*D),ref(size),out(size);
    for (float& v:x) v=(int(rng()%1024)-512)/512.f;
    std::vector<int> ids(rows*K),map(E,-1);
    for (int i=0;i<rows*K;++i) ids[i]=(i%K+i/K)%19;
    for (int i=0;i<slots;++i) map[i*4]=slots-1-i;
    Device<int> routed(ids),slot(map);
    Device<float> input(x),result(size);
    Device<unsigned char> work(scratch(rows)),packed(rows*tp_input_bytes);
    cudaStream_t stream;
    checked(cudaStreamCreate(&stream));
    pack_tp_prompt(input.p,packed.p,rows,stream);
    for (int offset:{0,2}) {
        auto shifted=[&](const std::vector<unsigned char>& src) {
            std::vector<unsigned char> image(src.size());
            std::copy(src.begin(),src.end()-2,image.begin()+offset);
            return image;
        };
        Device<unsigned char> gate(shifted(wg)),up(shifted(wu)),down(shifted(wd));
        ExpertGroup planes{gate.p+offset,bytes(11),up.p+offset,bytes(11),down.p+offset,bytes(12)};
        auto fetch=[&](std::vector<float>& dst) {
            checked(cudaMemcpyAsync(dst.data(),result.p,size*4,cudaMemcpyDeviceToHost,stream));
            checked(cudaStreamSynchronize(stream));
        };
        checked(cudaMemsetAsync(result.p,0,size*4,stream));
        run(planes,11,12,input.p,routed.p,slot.p,result.p,rows,10.f,work.p,stream);
        fetch(ref);
        if (std::none_of(ref.begin(),ref.end(),[](float x){return std::isfinite(x) && x!=0.f;}))
            throw std::runtime_error("empty reference");
        for (bool encoded:{false,true}) {
            checked(cudaMemsetAsync(result.p,0,size*4,stream));
            run_tp(planes,11,12,encoded ? reinterpret_cast<float*>(packed.p) : input.p,
                   routed.p,slot.p,result.p,rows,10.f,work.p,stream,D,encoded);
            fetch(out);
            if (ref!=out) throw std::runtime_error("TP prompt mismatch");
        }
        std::printf("Q3_K / Q4_K offset=%d direct and packed match %d outputs\n",offset,size);
    }
    checked(cudaStreamDestroy(stream));
}
