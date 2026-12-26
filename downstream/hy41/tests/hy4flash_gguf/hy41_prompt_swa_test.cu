// SPDX-License-Identifier: MIT
// The two prompt layouts must agree with a causal CPU attention reference
// at ring startup and wrap, including the final partial GEMM tile.
#include "prompt_swa.cuh"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::hy41_flash;
namespace sw = strata::hy41_flash::peer::prompt_swa;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

template<class T> struct Buffer {
    T* p{};
    explicit Buffer(size_t n) { check(cudaMalloc(&p,n*sizeof(T))); }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&)=delete;
    ~Buffer() { cudaFree(p); }
};

static void verify(int base,int rows,bool use_sink) {
    constexpr int h=2, mask=4095;
    const int plane=h*rows;
    std::vector<signed char> lat(544*(mask+1));
    std::vector<__half> pe(64*(mask+1)),kb(512*192*h),vb(256*512*h);
    std::vector<float> q(plane*256),rot(plane*64),sinks{1.f,-2.f},host(plane*256);
    auto value=[](int slot,int j) { return ((slot*13+j*5)%31-15)/16.f; };
    auto key=[](int g,int j){ return (j*3+43*g)%512; };
    auto projected=[](int g,int j){ return (j*5+87*g)%512; };
    for (int i=0;i<=mask;++i) {
        for (int j=0;j<512;++j) lat[i*544+j]=int(16*value(i,j));
        const __half scale=__float2half(1.f/16);
        for (int j=0;j<16;++j) std::memcpy(&lat[i*544+512+2*j],&scale,2);
        for (int j=0;j<64;++j) pe[i*64+j]=__float2half(value(i,2*j));
    }
    for (int g=0;g<h;++g) {
        for (int j=0;j<192;++j) kb[(g*512+key(g,j))*192+j]=__float2half(1.f);
        for (int j=0;j<256;++j) vb[(g*256+j)*512+projected(g,j)]=__float2half(1.f);
    }
    for (int i=0;i<plane;++i) {
        for (int j=0;j<256;++j) q[i*256+j]=value(i,j+9);
        for (int j=0;j<64;++j) rot[i*64+j]=value(i,3*j);
    }
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    const size_t room=std::max(sw::expanded_floats(h,rows),size_t(plane)*3072);
    Buffer<float> arena(room), sink(sinks);
    Buffer<signed char> ring(lat);
    Buffer<__half> rpe(pe),k(kb),v(vb),scratch(1<<20),ws(1<<22);
    float* const rope=arena.p+256*plane;
    float* const output=rope+64*plane;
    float* const qa=arena.p+576*plane;
    const auto* bias=use_sink ? sink.p : nullptr;
    pgemm::DenseGemm gemm;
    std::string error;
    if (!gemm.init_external(stream,scratch.p,1<<20,ws.p,1<<23,error)) throw std::runtime_error(error);
    for (bool expanded:{false,true}) {
        check(cudaMemcpyAsync(arena.p,q.data(),q.size()*4,cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(rope,rot.data(),rot.size()*4,cudaMemcpyHostToDevice,stream));
        if (expanded) {
            sw::expanded(gemm,arena.p,rope,ring.p,rpe.p,base,mask,h,rows,bias,k.p,1,v.p,1,output,stream);
        } else {
            if (!sw::product<192,512>(gemm,arena.p,k.p,1,h,rows,qa,scratch.p,1<<21,stream) ||
                !sw::apply(gemm,arena.p,room,qa,rope,ring.p,rpe.p,base,mask,h,rows,bias,v.p,1,output,stream,true))
                throw std::runtime_error("prompt GEMM failed");
        }
        check(cudaMemcpyAsync(host.data(),output,host.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        double worst=0.;
        for (int t:{0,1,127,255,256,rows-1}) for (int g=0;g<h;++g) {
            const int row=t*h+g;
            double sum=use_sink ? std::exp(double(sinks[g])) : 0.;
            double expected[256]{};
            for (int p=std::max(0,base+t-511);p<=base+t;++p) {
                const int slot=p&mask;
                double dot=0.;
                for (int j=0;j<192;++j) dot+=q[row*256+j]*value(slot,key(g,j));
                for (int j=0;j<64;++j) dot+=rot[row*64+j]*value(slot,2*j);
                const double weight=std::exp(dot/16.);
                sum+=weight;
                for (int j=0;j<256;++j) expected[j]+=weight*value(slot,projected(g,j));
            }
            for (int j=0;j<256;++j) {
                const double diff=std::abs(expected[j]/sum-host[row*256+j]);
                if (!(diff<0.0006)) throw std::runtime_error("prompt reference mismatch");
                worst=std::max(worst,diff);
            }
        }
        std::printf("expanded=%d base=%d rows=%d sink=%d max_abs=%.8g\n",expanded,base,rows,use_sink,worst);
    }
    check(cudaStreamDestroy(stream));
}

int main() {
    verify(0,512,true);
    verify(3968,513,false);
}
