// MIT License, Copyright (c) 2026 alesha-pro
#include "ink_cuda.cuh"
#include <cmath>
#include <random>

namespace strata::ink {
__device__ __forceinline__ float q8p_wsum(float v) {
    for (int j=16;j;j/=2) v += __shfl_xor_sync(0xffffffff,v,j);
    return v;
}
#include "dense_window.cuh"
__device__ __forceinline__ __half2 convert_pair(uint16_t raw2, __half2 sc2) {
#include "sm86_e4m3.inl"
}
__global__ void compare_pairs(int* errors) {
    const int pair = blockIdx.x * 256 + threadIdx.x;
    const auto scale = __float2half2_rn(0.017f);
    const auto val = convert_pair(pair, scale);
    const auto ref = __hmul2(__floats2half2_rn(e4m3_to_f32(pair & 255),e4m3_to_f32(pair >> 8)),scale);
    if (__half_as_ushort(val.x)!=__half_as_ushort(ref.x) ||
        __half_as_ushort(val.y)!=__half_as_ushort(ref.y)) atomicAdd(errors,1);
}
template<class T> T* buffer(size_t n) {
    T* p = nullptr;
    INK_CK(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}
// Separate planes and six different output strides. Give each row one
// nonzero coefficient so a projection swap cannot pass a width-only test.
bool check_qkv() {
    constexpr int K=2304, R=8608, M=8;
    const int offsets[]={0,3072,3456,6528,7552,8576,8600};
    auto* q=buffer<int8_t>(R*K);
    auto* d=buffer<uint16_t>(R*K/32);
    auto* x=buffer<float>(3*M*K);
    auto* y=buffer<float>(M*R);
    Q8pWindow p{buffer<uint4>(3*M*K/8),buffer<float>(3*M*K/32)};
    std::memset(q,0,R*K);
    for(int r=0;r<R;r++) q[r*K+r%K]=int(r%19)-9;
    std::fill_n(d,R*K/32,0x3c00);
    for(int t=0;t<3*M;t++) std::fill_n(x+t*K,K,float(t+1));
    Q8pOutput out{y,y+M*3072,y+M*3456,y+M*6528,y+M*7552,y+M*8576};
    bool ok=true;
    for(bool shared : {false,true}) for(bool mma : {false,true}) {
        std::fill_n(y,M*R,1.e9f);
        k_q8p_digits<<<dim3(M*K/256,shared?1:3),256>>>(p,M*K/32,x,x+M*K,x+2*M*K);
        if(mma) k_q8p_digit_tile<K><<<dim3(R/16,2),256>>>(q,d,p,out,M,shared,8600);
        else k_q8p_window<K,4><<<dim3(8600/4,2),128>>>(q,d,p,out,M,shared,8600);
        INK_CK(cudaDeviceSynchronize());
        for(int s=0;s<6;s++) for(int m=0;m<M;m++) {
            int plane=shared?0:(s==3?1:s==4?2:0);
            for(int r=offsets[s];r<offsets[s+1];r++) {
                int i=M*offsets[s]+m*(offsets[s+1]-offsets[s])+r-offsets[s];
                if(!(std::abs(y[i]-float((r%19-9)*(1+m+plane*M)))<0.0001f)) ok=false;
            }
        }
    }
    for(void* a : {static_cast<void*>(q),(void*)d,(void*)x,(void*)y,
                   (void*)p.digits,(void*)p.scale}) INK_CK(cudaFree(a));
    return ok;
}
}
int main() {
    using namespace strata::ink;
    if(!check_qkv()) return 4;
    int* errors = buffer<int>(1);
    *errors = 0;
    compare_pairs<<<256,256>>>(errors);
    INK_CK(cudaDeviceSynchronize());
    if (*errors) { std::fprintf(stderr,"E4M3 pair mismatches %d\n",*errors); return 1; }
    constexpr int K=3072, N=2304, R=16;
    auto* q=buffer<int8_t>(R*K);
    auto* d=buffer<uint16_t>(R*K/32);
    auto* x=buffer<float>(8*K);
    auto* y=buffer<float>(8*N);
    auto* ref=buffer<float>(8*N);
    auto* packed=buffer<uint4>(8*K/8);
    auto* scales=buffer<float>(8*K/32);
    std::mt19937 gen(302);
    for(int i=0;i<R*K;i++) q[i]=int(gen()%255)-127;
    for(int i=0;i<R*K/32;i++) d[i]=0x2400+gen()%2048;
    for(int i=0;i<8*K;i++) x[i]=i<32 ? 0.f : (int(gen()%8193)-4096)/4096.f;
    bool mma=false;
    auto apply=[&](const float* a,int M,float* out) {
        Q8pWindow p{packed,scales};
        k_q8p_digits<<<M*K/256,256>>>(p,M*K/32,a,nullptr,nullptr);
        if(mma) k_q8p_digit_tile<K><<<dim3(1,(M+3)/4),256>>>(q,d,p,{out},M,true,R);
        else if(M==1) k_q8p_window<K,1><<<R/4,128>>>(q,d,p,{out},M,true,R);
        else if(M==2) k_q8p_window<K,2><<<R/4,128>>>(q,d,p,{out},M,true,R);
        else k_q8p_window<K,4><<<dim3(R/4,(M+3)/4),128>>>(q,d,p,{out},M,true,R);
    };
    for(int method=0; method<=1; ++method) {
        mma=method==1;
        for(int m=0;m<8;m++) apply(x+m*K,1,ref+m*N);
        INK_CK(cudaDeviceSynchronize());
        double norm=0, delta=0;
        for(int m=0;m<8;m++) for(int r=0;r<R;r++) {
            double sum=0;
            for(int i=0;i<K;i++) {
                __half_raw s; s.x=d[(r*K+i)/32];
                sum += q[r*K+i]*double(__half2float(__half(s)))*x[m*K+i];
            }
            double e=ref[m*N+r]-sum;
            delta+=e*e; norm+=sum*sum;
        }
        for(int m=2;m<=8;m++) {
            apply(x,m,y);
            INK_CK(cudaDeviceSynchronize());
            for(int j=0;j<m;j++) if(std::memcmp(y+j*N,ref+j*N,R*sizeof(float))) return 2;
        }
        std::printf("%s: 65536 E4M3 pairs exact, widths 1..8 exact; relative L2 %.8g\n",
                    mma?"MMA":"DP4A",std::sqrt(delta/norm));
        if (!(delta < 1e-8*norm)) return 3;
    }
    for(void* p : {static_cast<void*>(errors), (void*)q, (void*)d, (void*)x, (void*)y,
                   (void*)ref, (void*)packed, (void*)scales}) INK_CK(cudaFree(p));
    return 0;
}
