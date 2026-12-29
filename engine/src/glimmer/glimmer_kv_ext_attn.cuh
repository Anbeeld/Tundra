// SPDX-License-Identifier: MIT
#pragma once
#include "glimmer_kv_ext.hpp"
#include "strata/core/kv_kvarn.hpp"
#include <cuda_fp16.h>
#include <math_constants.h>

namespace strata::glimmer {
namespace ext {
__device__ inline void transform(float (&x)[4]) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int j=0;j<4;++j) {
        #pragma unroll
        for (int d=1;d<32;d*=2) {
            float y = __shfl_xor_sync(~0u,x[j],d);
            x[j] = (lane&d) ? y-x[j] : x[j]+y;
        }
    }
    const float a=x[0]+x[1], b=x[0]-x[1], c=x[2]+x[3], d=x[2]-x[3];
    constexpr float scale = core::kvarn_detail::norm;
    x[0]=(a+c)*scale; x[1]=(b+d)*scale;
    x[2]=(a-c)*scale; x[3]=(b-d)*scale;
}

__device__ inline float channel(const uint8_t* tile,int bits,int row,int i) {
    const half* h = reinterpret_cast<const half*>(tile);
    const int shift = i*bits%8;
    const auto p = tile+768+row*16*bits+i*bits/8;
    unsigned word = p[0];
    if (shift+bits>8) word |= unsigned(p[1])<<8;
    const int code = (word>>shift)&((1<<bits)-1);
    return float(h[i])*(float(h[128+row])+code*float(h[256+row]));
}

template<class IO>
__device__ inline float read(const GlimmerLayerKvExt& a, IO io, int side, int t,
                             int head, int i, int base, bool compressed) {
    if (!compressed) return io.exact(a.exact[side],(t%a.ring*2+head)*128+i);
    if (!a.cfg.k) return io.standard(a,side,t,head,i);
    const int bits = side ? a.cfg.v : a.cfg.k;
    const int g = t/128;
    auto p = g<base ? a.tiles[side] : a.preview[side];
    const int slot = g<base ? g%a.groups : g-base;
    return channel(p+(size_t(slot)*2+head)*core::kvarn_slice_bytes(bits),bits,t%128,i);
}

// One warp per query head and split. Keep the two value bases separate until
// normalization, sharing one running maximum and denominator across the split.
template<class IO>
__global__ void attention(GlimmerLayerKvExt a,IO io,const int* pos) {
    if (a.error && *a.error) return;
    const int lane=threadIdx.x, h=blockIdx.x, row=blockIdx.y, q=*pos+row;
    const int idx=(row*32+h)*128+lane;
    const int base=max(0,*pos-a.cfg.tail)/128;
    const int cut=a.native_exact ? 0 : a.cfg.k ? max(0,q-a.cfg.tail)/128*128 : max(0,q+1-a.cfg.tail);
    const int start=a.local ? max(0,q-2047) : 0;
    const int width=(q+int(gridDim.z)-start)/int(gridDim.z);
    const int lo=start+blockIdx.z*width, hi=min(q+1,lo+width);
    float x[4], rotated[4], y[4]={}, z[4]={};
    #pragma unroll
    for (int j=0;j<4;++j) rotated[j]=x[j]=float(io.q[idx+j*32]);
    if (a.cfg.k) transform(rotated);
    float peak=-CUDART_INF_F,mass=0;
    for (int t=lo;t<hi;++t) {
        const bool prefix=t<cut, mixed=prefix && a.cfg.k;
        float dot=0;
        #pragma unroll
        for (int j=0;j<4;++j)
            dot+=(mixed ? rotated[j] : x[j])*read(a,io,0,t,h/16,lane+32*j,base,prefix);
        #pragma unroll
        for (int d=16;d;d/=2) dot+=__shfl_xor_sync(~0u,dot,d);
        dot*=core::kvarn_detail::norm;
        float next=fmaxf(peak,dot), keep=expf(peak-next), weight=expf(dot-next);
        mass=mass*keep+weight;
        peak=next;
        #pragma unroll
        for (int j=0;j<4;++j) {
            const float v=read(a,io,1,t,h/16,lane+32*j,base,prefix);
            y[j]=y[j]*keep+(mixed ? 0 : weight*v);
            z[j]=z[j]*keep+(mixed ? weight*v : 0);
        }
    }
    if (a.cfg.k) transform(z);
    if (gridDim.z==1) {
        #pragma unroll
        for (int j=0;j<4;++j) io.store(idx+32*j,(y[j]+z[j])/mass);
    } else {
        float* p=a.partial+((row*32+h)*gridDim.z+blockIdx.z)*130;
        #pragma unroll
        for (int j=0;j<4;++j) p[lane+32*j]=y[j]+z[j];
        if (!lane) { p[128]=peak; p[129]=mass; }
    }
}

template<class IO>
__global__ void merge(GlimmerLayerKvExt a,IO io,int splits) {
    if (a.error && *a.error) return;
    int head=blockIdx.x;
    const float* p=a.partial+head*splits*130;
    float peak=-CUDART_INF_F,mass=0,y=0;
    for (int i=0;i<splits;++i,p+=130) {
        if (!p[129]) continue;
        float next=fmaxf(peak,p[128]),keep=expf(peak-next),weight=expf(p[128]-next);
        mass=mass*keep+p[129]*weight;
        y=y*keep+p[threadIdx.x]*weight;
        peak=next;
    }
    io.store(head*128+threadIdx.x,y/mass);
}

constexpr int splits=8;
constexpr int partial_floats=16*32*splits*130;
template<class IO>
cudaError_t launch(GlimmerLayerKvExt a,IO io,const int* pos,int rows,cudaStream_t s) {
    auto rc=encode_ext(a,pos,rows,s);
    if (rc!=cudaSuccess) return rc;
    const int n=rows<=16 ? splits : 1;
    attention<<<dim3(32,rows,n),32,0,s>>>(a,io,pos);
    if (n>1) merge<<<rows*32,128,0,s>>>(a,io,n);
    return cudaGetLastError();
}
}
}
