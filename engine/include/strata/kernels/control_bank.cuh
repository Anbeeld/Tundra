#pragma once
#include <cuda_runtime.h>
namespace strata::kernels {
// One CTA owns a row and a hyper-connection stream. No write until all dots are complete.
// A slot map may be per row, per chain or constant (prefill and single-slot verify).
static __global__ void control_project(float* r, const float* dirs, int width, int k, float scale,
                                      const int* enabled, const int* slots, int slot, int repeat,
                                      int64_t stride, const float* write=nullptr, int64_t write_stride=0,
                                      const float* inject=nullptr, int64_t inject_stride=0) {
    __shared__ float dot[64];
    int row=blockIdx.x, stream=blockIdx.y;
    int index=slots ? slots[row/repeat] : slot + (repeat==0 ? row : 0);
    bool on=!enabled || enabled[index];
    if(!on && !write) return;
    r+=row*stride+int64_t(stream)*width;
    float gain=write ? 2.f/(1.f+__expf(-inject[row*inject_stride+stream]/float(gridDim.y))) : 0.f;
    auto read=[&](int i) { return write ? fmaf(write[row*write_stride+i],gain,r[i]) : r[i]; };
    if(on) {
        for(int j=threadIdx.x/32;j<k;j+=blockDim.x/32) {
            float v=0;
            for(int i=threadIdx.x%32;i<width;i+=32) v=fmaf(read(i),dirs[j*width+i],v);
            for(int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffff,v,d);
            if(!(threadIdx.x%32)) dot[j]=v*scale;
        }
        __syncthreads();
    }
    for(int i=threadIdx.x;i<width;i+=blockDim.x) {
        float x=read(i);
        if(on) for(int j=0;j<k;j++) x=fmaf(-dot[j],dirs[j*width+i],x);
        r[i]=x;
    }
}
}
