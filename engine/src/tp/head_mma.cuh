// SPDX-License-Identifier: MIT
// A 16-row vocabulary tile uses four warps. Each warp handles every
// fourth 32-element activation group. Integer MMA is exact for one group
// (32*128*128 < 2^24). Convert before applying that group's float scale.
// The FP32 addition depth stays below the ordinary Q8Row margin.
#pragma once

__device__ __forceinline__ size_t mma_offset(int row, int col, int width) {
    const int lane = (row % 8)*4 + (col/4)%4;
    const int reg = ((col/16)%2)*2 + (row/8)%2;
    return size_t(row/16)*16*width + (col/32)*512 + lane*16 + reg*4 + col%4;
}

__global__ void screen_mma(const int4* weights, const float* scale, const float* err, const float* norm,
                           const char* x, int pitch, const float* xn, const float* dx, float* upper,
                           int* best, uint32_t* hist, int* bad, int width, int vocab, int m, int k) {
#if __CUDA_ARCH__ >= 800
    const int i = threadIdx.x, lane = i%32, warp = i/32;
    const int r = lane/4, c = 2*(lane%4);
    const auto* a = weights + size_t(blockIdx.x)*width + lane;
    const auto* b = x + min(r,m-1)*pitch;
    const auto* s0 = reinterpret_cast<const float*>(x + min(c,m-1)*pitch + width);
    const auto* s1 = reinterpret_cast<const float*>(x + min(c+1,m-1)*pitch + width);
    float sums[4] = {};
#pragma unroll 4
    for (int g = warp; g < width/32; g += 4) {
        const int4 v = a[g*32];
        const int* q = reinterpret_cast<const int*>(b + 32*g) + lane%4;
        const float d0 = s0[g], d1 = s1[g];
        int z[4];
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
                     : "=r"(z[0]), "=r"(z[1]), "=r"(z[2]), "=r"(z[3])
                     : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(q[0]), "r"(q[4]));
#pragma unroll
        for (int j=0; j<4; ++j)
            sums[j] = __fmaf_rn(float(z[j]), j%2 ? d1 : d0, sums[j]);
    }
    __shared__ float partial[4][128];
#pragma unroll
    for (int j=0; j<4; ++j) partial[warp][lane*4+j] = sums[j];
    __syncthreads();
    const int row = blockIdx.x*16 + i/16 + ((i/2)%2)*8;
    const int t = (i/4)%4*2 + i%2;
    if (t < m) {
        const float sum = (partial[0][i]+partial[1][i]) + (partial[2][i]+partial[3][i]);
        const float val = sum * scale[row];
        const float radius = __fmaf_ru(err[row],xn[t],__fmaf_ru(norm[row],dx[t],kAbsEps));
        const float lo = __fsub_rd(val,radius), hi = __fadd_ru(val,radius);
        upper[size_t(t)*vocab+row] = hi;
        if (!isfinite(lo) || !isfinite(hi)) atomicExch(bad+t,1);
        else if (k > 2) atomicAdd(hist + t*kHistBins + (float_to_ordered_u32(lo)>>16),1u);
        else {
            // Linearized atomicMax emits the losing endpoint once. Its
            // maximum is the second largest lower bound, ties included.
            const int v = float_to_ordered_i32(lo);
            const int old = atomicMax(best+t,v);
            if (k == 2) atomicMax(best+m+t,min(old,v));
        }
    }
#endif
}
