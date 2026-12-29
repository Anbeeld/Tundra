// SPDX-License-Identifier: MIT
#pragma once
#include "strata/core/kv_ext_runtime.hpp"
#include "strata/core/kv_kvarn.hpp"
#include <cuda_fp16.h>

namespace strata::core::ext_attn {
constexpr int G = kCompiledGeometry.n_head / kCompiledGeometry.n_head_kv;
constexpr int heads = G*2;
struct View {
    const half* ring;
    const uint8_t *k, *v;
    int64_t cap, tail;
    int kb, vb;
};

__device__ inline float tile(const uint8_t* pool, int bits, int t, int h, int d) {
    const auto* p = pool + (size_t(t/128)*4 + h*2 + d/128)*kvarn_slice_bytes(bits);
    const auto* header = (const half*)p;
    const int row = t%128, col = d%128, bit = col*bits;
    const auto* data = p + kKvarnHeaderBytes + row*16*bits + bit/8;
    unsigned word = data[0];
    if (bit%8 + bits > 8) word |= unsigned(data[1]) << 8;
    const int code = (word >> (bit%8)) & ((1u<<bits)-1);
    return float(header[col])*(float(header[128+row])+code*float(header[256+row]));
}

// Each lane holds four channels per slice, separated by 32.
__device__ inline void hadamard(float* x) {
#pragma unroll
    for (int i=0; i<8; ++i) {
#pragma unroll
        for (int b=1; b<32; b*=2) {
            float y = __shfl_xor_sync(0xffffffff, x[i], b);
            x[i] = (threadIdx.x & b) ? y-x[i] : x[i]+y;
        }
    }
#pragma unroll
    for (int i=0; i<8; i+=4) {
        float a=x[i]+x[i+1], b=x[i]-x[i+1], c=x[i+2]+x[i+3], d=x[i+2]-x[i+3];
        x[i]=(a+c)*kvarn_detail::norm;
        x[i+1]=(b+d)*kvarn_detail::norm;
        x[i+2]=(a-c)*kvarn_detail::norm;
        x[i+3]=(b-d)*kvarn_detail::norm;
    }
}

__device__ inline float standard(const kernels::QsaAttnPools& p, bool v, size_t r, int d) {
    if (const auto* base = v ? p.v_q4 : p.k_q4) {
        const auto* block = base + (r*8+d/32)*18;
        const int code = (block[2+d%16] >> (4*((d/16)%2))) & 15;
        return (code-8)*float(*(const half*)block);
    }
    const auto code = (v ? p.v_q : p.k_q)[r*256+d];
    const auto scale = ((const half*)(v ? p.v_scale : p.k_scale))[r*4+d/64];
    return float(scale)*(kernels::qsa_pools_fp8(p) ? kernels::kv_fp8_to_f32<true>(uint8_t(code)) : float(code));
}
}
