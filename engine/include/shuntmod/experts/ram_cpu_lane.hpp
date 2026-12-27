// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace shuntmod::experts {

enum class Quant : int { Q8_0 = 8, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14,
                         IQ3_XXS = 18, IQ3_S = 21, IQ4_XS = 23 };

// 32 signed activations times a common FP32 scale. Shared by both lanes;
// the caller can reuse the same quantized input for every routed expert.
struct Act32 {
    float scale;
    std::int8_t q[32];
};
struct Projection {
    Quant type;
    int cols, rows;
    std::size_t offset = 0; // bytes within the expert blob
    std::size_t row_bytes() const;
    std::size_t end() const;
};

struct SwiGLU {
    Projection gate, up, down;
    std::size_t end() const;
};

class RamCpuLane {
public:
    explicit RamCpuLane(int threads = 0);
    ~RamCpuLane();
    const char* isa() const noexcept;
    // Parallel row tiles, synchronous on the calling host only. No CUDA
    // synchronization: previously enqueued GPU hits run concurrently.
    void accumulate(const std::uint8_t* blob, Projection op, const Act32* x,
                    float weight, float* partial);
    void accumulate(const std::uint8_t* blob, SwiGLU op, const Act32* x,
                    float weight, float* partial);
private:
    struct Pool;
    std::unique_ptr<Pool> pool_;
};

} // namespace shuntmod::experts

// Private, shared layout rules. One group is 16 signed codes with affine
// scale and minimum. Keep the packed dot exact before applying either scale.
#ifdef SHUNTMOD_EXPERT_KERNELS
#ifdef __CUDACC__
#include <cuda_fp16.h>
#define SM_GROUP __device__ __forceinline__
#define SM_DATA static __device__ const
#else
#include "strata/quant/fp16.hpp"
#define SM_GROUP inline
#define SM_DATA static constexpr
#endif
namespace shuntmod::experts::detail {
#include "expert_format_data.inc"

SM_GROUP int u16(const uint8_t* b) { return b[0] + (int(b[1]) << 8); }
SM_GROUP float half_at(const uint8_t* b) {
#ifdef __CUDACC__
    return __half2float(__ushort_as_half(u16(b)));
#else
    return strata::quant::fp16_to_fp32(uint16_t(u16(b)));
#endif
}

template<Quant T>
inline constexpr int block_size =
    T == Quant::Q8_0 ? 34 : T == Quant::Q3_K ? 110 : T == Quant::Q4_K ? 144 :
    T == Quant::Q5_K ? 176 : T == Quant::Q6_K ? 210 : T == Quant::IQ3_XXS ? 98 :
    T == Quant::IQ3_S ? 110 : 136;

struct Affine { float scale, minimum; };

template<Quant T>
SM_GROUP Affine scaled_affine(const uint8_t* b, int h, float scale_base, float min_base) {
    const int g = h >> 1;
    if constexpr (T == Quant::Q8_0) return {scale_base, 0};
    if constexpr (T == Quant::Q3_K) {
        const int low = (b[96 + (h & 7)] >> (4 * (h >> 3))) & 15;
        const int high = (b[104 + (h & 3)] >> (2 * (h >> 2))) & 3;
        return {scale_base * (low + high * 16 - 32), 0};
    }
    if constexpr (T == Quant::Q4_K || T == Quant::Q5_K) {
        const auto* s = b + 4;
        const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) + (s[g - 4] >> 6) * 16;
        const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) + (s[g] >> 6) * 16;
        return {scale_base * sc, min_base * mn};
    }
    if constexpr (T == Quant::Q6_K) return {scale_base * int8_t(b[192 + h]), 0};
    if constexpr (T == Quant::IQ3_XXS) return {scale_base * (2 * (b[69 + 4*g] >> 4) + 1) * 0.25f, 0};
    if constexpr (T == Quant::IQ3_S)
        return {scale_base * (2 * ((b[106 + g/2] >> (4*(g&1))) & 15) + 1), 0};
    const int scale = ((b[4 + g/2] >> (4*(g&1))) & 15) + 16 * ((u16(b+2) >> (2*g)) & 3);
    return {scale_base * (scale - 32), 0};
}

template<Quant T>
SM_GROUP Affine affine(const uint8_t* b, int h) {
    constexpr int offset = T == Quant::Q3_K ? 108 : T == Quant::Q6_K ? 208 : 0;
    float minimum = 0;
    if constexpr (T == Quant::Q4_K || T == Quant::Q5_K) minimum = half_at(b + 2);
    return scaled_affine<T>(b, h, half_at(b + offset), minimum);
}

template<Quant T>
SM_GROUP int code(const uint8_t* b, int h, int i) {
    const int g = h >> 1, j = (h & 1) * 16 + i;
    if constexpr (T == Quant::Q8_0) return int8_t(b[2 + j]);
    if constexpr (T == Quant::Q3_K)
        return ((b[32 + (g/4)*32 + j] >> (2*(g&3))) & 3) - (((b[j] >> g) & 1) ? 0 : 4);
    if constexpr (T == Quant::Q4_K || T == Quant::Q5_K) {
        const int start = T == Quant::Q4_K ? 16 : 48;
        const int low = (b[start + (g/2)*32 + j] >> (4*(g&1))) & 15;
        return low + (T == Quant::Q5_K ? 16 * ((b[16 + j] >> g) & 1) : 0);
    }
    if constexpr (T == Quant::Q6_K) {
        const int low = (b[(g/4)*64 + (g&1)*32 + j] >> (2*(g&2))) & 15;
        const int high = (b[128 + (g/4)*32 + j] >> (2*(g&3))) & 3;
        return low + high * 16 - 32;
    }
    if constexpr (T == Quant::IQ4_XS)
        return iq4[(b[8 + 16*g + i] >> (4*(h&1))) & 15];
    const int row = b[2 + 8*g + j/4];
    int sign, magnitude;
    if constexpr (T == Quant::IQ3_XXS) {
        const auto* meta = b + 66 + 4*g;
        const auto bits = uint32_t(u16(meta)) | (uint32_t(u16(meta+2)) << 16);
        const int mask = (bits >> (7 * (j/8))) & 127;
        sign = (signs[mask] >> (j&7)) & 1;
        magnitude = iq3xxs[row*4 + (j&3)];
    } else {
        const int idx = row + 256 * ((b[66 + g] >> (j/4)) & 1);
        sign = (b[74 + 4*g + j/8] >> (j&7)) & 1;
        magnitude = iq3s[idx*4 + (j&3)];
    }
    return sign ? -magnitude : magnitude;
}

template<Quant T>
SM_GROUP const uint8_t* block(const uint8_t* row, int group) {
    return row + std::size_t(group / (T == Quant::Q8_0 ? 2 : 16)) * block_size<T>;
}
} // namespace shuntmod::experts::detail
#undef SM_DATA
#undef SM_GROUP
#endif
