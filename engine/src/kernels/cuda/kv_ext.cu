// SPDX-License-Identifier: MIT
#include "strata/core/kv_ext_runtime.hpp"
#include "strata/core/kv_kvarn.hpp"
#include <cuda_fp16.h>

namespace strata::core {
namespace {
__global__ void append_rows(half* ring, long long cap, long long start, const int* steps, const float* k, const float* v) {
    const auto row = (steps ? steps[blockIdx.x*kernels::kStepCount + kernels::kStepPos] :
                              start + blockIdx.x) % cap;
    const int d = threadIdx.x;
    ring[row*512+d] = __float2half(k[size_t(blockIdx.x)*512+d]);
    ring[(row+cap)*512+d] = __float2half(v[size_t(blockIdx.x)*512+d]);
}

__global__ void expand_head(float* out, const half* ring) {
    out[blockIdx.x*256 + threadIdx.x] = __half2float(ring[blockIdx.x*512 + threadIdx.x]);
}
}

bool kv_ext_append_steps(QsaExtState& s, const float* k, const float* v, const int* steps, int n, void* stream) {
    append_rows<<<n,512,0,(cudaStream_t)stream>>>((half*)s.ring, s.ring_cap, 0, steps, k, v);
    return cudaGetLastError()==cudaSuccess;
}

bool kv_ext_append(QsaExtState& s, const float* k, const float* v, int n, void* stream) {
    const int64_t first = s.config.is_kvarn_codec() ? s.committed_groups*128 :
        kv_ext_std_attn_boundary(s.committed_tokens-1, s.config.pt_tokens);
    if (n <= 0 || s.end+n > s.capacity || s.end+n-first > s.ring_cap) return false;
    append_rows<<<n,512,0,(cudaStream_t)stream>>>((half*)s.ring, s.ring_cap, s.end, nullptr, k, v);
    if (cudaGetLastError() != cudaSuccess) return false;
    s.end += n;
    s.ring_head = s.end % s.ring_cap;
    return true;
}

bool kv_ext_commit(QsaExtState& s, int64_t end, void* stream) {
    if (end < s.committed_tokens || end > s.end) return false;
    const auto& c = s.config;
    if (c.is_kvarn_codec()) {
        const auto groups = kv_ext_kvarn_commit_boundary(end, c.pt_tokens)/128;
        for (auto g = s.committed_groups; g < groups; ++g) {
            for (int v = 0; v < 2; ++v) for (int head = 0; head < 2; ++head) {
                const int bits = v ? c.v_bits : c.k_bits;
                auto* dst = (v ? s.values : s.keys) + (g*2+head)*kvarn_tile_bytes(256,bits);
                auto* src = s.ring + (g*128 % s.ring_cap + v*s.ring_cap)*512 + head*256;
                expand_head<<<128,256,0,(cudaStream_t)stream>>>(s.staging, (half*)src);
                if (cudaGetLastError() != cudaSuccess ||
                    kv_kvarn_encode_slices_cuda(s.staging, dst, 256, bits, c.sinkhorn_iters,
                                                (cudaStream_t)stream) != cudaSuccess) return false;
            }
        }
        s.committed_groups = groups;
    }
    s.committed_tokens = end;
    return true;
}
}
