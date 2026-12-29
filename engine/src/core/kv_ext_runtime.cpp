// SPDX-License-Identifier: MIT
#include "strata/core/kv_ext_runtime.hpp"
#include <cuda_runtime.h>
#include "strata/core/kv_kvarn.hpp"

namespace strata::core {
QsaExtState::~QsaExtState() {
    cudaFree(ring);
    if (owns_tiles) {
        cudaFree(keys);
        cudaFree(values);
    }
    cudaFree(staging);
}

std::shared_ptr<QsaExtState> kv_ext_create(KvExtConfig c, int64_t capacity, int draft, bool external_tiles) {
    if (!c.is_extended_kv() || c.pt_tokens < 0 || c.pt_tokens > INT32_MAX ||
        draft < 0 || capacity <= 0 || capacity > INT32_MAX) return {};
    auto s = std::make_shared<QsaExtState>();
    s->config = c;
    s->capacity = capacity;
    s->ring_cap = (c.pt_tokens + draft + (c.is_kvarn_codec() ? 127 : 0) + 127) / 128 * 128;
    const size_t bytes = s->ring_cap * 1024 * sizeof(uint16_t);
    if (cudaMalloc(&s->ring, bytes) != cudaSuccess || cudaMemset(s->ring, 0, bytes) != cudaSuccess) return {};
    if (c.is_kvarn_codec()) {
        s->owns_tiles=!external_tiles;
        const size_t slices = capacity / 128 * 4;
        if (!kv_ext_kvarn_pair_compiled(c.k_bits, c.v_bits) ||
            cudaMalloc(&s->staging, 128*256*sizeof(float)) != cudaSuccess ||
            (s->owns_tiles && slices && (cudaMalloc(&s->keys, slices*kvarn_slice_bytes(c.k_bits)) != cudaSuccess ||
                        cudaMalloc(&s->values, slices*kvarn_slice_bytes(c.v_bits)) != cudaSuccess))) return {};
    }
    return s;
}
}
