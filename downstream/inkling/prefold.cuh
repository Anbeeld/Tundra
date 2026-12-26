// MIT License
// Copyright (c) 2026 alesha-pro
#pragma once

// A prefolded Markov head is already in vocabulary space. One warp adds
// the selected token's rank-256 correction to the unsquashed base logit.
__global__ void ink_prefold_scores(const uint16_t* w, const float* bias, const float* lat,
                                   const int32_t* ids, const float* base, int count,
                                   int step, int stride, float* scores) {
    const int i = blockIdx.x * 8 + threadIdx.x / 32, b = blockIdx.y;
    if (i >= count) return;
    const int pos = (b * stride + step) * count + i;
    const int tok = ids[pos];
    const int lane = threadIdx.x % 32;
    float sum = 0;
    if (unsigned(tok) < 200058u) {
#pragma unroll
        for (int j = lane; j < 256; j += 32)
            sum = fmaf(bf16_to_f32(w[tok * 256 + j]), lat[b * 256 + j], sum);
        sum = warp_sum(sum);
        if (!lane) scores[b * count + i] = kInkSoftcap * tanhf((base[pos] + bias[tok] + sum) / kInkSoftcap);
    } else if (!lane) scores[b * count + i] = -INFINITY;
}

inline bool ink_prefold(const InkCudaModel& m, cudaStream_t stream, int rows, const float* lat,
                        const int32_t* ids, const float* base, int count, int step, int stride, float* out) {
    if (m.tinfo("dspark.markov_head.hidden_out.weight").rows() != 200058) return false;
    ink_prefold_scores<<<dim3((count + 7) / 8, rows), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(m.trunk_ptr("dspark.markov_head.hidden_out.weight")),
        reinterpret_cast<const float*>(m.trunk_ptr("dspark.markov_head.hidden_out.bias")),
        lat, ids, base, count, step, stride, out);
    return true;
}
