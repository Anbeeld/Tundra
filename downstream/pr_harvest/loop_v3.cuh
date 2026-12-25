// alesha-v3 (s_hat_mode = rms_match, delta_rms_match = true): per-stream RMS matching.
// grid(hc, n_tok), block(256): one block per (stream, token), sums over n_embd.
__global__ void workspace_combine_v3_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                            const float* __restrict__ delta, const float* __restrict__ gs_eff,
                                            const float* __restrict__ gm_eff, float* __restrict__ R_out,
                                            int n_embd, int hc, int s_hat_rms, int delta_rms) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    float sb = 0.0f, sn = 0.0f, sd = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float a = anchor[base + i], nv = ns[base + i], dv = delta[base + i];
        sb += a * a;
        sn += nv * nv;
        sd += dv * dv;
    }
    __shared__ float sm[8];
    const int lane = tid & 31, warp = tid >> 5;
    sb = warp_sum_f(sb); sn = warp_sum_f(sn); sd = warp_sum_f(sd);
    if (lane == 0) { sm[warp] = sb; }
    __shared__ float sm2[8], sm3[8];
    if (lane == 0) { sm2[warp] = sn; sm3[warp] = sd; }
    __syncthreads();
    if (warp == 0) {
        float tb = (tid < (int) (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        float tn = (tid < (int) (blockDim.x >> 5)) ? sm2[tid] : 0.0f;
        float td = (tid < (int) (blockDim.x >> 5)) ? sm3[tid] : 0.0f;
        tb = warp_sum_f(tb); tn = warp_sum_f(tn); td = warp_sum_f(td);
        if (tid == 0) {
            const float rb = sqrtf(tb / (float) n_embd + 1e-6f);
            sm[0] = s_hat_rms ? rb / sqrtf(tn / (float) n_embd + 1e-6f) : rb;
            sm[1] = delta_rms ? rb / sqrtf(td / (float) n_embd + 1e-6f) : 1.0f;
        }
    }
    __syncthreads();
    const float sh = sm[0], ds = sm[1];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const int j = c * n_embd + i;
        const float a = anchor[base + i];
        R_out[base + i] = a + gs_eff[j] * (ns[base + i] * sh - a) + gm_eff[j] * delta[base + i] * ds;
    }
}

__global__ void mixer_combine_v3_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                        const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                        float* __restrict__ R_out, int n_embd, int hc, int delta_rms) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    float sx = 0.0f, sd = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float xv = x[base + i], dv = delta[base + i];
        sx += xv * xv;
        sd += dv * dv;
    }
    __shared__ float sm[8], sm2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sx = warp_sum_f(sx); sd = warp_sum_f(sd);
    if (lane == 0) { sm[warp] = sx; sm2[warp] = sd; }
    __syncthreads();
    if (warp == 0) {
        float tx = (tid < (int) (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        float td = (tid < (int) (blockDim.x >> 5)) ? sm2[tid] : 0.0f;
        tx = warp_sum_f(tx); td = warp_sum_f(td);
        if (tid == 0) {
            const float rb = sqrtf(tx / (float) n_embd + 1e-6f);
            sm[0] = delta_rms ? rb / sqrtf(td / (float) n_embd + 1e-6f) : 1.0f;
        }
    }
    __syncthreads();
    const float ds = sm[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const int j = c * n_embd + i;
        const float xv = x[base + i];
        R_out[base + i] = xv + dk_eff[j] * xv + g_eff[j] * delta[base + i] * ds;
    }
}
