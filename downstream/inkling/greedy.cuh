// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// A greedy caller only reads element zero. Preserve the full head and its
// softcap, the top-128 order key and the protocol's every-67th finite test.
namespace strata::ink {
template<bool Final>
__global__ void __launch_bounds__(256) k_greedy_row(
        const float* logits, int vocab, const uint64_t* partial, uint64_t* out) {
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    uint64_t best=0;
    int bad=0;
    if constexpr (Final) {
        best=partial[tid];
        bad=partial[256+tid]!=0;
    } else {
        for (int i=blockIdx.x*256+tid; i<vocab; i+=256*256) {
            const float v=logits[i];
            const uint64_t key=ink_topk_key(v,i);
            best=key>best ? key : best;
            bad |= i%67==0 && !isfinite(v);
        }
    }
    __shared__ uint64_t keys[8];
#pragma unroll
    for(int n=16;n;n/=2) {
        const uint64_t k=__shfl_xor_sync(0xffffffff,best,n);
        best=best>k ? best : k;
    }
    if(!lane) keys[warp]=best;
    const int any_bad=__syncthreads_or(bad);
    if(!warp) {
        best=lane<8 ? keys[lane] : 0;
#pragma unroll
        for(int n=4;n;n/=2) {
            const uint64_t k=__shfl_xor_sync(0xffffffff,best,n);
            best=best>k ? best : k;
        }
        if(!lane) {
            out[blockIdx.x]=best;
            out[gridDim.x+blockIdx.x]=any_bad!=0;
        }
    }
}
template<class Candidates>
inline void greedy_row(InkTopkScratch& buf, const float* logits, int vocab,
                       cudaStream_t st, Candidates& row) {
    static_assert(kTopkSlices*kTopkCand>=512 && kTopkCand>=2);
    k_greedy_row<false><<<256,256,0,st>>>(logits,vocab,nullptr,buf.d_p1);
    k_greedy_row<true><<<1,256,0,st>>>(nullptr,vocab,buf.d_p1,buf.d_out);
    INK_CK(cudaMemcpyAsync(buf.h_out,buf.d_out,2*sizeof(uint64_t),cudaMemcpyDeviceToHost,st));
    INK_CK(cudaStreamSynchronize(st));
    const int id=ink_topk_key_index(buf.h_out[0]);
    row.idx[0]=id>=0 && id<vocab ? id : 0;
    row.val[0]=ink_topk_key_value(buf.h_out[0]);
    row.finite[0]=buf.h_out[1]==0;
    row.k=1;
}
} // namespace strata::ink
