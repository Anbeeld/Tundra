// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
// The plain long-capacity rule includes the current token in the last
// tensor-core tile. Using the normal verify tail instead would change both
// the rounding of probabilities and the order of the softmax reduction.
// Stage E4M3 bytes + scales in the float scratch, leaving the commit buffer
// intact. There is no speculative write to the live cache, even at wrap.
__global__ void __launch_bounds__(128) pack_tree_cells(
        const float* k, const float* v, float* pk, float* pv, int n) {
    static_assert(kInkKVDim / 4 + kInkKVHeads <= kInkKVDim);
    InkKvVisitDesc tmp{};
    tmp.kv_fmt=1;
    tmp.cap_pos=n;
    tmp.k_f8=reinterpret_cast<uint8_t*>(pk);
    tmp.v_f8=reinterpret_cast<uint8_t*>(pv);
    tmp.k_sc=pk+n*(kInkKVDim/4);
    tmp.v_sc=pv+n*(kInkKVDim/4);
    __shared__ float sh[4];
    const int m=blockIdx.y, kh=blockIdx.x%kInkKVHeads, tid=threadIdx.x;
    const bool key=blockIdx.x<kInkKVHeads;
    const int i=m*kInkKVDim+kh*kInkHeadDim+tid;
    ink_kv_store_128(tmp,0,m,kh,tid,key?k[i]:v[i],key,sh);
}

template<class Runner>
inline bool try_tree_tc(Runner& r, int visit, int n, int slot) {
    const auto& kv=r.kv_desc[visit];
    if (kv.is_swa || !r.tc_rule_possible() || force_ref()==0 ||
        kv.cap_pos<std::max(kRuleMinCtx,min_ctx_cur()) || !tc_attn_dev_ok()) return false;
    const size_t off=size_t(visit)*r.tree_cap*kInkKVDim;
    pack_tree_cells<<<dim3(2*kInkKVHeads,n),128,0,r.st>>>(
        r.d_stage_k+off,r.d_stage_v+off,r.d_k,r.d_v,n);
    const int nsp=splits_cur();
    const auto* path=r.d_tree_anc32 ? r.d_tree_anc32 : r.d_tree_anc;
    const int stride=r.d_tree_anc32 ? kInkMaxTree : kInkMaxTreeDepth;
    // One query per CTA, as in plain attention. A single buffered tile
    // fits the static shared-memory limit and needs no attribute changes.
    k_ink_attn_tc<1,1,1,true><<<dim3(kInkKVHeads,nsp+1,n),128,sizeof(TcSmem<1>),r.st>>>(
        r.d_q,r.d_rel_table,r.d_sinks,kv,nullptr,slot,r.d_pos,r.d_k,r.d_v,
        path,r.d_tree_dep,stride,0,0,r.d_attn_pm,r.d_attn_pl,r.d_attn_po,n,1,1,nsp);
    return true;
}
