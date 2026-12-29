// SPDX-License-Identifier: MIT
#include "strata/core/kv_ext_runtime.hpp"
#include <algorithm>

namespace strata::core {
bool qsa_ext_prompt(const float* q, const float* k, const float* v, kernels::QsaAttnPools p,
                    const int* ids, const int* steps, int cap, int page, float* scratch, float* out,
                    int64_t start, int n, int batch, void* stream) {
    auto& s=*p.ext;
    constexpr int width=kCompiledGeometry.n_head*256;
    if (start!=s.end || s.end!=s.committed_tokens || batch<=0) return false;
    for (int i=0;i<n;) {
        const auto tail=s.config.pt_tokens;
        const bool tiled=s.config.is_kvarn_codec();
        const int64_t limit=tiled ? (s.committed_groups+1)*128+tail :
            kv_ext_std_attn_boundary(s.end-1,tail)+s.ring_cap;
        const int count=int(std::min<int64_t>(std::min(batch,n-i),limit-s.end));
        if (!kv_ext_append(s,k+i*512,v+i*512,count,stream) ||
            !qsa_ext_decode(q+i*width,p,ids+size_t(i)*cap,steps+i*kernels::kStepCount,
                            cap,page,scratch,out+i*width,count,stream) ||
            !kv_ext_commit(s,s.end,stream)) return false;
        i+=count;
    }
    return true;
}
}
