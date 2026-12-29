// SPDX-License-Identifier: MIT
// Both executables compile the same deterministic encoder in their own TU.
#include "../../../glimmer_kv_kvarn_enc.cu"
#include "attn_prep.cuh"
#include <stdexcept>

namespace strata::glimmer {
void seal_device(GlimmerLayerKvExt a,const int* pos,cudaStream_t s) {
    // A target shadow has at most 512 rows. Read accepted only after advance.
    encode_glimmer<<<dim3(4,2,2),128,shared_bytes,s>>>(a,pos,0,true);
    auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
}
namespace glimmer::target {
void commit_extended(ExtendedLayer a,const int* pos,cudaStream_t s) {
    if(a.groups) strata::glimmer::seal_device(a,pos,s);
}
}
