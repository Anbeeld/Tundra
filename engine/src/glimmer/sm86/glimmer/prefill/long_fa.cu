// Optional FlashInfer FA2 specialization. Read the live prefix on-device
// for each replay rather than capturing the first chunk's sequence length.
#include "glimmer/kernels/attn_prep.cuh"
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <stdexcept>

namespace glimmer::target {
namespace {
namespace fi=flashinfer;
using P=fi::SinglePrefillParams<B,B,B>;
using T=fi::KernelTraits<fi::MaskMode::kCausal,64,1,4,8,8,4,1,
    fi::PosEncodingMode::kNone,B,B,B,float,int,fi::DefaultAttention<false,false,false,false>>;
static_assert(!T::IsInvalid() && sizeof(T::SharedStorage)<=48*1024);
__global__ __launch_bounds__(128) void attend(P params, const int* pos,const int* error){
    if(error&&*error)return;
    params.kv_len=*pos+params.qo_len;
    extern __shared__ unsigned char storage[];
    fi::SinglePrefillWithKVCacheDevice<T>(params,*reinterpret_cast<T::SharedStorage*>(storage));
}
__global__ void apply_gate(B* y,const B* gate){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    y[i]=B(float(y[i])*float(B(1.f/(1.f+expf(-float(gate[i]))))));
}
}
void long_fa(Cache c,int rows,B* q,B* k,B* v,const B* gate,B* out,cudaStream_t st){
    P params(q,k,v,nullptr,out,nullptr,nullptr,c.heads,c.kv(),rows,c.bucket,
             c.heads*128,128,c.kv()*128,128,128,-1,0.f,0.08838834764831845f,1.f,1.f);
    dim3 grid(rows*(c.heads/c.kv())/64,1,c.kv());
    attend<<<grid,dim3(32,4,1),sizeof(T::SharedStorage),st>>>(params,c.pos,c.error);
    apply_gate<<<rows*c.heads/2,256,0,st>>>(out,gate);
}
}
