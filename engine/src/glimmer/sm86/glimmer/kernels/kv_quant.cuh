#pragma once
#include "attn_prep.cuh"

namespace glimmer::target {
struct ExtendedIO {
    const B *q,*gate;
    B* out;
    __device__ float exact(const void* p,int i) const { return float(static_cast<const B*>(p)[i]); }
    __device__ void store(int i,float x) const {
        B sig=B(1.f/(1.f+expf(-float(gate[i]))));
        out[i]=B(float(B(x))*float(sig));
    }
    __device__ float standard(const ExtendedLayer& a,int side,int t,int h,int i) const {
        using Config=strata::glimmer::GlimmerKvExtConfig;
        int idx=t%a.standard_cap*2+h;
        auto p=a.tiles[side];
        if(a.cfg.standard==Config::Fp8)
            return float(reinterpret_cast<KV128Fp8*>(p)[idx].get(i));
        int block=idx*4+i/32;
        if(a.cfg.standard==Config::Q8)
            return float(reinterpret_cast<KV32x8*>(p)[block].get(i%32));
        return float(reinterpret_cast<KV32*>(p)[block].get(i%32));
    }
};
// Eight consecutive columns of global KV group idx as BF16. Retain FP32
// offset + scale arithmetic before the conversion (fractional offsets).
template<KvFormat Fmt>
__device__ __forceinline__ uint4 dequant(const void* base,int idx,int part){
    if constexpr(Fmt==KvFormat::Bf16){
        return reinterpret_cast<const uint4*>(base)[idx*4+part];
    }else if constexpr(Fmt==KvFormat::Fp16){
        uint4 h=reinterpret_cast<const uint4*>(base)[idx*4+part];
        uint4 out;
        #pragma unroll
        for(int i=0;i<4;i++){
            half2 p=reinterpret_cast<const half2*>(&h)[i];
            float2 f=__half22float2(p);
            asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(reinterpret_cast<unsigned*>(&out)[i]):"f"(f.y),"f"(f.x));
        }
        return out;
    }else if constexpr(Fmt==KvFormat::Fp8){
        auto& a=static_cast<const KV128Fp8*>(base)[idx>>2];
        int p=(idx&3)*4+part;
        unsigned w0=reinterpret_cast<const unsigned*>(a.bits)[2*p];
        unsigned w1=reinterpret_cast<const unsigned*>(a.bits)[2*p+1];
        float scale=a.scale;
        auto dec_byte=[](unsigned b) -> float {
            unsigned mag=b&0x7fu;
            if(mag==0x7fu)return 0.0f;
            float f=(mag<8u)?(float(mag)*(1.0f/512.0f)):__uint_as_float((mag<<20)+0x3c000000u);
            return (b&0x80u)?-f:f;
        };
        auto pack2=[&](unsigned v) -> unsigned {
            float x=dec_byte(v&255u)*scale;
            float y=dec_byte((v>>8)&255u)*scale;
            unsigned r;
            asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(r):"f"(y),"f"(x));
            return r;
        };
        return make_uint4(pack2(w0),pack2(w0>>16),pack2(w1),pack2(w1>>16));
    }else{
        uint2 code;
        float off,scale;
        if constexpr(Fmt==KvFormat::Int8){
            auto& a=static_cast<const KV32x8*>(base)[idx];
            code={reinterpret_cast<const unsigned*>(a.bits)[2*part],reinterpret_cast<const unsigned*>(a.bits)[2*part+1]};
            off=float(a.offset);scale=float(a.scale);
        }else{
            auto& a=static_cast<const KV32*>(base)[idx];
            unsigned v=reinterpret_cast<const unsigned*>(a.bits)[part];
            // Spread the nibbles over bytes.
            auto spread=[](unsigned x){x=(x|(x<<8))&0x00ff00ff;return (x|(x<<4))&0x0f0f0f0f;};
            code={spread(v&0xffff),spread(v>>16)};
            off=float(a.offset);scale=float(a.scale);
        }
        uint4 out;
        #pragma unroll
        for(int i=0;i<4;i++){
            unsigned v=(i<2?code.x:code.y)>>(16*(i%2));
            float x=(float(v&255)+off)*scale,y=(float((v>>8)&255)+off)*scale;
            asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(reinterpret_cast<unsigned*>(&out)[i]):"f"(y),"f"(x));
        }
        return out;
    }
}
__device__ __forceinline__ uint4 dequant(const void* base,int idx,int part,KvFormat fmt){
    switch(fmt){
        case KvFormat::Int8: return dequant<KvFormat::Int8>(base,idx,part);
        case KvFormat::Fp8:  return dequant<KvFormat::Fp8>(base,idx,part);
        case KvFormat::Bf16: return dequant<KvFormat::Bf16>(base,idx,part);
        case KvFormat::Fp16: return dequant<KvFormat::Fp16>(base,idx,part);
        case KvFormat::Q4:
        default:             return dequant<KvFormat::Q4>(base,idx,part);
    }
}
__device__ __forceinline__ uint4 dequant(const void* base,int idx,int part,bool wide){
    return wide?dequant<KvFormat::Int8>(base,idx,part):dequant<KvFormat::Q4>(base,idx,part);
}
__device__ __forceinline__ B dequant_elem(const void* base,int slot,int d,KvFormat fmt){
    switch(fmt){
        case KvFormat::Int8: return static_cast<const KV32x8*>(base)[slot*4+d/32].get(d%32);
        case KvFormat::Fp8:  return static_cast<const KV128Fp8*>(base)[slot].get(d);
        case KvFormat::Bf16: return static_cast<const B*>(base)[slot*128+d];
        case KvFormat::Fp16: return __float2bfloat16(__half2float(static_cast<const half*>(base)[slot*128+d]));
        case KvFormat::Q4:
        default:             return static_cast<const KV32*>(base)[slot*4+d/32].get(d%32);
    }
}
}
