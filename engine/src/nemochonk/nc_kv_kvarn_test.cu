// SPDX-License-Identifier: MIT
#include "nc_kernels.cuh"
#include "nc_kv_codec.cuh"
#include "strata/core/kv_kvarn.hpp"
#include <cmath>
#include <cstring>

using namespace strata::nemochonk;
using namespace strata::core;
using B = __nv_bfloat16;
using F = NcKvType;
constexpr int D=256, H=16, T=512, N=2*T, S=19;

void require(bool pass, const char* msg) {
    if (!pass) { std::fprintf(stderr,"FAIL %s\n",msg); std::exit(1); }
}
void gpu(cudaError_t rc) { require(rc==cudaSuccess,cudaGetErrorString(rc)); }

template<class U> struct Buffer {
    U* p;
    explicit Buffer(size_t n) { gpu(cudaMallocManaged(&p,n*sizeof(U))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&)=delete;
};

float standard(const uint8_t* data,int i,F type) {
    if (type==F::FP8) {
        const int code=data[i], exp=(code>>3)&15;
        return std::ldexp(float((exp ? 8 : 0)+(code&7)),(exp ? exp : 1)-10)*(code&128 ? -1 : 1);
    }
    const bool q8=type==F::Q8_0;
    const auto* group=data+(i/32)*(q8 ? 34 : 18);
    const float scale=kvarn_detail::load_half(group,0);
    const int code=q8 ? int(int8_t(group[2+i%32])) :
        int((group[2+i%16]>>(i%32>=16 ? 4 : 0))&15)-8;
    return scale*code;
}

void run(int kb,int vb,int tail,F type=F::KVarN) {
    NcKvExtConfig cfg{kb,vb,tail};
    nc_kv::State a;
    a.cfg=cfg;
    a.ring=cfg.ring_rows(N,T);
    Buffer<B> k(N*D),v(N*D),q(N*H*D),out(T*H*D),ek(a.ring*D),ev(a.ring*D);
    Buffer<int> idx(N*S);
    Buffer<float> partial(8*32*H*D),stats(8*32*H*2);
    Buffer<uint8_t> kc(cfg.bytes(N,D,type,kb)),vc(cfg.bytes(N,D,type,vb));
    Buffer<uint8_t> pk(4*cfg.tile(kb)),pv(4*cfg.tile(vb));
    a.ek=ek.p; a.ev=ev.p; a.pk=pk.p; a.pv=pv.p;
    std::vector<float> dk(N*D),dv(N*D);
    for (int i=0;i<N*D;++i) {
        k.p[i]=B(std::sin(.037f*i)*.75f);
        v.p[i]=B(std::cos(.013f*i)*.9f);
    }
    for (int i=0;i<N*H*D;++i) q.p[i]=B(std::sin(.031f*i));
    for (int t=0;t<N;++t) {
        const int cut=kb ? std::max(0,t-tail)/128*128 : std::max(0,t+1-tail);
        for (int j=0;j<S;++j) idx.p[t*S+j]=j==0 ? t : j==1 ? cut-1 :
            j==2 ? cut : j==3 ? -1 : (j*67+13)%(t+1);
    }
    auto append=[&](int pos,int rows) {
        nc_kv::prepare(a,k.p+pos*D,v.p+pos*D,pos,rows);
        if (!kb) nc_kv::append(type,k.p+pos*D,v.p+pos*D,kc.p,vc.p,pos,rows,D,nullptr);
    };
    auto attend=[&](int pos,int rows) {
        nc_mqa_attention(q.p+pos*H*D,kc.p,vc.p,idx.p+pos*S,S,out.p,partial.p,stats.p,
                         pos,rows,H,D,nullptr,nullptr,type,false,&a);
        gpu(cudaDeviceSynchronize());
    };
    auto reference=[&](int t,int row) {
        const int cut=kb ? std::max(0,t-tail)/128*128 : std::max(0,t+1-tail);
        for (int h=0;h<H;++h) {
            float logits[S]={},peak=-INFINITY,den=0,acc[D]={};
            for (int j=0;j<S;++j) {
                int p=idx.p[t*S+j];
                if (p<0) continue;
                float dot=0;
                for (int d=0;d<D;++d) dot+=float(q.p[(t*H+h)*D+d])*
                    (p<cut ? dk[p*D+d] : float(k.p[p*D+d]));
                logits[j]=dot/16;
                peak=std::max(peak,logits[j]);
            }
            for (int j=0;j<S;++j) {
                int p=idx.p[t*S+j];
                if (p<0) continue;
                float w=std::exp(logits[j]-peak);
                den+=w;
                for (int d=0;d<D;++d) acc[d]+=w*(p<cut ? dv[p*D+d] : float(v.p[p*D+d]));
            }
            for (int d=0;d<D;++d) {
                float got=float(out.p[(row*H+h)*D+d]),want=acc[d]/den;
                if (!(std::fabs(got-want)<=.00005f+.004f*std::fabs(want))) {
                    std::fprintf(stderr,"K%d V%d PT%d t%d h%d d%d got %g want %g\n",kb,vb,tail,t,h,d,got,want);
                    require(false,"FP32 sparse reference");
                }
            }
        }
    };
    auto decode=[&](int pos,int side) {
        int bits=side ? vb : kb;
        auto* bytes=side ? vc.p : kc.p;
        auto* src=side ? v.p : k.p;
        auto* dst=side ? dv.data() : dk.data();
        if (!kb) {
            for (int i=pos*D;i<(pos+T)*D;++i) dst[i]=standard(bytes,i,type);
            return;
        }
        std::vector<float> input(128*D);
        std::vector<uint8_t> gold(cfg.tile(bits));
        for (int g=cfg.groups(pos);g<cfg.groups(pos+T);++g) {
            for (int i=0;i<128*D;++i) input[i]=float(src[g*128*D+i]);
            require(kv_kvarn_encode_tile_cpu(input.data(),gold.data(),D,bits),"CPU encode");
            require(!std::memcmp(bytes+g*gold.size(),gold.data(),gold.size()),"D256 bit exact");
            require(kv_kvarn_decode_tile_cpu(gold.data(),dst+g*128*D,D,bits),"CPU decode");
        }
    };
    for (int pos : {0,T}) {
        append(pos,T);
        attend(pos,T);
        gpu(nc_kv::retain(a,kc.p,vc.p,pos+T));
        gpu(cudaDeviceSynchronize());
        decode(pos,0); decode(pos,1);
        for (int i : {0,126,127,128,129,255,256,257,383,384,511}) reference(pos+i,i);
    }

    for (int rows : {2,5,8}) {
        attend(N-rows,rows);
        for (int i=0;i<rows;++i) reference(N-rows+i,i);
    }
    a.rewind(0);
    append(0,126);
    gpu(nc_kv::retain(a,kc.p,vc.p,126));
    for (int t=126;t<=257;++t) {
        if (kb && t==127+tail) {
            nc_kv::Snapshot snap;
            gpu(snap.transfer(a,t,true));
            std::vector<uint8_t> before(kc.p,kc.p+cfg.tile(kb));
            Buffer<B> poison(2*D);
            std::fill_n(poison.p,2*D,B(55.f));
            nc_kv::prepare(a,poison.p,poison.p,t,2);
            gpu(nc_kv::retain(a,kc.p,vc.p,t));
            gpu(cudaDeviceSynchronize());
            require(a.committed_tokens==t && !a.committed_groups &&
                    !std::memcmp(kc.p,before.data(),before.size()),"rejected tile");
            gpu(cudaMemset(a.ek,0,a.ring*D*sizeof(B)));
            gpu(cudaMemset(a.ev,0,a.ring*D*sizeof(B)));
            gpu(snap.transfer(a,t,false));
        }
        append(t,1);
        if (t<=129 || t>=254) { attend(t,1); reference(t,0); }
        gpu(nc_kv::retain(a,kc.p,vc.p,t+1));
    }
    gpu(cudaDeviceSynchronize());
    std::printf("PASS %s K%d V%d PT%d: 2x512, sparse FP32, decode and tile boundaries\n",
                nc_kv_type_name(type),kb,vb,tail);
}

void bf16_alias_attention() {
    Buffer<B> k(2*D), v(2*D), q(H*D), out(H*D);
    F fmt{};
    require(nc_parse_kv("fp16",fmt) && fmt==F::BF16,"fp16 alias");
    Buffer<B> kc(2*D), vc(2*D);
    Buffer<float> partial(32*H*D), stats(32*H*2);
    std::fill_n(q.p,H*D,B(.25f));
    for (int i=0;i<2*D;++i) {
        k.p[i]=B(i<D ? -.125f : .25f);
        v.p[i]=B(i<D ? -1.f : 2.f);
    }
    k.p[0]=B(1.e-10f); // Rounds to zero in IEEE half, remains nonzero in BF16.
    for (int t=0;t<2;++t)
        nc_kv_cache_append(k.p+t*D,v.p+t*D,kc.p,vc.p,t,1,D,nullptr,fmt);
    gpu(cudaDeviceSynchronize());
    require(float(kc.p[0])!=0,"BF16 small value");
    for (int i=0;i<2*D;++i)
        require(float(kc.p[i])==float(k.p[i]) && float(vc.p[i])==float(v.p[i]),"BF16 K/V");
    const float ratio=std::exp((D*.25f+(D-1)*.125f)*.25f/16.f);
    const float expected=(2.f*ratio-1.f)/(1.f+ratio);
    for (int heads : {1,H}) {
        nc_mqa_attention(q.p,kc.p,vc.p,nullptr,0,out.p,partial.p,stats.p,1,1,heads,D,nullptr,nullptr,fmt);
        gpu(cudaDeviceSynchronize());
        for (int i=0;i<heads*D;++i)
            require(std::fabs(float(out.p[i])-expected)<.005f,"BF16 attention vs FP32");
    }
    std::puts("PASS BF16 append (fp16 alias), split and MQA16 attention vs FP32");
}

int main() {
    bf16_alias_attention();
    gpu(nc_kv::init_encoder());
    for (int bits=2;bits<=8;++bits) run(bits,bits,0);
    run(6,4,0);
    run(4,4,128); run(6,6,128); run(6,4,128);
    run(0,0,128,F::FP8); run(0,0,128,F::Q8_0); run(0,0,128,F::Q4_0);
}
