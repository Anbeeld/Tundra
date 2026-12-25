// Standalone shape/transport benchmark. Reuse the graph timing and checks.
#define main block_de_main
#include "tests/test_block_de.cu"
#undef main
#include "norm_exchange.hpp"
__global__ void cast_branch(const float* x,B* out){
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=B(x[i]);
}
struct NormBuffers {
    Device<B> res{M*H},branch{M*H},gain{H},out{M*H};
    Device<signed char> q{M*H};
    Device<int> sum{M*H/256};
    Device<half> scale{M};
    Device<float> mx{M};
    void reset(){
        res.put(vector<B>(M*H,B(.125f)));
        vector<B> g(H);
        for(int j=0;j<H;j++)g[j]=B((j%17-8)*.03125f);
        gain.put(g);
        CU(cudaDeviceSynchronize());
    }
    vector<char> snapshot(){
        vector<char> bytes;
        auto append=[&](auto v){
            auto p=reinterpret_cast<const char*>(v.data());
            bytes.insert(bytes.end(),p,p+v.size()*sizeof(v[0]));
        };
        append(res.get());append(out.get());append(q.get());append(sum.get());
        append(scale.get());append(mx.get());
        return bytes;
    }
};
void check_norm(Bench& b){
    NormBuffers* buf[4]{};
    vector<char> ref[4];
    for(int r=0;r<b.p;r++){
        CU(cudaSetDevice(r));buf[r]=new NormBuffers;
    }
    for(bool fused:{false,true}){
        for(int r=0;r<b.p;r++){CU(cudaSetDevice(r));buf[r]->reset();}
        b.measure(fused?"relay + norm fused":"stock + cast + norm",16,[&](int r,Lane& l,cudaStream_t st){
            auto& a=*buf[r];
            glimmer::target::Quant z{a.q.p,a.scale.p,a.sum.p,a.mx.p};
            if(fused){
                tp::NormOutput o{a.res.p,a.out.p,a.gain.p,a.gain.p,z,false};
                CU(tp::sum_norm(b.all[r],l.src.p,o,st));
            }else{
                CU(tp::sum(b.all[r],l.src.p,l.dst.p,M*H,tp::Wire::BF16,false,16,256,st));
                cast_branch<<<M*H/256,256,0,st>>>(l.dst.p,a.branch.p);
                glimmer::target::norm(M,a.res.p,a.branch.p,a.gain.p,a.gain.p,a.out.p,z,false,st);
            }
        });
        for(int r=0;r<b.p;r++){
            CU(cudaSetDevice(r));
            if(!fused)ref[r]=buf[r]->snapshot();
            else{CHECK(ref[r]==buf[r]->snapshot());delete buf[r];}
        }
    }
}
int main(int argc,char** argv){
    CHECK(argc==2);
    int n=std::atoi(argv[1]);CHECK(n==2||n==4);
    CHECK(tp::probe(n==4?vector<int>{0,1,2,3}:vector<int>{0,1}));
    Bench b(n,true);
    for(int blocks:{4,8,16,24,32}){
        b.measure("stock CTA"+std::to_string(blocks)+" T256",16,[&](int r,Lane& l,cudaStream_t s){
            CU(tp::sum(b.all[r],l.src.p,l.dst.p,M*H,tp::Wire::BF16,false,blocks,256,s));
        });
        b.verify(M*H,false,false);
    }
    for(auto a:{tp::Algorithm::Butterfly,tp::Algorithm::Direct,tp::Algorithm::Scatter}){
        if(n==2&&a!=tp::Algorithm::Butterfly)break;
        for(int blocks:{8,16,24,32})for(int threads:{128,256}){
            b.measure("alg"+std::to_string(int(a))+" CTA"+std::to_string(blocks)+" T"+std::to_string(threads),
                16,[&](int r,Lane& l,cudaStream_t s){
                    CU(tp::sum16(b.all[r],l.src.p,l.dst.p,M*H,a,blocks,threads,s));
                });
            b.verify(M*H,false,false);
        }
    }
    check_norm(b);
}
