#include "ink_moe_cuda.cuh"
#include <random>
using namespace strata::ink;
#include "../../../../downstream/inkling/test_exact.cuh"
template<class T> T* managed(size_t n) {
    T* p;
    INK_CK(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}
// Build with -DINK_VERIFY_IQ_CPU_REFERENCE and link libstrata_quant.a for
// an independent layout and scaling check. Tensor-core rounding is not FP64.
#ifdef INK_VERIFY_IQ_CPU_REFERENCE
#include "strata/quant/dequant.hpp"
static void check_reference(unsigned gt, unsigned dt, const uint8_t* body, size_t off,
                            const float* x, const uint16_t* mid, const float* y) {
    constexpr int C=kInkHidden, F=kInkInter;
    std::vector<float> row(C);
    std::vector<double> gate(8*F), act(8*F);
    auto read=[&](unsigned type, const uint8_t* ptr, int n) {
        if (!strata::quant::dequant_row(strata::quant::Type(type),ptr,row.data(),n)) exit(7);
    };
    auto half_value=[](uint16_t h) {
        __half v;
        std::memcpy(&v,&h,sizeof(v));
        return double(__half2float(v));
    };
    double ah=0, eh=0, ay=0, ey=0;
    for (int j=0;j<2*F;++j) {
        read(gt, body+32+size_t(j)*ink_gguf_row_bytes(gt,C), C);
        for (int t=0;t<8;++t) {
            double dot=0;
            for (int i=0;i<C;++i) dot+=double(row[i])*x[t*C+i];
            if (j<F) gate[t*F+j]=dot*0.7f;
            else {
                const int h=t*F+j-F;
                double g=gate[h];
                double a=kInkSituBeta*std::tanh(g/kInkSituBeta)/(1+std::exp(-g));
                a*=kInkSituLb*std::tanh(dot*1.1f/kInkSituLb);
                double e=half_value(mid[h])-a;
                ah+=a*a; eh+=e*e;
                act[h]=a;
            }
        }
    }
    for (int j=0;j<C;++j) {
        read(dt,body+off+size_t(j)*ink_gguf_row_bytes(dt,F),F);
        for (int t=0;t<8;++t) {
            double dot=0;
            for (int i=0;i<F;++i) dot+=double(row[i])*act[t*F+i];
            double a=dot*0.9f*0.43f, e=y[t*C+j]-a;
            ay+=a*a; ey+=e*e;
        }
    }
    double rh=std::sqrt(eh/ah), ry=std::sqrt(ey/ay);
    printf("CPU %u/%u relative L2 hidden=%.8g output=%.8g\n",gt,dt,rh,ry);
    if (!(rh<0.001 && ry<0.001)) exit(8);
}
#endif
int main() {
    for (const char* flag : {"", "0", "01", "1x", " 1", "2"})
        if (verify_iq::requested(flag,19,42)) return 9;
    if (verify_iq::requested(nullptr,19,42) || verify_iq::requested("1",13,20) ||
        verify_iq::requested("1",19,8)) return 9;
    constexpr int C=kInkHidden,F=kInkInter;
    std::mt19937 rnd(87);
    InkMoeWorkspace ws;
    ws.alloc(8);
    auto* x=managed<float>(8*C);
    auto* body=managed<uint8_t>(5<<20);
    auto* ex=managed<InkExpertDev>(1);
    auto* routes=managed<int>(32);
    auto* weights=managed<float>(8);
    auto* y=managed<float>(8*C);
    auto* h=managed<uint16_t>(8*F);
    auto* saved=ws.h_f32;
    auto* out=ws.y_pair;
    auto* w=ws.topk_w;
    auto tb=ws.tb;
    ws.h_f32=(float*)h; ws.y_pair=y; ws.topk_w=weights;
    ws.tb={routes,routes+1,routes+2,routes+3,routes+4,routes+12,nullptr,nullptr};
    routes[1]=routes[2]=0; routes[3]=1;
    for(int i=0;i<8*C;i++) x[i]=(int(rnd()%2001)-1000)*0.00091f;
    for(int i=0;i<8;i++) weights[i]=0.43f;
    int checks=0;
    for(unsigned gt:{16,17,18,19,21,22,29}) for(unsigned dt:{20,42}) {
        InkLayerMoeInfo info{};
        info.has_gguf=true; info.gguf_gu_t=gt; info.gguf_dn_t=dt;
        info.verify_iq=verify_iq::requested("1",gt,dt);
        ex[0]={}; ex->gu_code=ex->dn_code=FMT_GGUF_RAW;
        size_t off=32+2*F*ink_gguf_row_bytes(gt,C);
        ex->dn_off=off;
        size_t end=off+C*ink_gguf_row_bytes(dt,F);
        if(end>(5<<20)) return 3;
        *(InkGgufExpertHeader*)body={0x47475546,gt,dt,0,0.7f,1.1f,0.9f,0};
        for(size_t i=32;i<end;i++) body[i]=rnd();
        for(size_t i=32;i<off;i+=ink_gguf_row_bytes(gt,256)) {
            if(gt!=29) *(uint16_t*)(body+i)=0x1411;
            else for(int j=0;j<4;j++) body[i+49+2*j]=(body[i+49+2*j]&15)|(((0x1411>>(4*j))&15)<<4);
        }
        for(size_t i=off;i<end;i+=18) *(uint16_t*)(body+i)=0x1911;
        std::vector<float> ref(8*C);
        std::vector<uint16_t> mid(8*F);
        auto run=[&](int t,float* src){
            routes[0]=t;
            for(int i=0;i<t;i++) routes[4+i]=routes[12+i]=t-1-i;
            if(!verify_iq::launch_fp16(nullptr,t,2,body,ex,info,src,ws)) exit(4);
            INK_CK(cudaDeviceSynchronize());
        };
        for(int i=0;i<8;i++) {
            run(1,x+i*C);
            memcpy(ref.data()+i*C,y,C*4); memcpy(mid.data()+i*F,h,F*2);
        }
#ifdef INK_VERIFY_IQ_CPU_REFERENCE
        check_reference(gt,dt,body,off,x,mid.data(),ref.data());
#endif
        ws.h_f32=saved;
        check_exact(info, body, ex, x, ws, routes, weights, y, ref.data());
        ws.h_f32=(float*)h;
        // Independent scaling oracle: each routed row uses a different power of two.
        // This catches a missing route weight even when T=1 and T>1 share the bug.
        for(int i=0;i<8;i++) weights[i]=std::ldexp(0.43f,-i);
        run(8,x);
        for(int i=0;i<8;i++) for(int j=0;j<C;j++)
            if(y[i*C+j]!=std::ldexp(ref[i*C+j],-i)) return 5;
        for(int i=0;i<8;i++) weights[i]=0.43f;
        ((InkGgufExpertHeader*)body)->dn_scale=0.f;
        run(8,x);
        for(int j=0;j<8*C;j++) if(y[j]!=0.f) return 6;
        ((InkGgufExpertHeader*)body)->dn_scale=0.9f;
        for(int t:{2,5,8}) {
            run(t,x);
            for(int i=0;i<t;i++) {
                if(memcmp(ref.data()+i*C,y+i*C,C*4) || memcmp(mid.data()+i*F,h+(t-1-i)*F,F*2)) {
                    fprintf(stderr,"mismatch %u/%u t=%d row=%d\n",gt,dt,t,i); return 1;
                }
                float sum=0;
                for(int j=0;j<C;j++) sum+=fabsf(y[i*C+j]);
                if(!std::isfinite(sum)||sum==0) return 2;
                ++checks;
            }
        }
    }
    ws.h_f32=saved; ws.y_pair=out; ws.topk_w=w; ws.tb=tb;
    ws.free_all();
    for(void* p:std::vector<void*>{x,body,ex,routes,weights,y,h}) INK_CK(cudaFree(p));
    printf("PASS %d repeated-expert rows (gate/up + down)\n",checks);
}
