// MIT License, Copyright (c) 2026 alesha-pro
#pragma once
#ifdef INK_VERIFY_IQ_CPU_REFERENCE
#include "strata/quant/dequant.hpp"
#endif
// One active expert, permuted token order. Compare the two G32 paths
// byte-for-byte, then isolate the effect of quantizing X and SiTU.
static void check_exact(const InkLayerMoeInfo& info, uint8_t* body, InkExpertDev* ex,
                        float* x, InkMoeWorkspace& ws, int* routes, float* weights,
                        float* y, const float* fp16) {
    constexpr int C=kInkHidden, F=kInkInter;
    const unsigned gt=info.gguf_gu_t, dt=info.gguf_dn_t;
    std::vector<float> mid(8*F), ref(8*C), h(8*F);
    INK_CK(cudaMemset(ws.h_f32,0,8*kInkTopK*F*sizeof(float)));
    for (int i=0;i<8;i++) {
        routes[0]=1; routes[4]=routes[12]=0;
        k_ink_quant_q8_1_g32<<<C/256,256>>>(x+i*C,ws.xq_g32,1,C);
        launch_gu_gguf_spec<1>(dim3(F/4,1),nullptr,gt,body,ex,ws.tb,ws.xq_g32,x+i*C,ws.h_f32,0);
        k_ink_quant_q8_1_g32<<<(F+255)/256,256>>>(ws.h_f32,ws.hq_g32,1,F);
        launch_dn_gguf_spec<1>(dim3(C/4,1),nullptr,dt,body,ex,ws.tb,ws.hq_g32,ws.h_f32,weights,y,0);
        INK_CK(cudaMemcpy(mid.data()+i*F,ws.h_f32,F*4,cudaMemcpyDeviceToHost));
        std::memcpy(ref.data()+i*C,y,C*4);
    }
    for(int t=1;t<=8;t++) {
        routes[0]=t;
        for(int i=0;i<t;i++) routes[4+i]=routes[12+i]=t-1-i;
        INK_CK(cudaMemset(y,0,t*C*4));
        if(!verify_iq::launch(nullptr,t,2,body,ex,info,x,ws)) exit(10);
        INK_CK(cudaMemcpy(h.data(),ws.h_f32,t*F*4,cudaMemcpyDeviceToHost));
        for(int i=0;i<t;i++) {
            if(std::memcmp(mid.data()+i*F,h.data()+(t-1-i)*F,F*4) ||
               std::memcmp(ref.data()+i*C,y+i*C,C*4)) {
                std::fprintf(stderr,"G32 mismatch gu=%u dn=%u t=%d row=%d\n",gt,dt,t,i);
                exit(11);
            }
        }
    }
#ifdef INK_VERIFY_IQ_CPU_REFERENCE
    auto rounded=[](const float* src, int count) {
        std::vector<double> out(count);
        for(int b=0;b<count;b+=32) {
            float a=0;
            for(int i=0;i<32;i++) a=std::max(a,std::abs(src[b+i]));
            float d=a*(1.f/127.f), inv=a>0 ? 127.f/a : 0.f;
            for(int i=0;i<32;i++) out[b+i]=double(d)*std::nearbyint(src[b+i]*inv);
        }
        return out;
    };
    auto xq=rounded(x,8*C), hq=rounded(mid.data(),8*F);
    std::vector<float> row(C);
    std::vector<double> gate(8*F), ideal(8*F);
    double h2=0,herr=0,o2=0,oerr=0,full2=0,fullerr=0,fperr=0;
    for(int j=0;j<2*F;j++) {
        if(!strata::quant::dequant_row(strata::quant::Type(gt),body+32+j*ink_gguf_row_bytes(gt,C),row.data(),C)) exit(7);
        for(int t=0;t<8;t++) {
            double dot=0, raw=0;
            for(int i=0;i<C;i++) {
                dot+=double(row[i])*xq[t*C+i];
                raw+=double(row[i])*x[t*C+i];
            }
            const int k=t*F+j%F;
            if(j<F) {gate[k]=dot*0.7f; ideal[k]=raw*0.7f;}
            else {
                auto act=[](double g,double u) {
                    return kInkSituBeta*std::tanh(g/kInkSituBeta)/(1+std::exp(-g))*
                           kInkSituLb*std::tanh(u*1.1f/kInkSituLb);
                };
                const double a=act(gate[k],dot), e=mid[k]-a;
                ideal[k]=act(ideal[k],raw);
                h2+=a*a; herr+=e*e;
            }
        }
    }
    for(int j=0;j<C;j++) {
        if(!strata::quant::dequant_row(strata::quant::Type(dt),body+ex->dn_off+j*ink_gguf_row_bytes(dt,F),row.data(),F)) exit(7);
        for(int t=0;t<8;t++) {
            double dot=0,raw=0;
            for(int i=0;i<F;i++) {
                dot+=double(row[i])*hq[t*F+i];
                raw+=double(row[i])*ideal[t*F+i];
            }
            const double a=dot*0.9f*0.43f, b=raw*0.9f*0.43f;
            const double e=ref[t*C+j]-a, f=ref[t*C+j]-b, r=fp16[t*C+j]-b;
            o2+=a*a; oerr+=e*e; full2+=b*b; fullerr+=f*f; fperr+=r*r;
        }
    }
    printf("G32 %u/%u h_q=%.9g y_q=%.9g y_raw=%.9g fp16_raw=%.9g exact=36/36\n",
           gt,dt,sqrt(herr/h2),sqrt(oerr/o2),sqrt(fullerr/full2),sqrt(fperr/full2));
    if(!(sqrt(herr/h2)<1e-5 && sqrt(oerr/o2)<1e-5)) exit(12);
#endif
}
