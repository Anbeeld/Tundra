#include "strata/kernels/control_bank.hpp"
#include "strata/kernels/control_bank.cuh"
#include "strata/kernels/cvec.hpp"
#include <cassert>
#include <cstdio>
using namespace strata::kernels;

#define CK(x) do {auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(2);}}while(0)
template<class T> T* alloc(int n) {
    T* p;
    CK(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}
int main(){
    constexpr int D=2304,T=8;
    ControlBank b;
    b.dim=D; b.k=2; b.points=96;
    b.scope=BankScope::visit_both;
    b.site=BankSite::writes;
    b.directions.resize(b.points*b.k*D);
    for(int p=0;p<b.points;p++){
        b.directions[p*2*D+p]=1;
        b.directions[(p*2+1)*D+p]=1;
        b.directions[(p*2+1)*D+p+1]=1;
    }
    b.normalize(24,48);
    auto old=b.digest;
    b.site=BankSite::stream_both; b.normalize(24,48);
    assert(old!=b.digest && b.key(false)==0 && b.point(0,24,false)==48);
    old=b.digest; b.scale=0.5f; b.normalize(24,48); assert(b.digest!=old);
    auto* x=alloc<float>(T*D);
    auto* dir=alloc<float>(b.directions.size());
    auto* mask=alloc<int>(2);
    auto* slots=alloc<int>(T);
    memcpy(dir,b.directions.data(),b.directions.size()*4);
    mask[0]=0; mask[1]=1;
    for(int i=0;i<T;i++) slots[i]=i%2;
    std::vector<float> orig(T*D),ref(T*D);
    for(int i=0;i<T*D;i++) orig[i]=float((i*7)%101-50)*0.125f;
    int checks=0;
    for(int v=0;v<48;v++) for(bool moe:{false,true}) {
        int p=b.point(v%24,v,moe);
        assert(p==v*2+moe);
        auto* a=dir+p*2*D;
        memcpy(x,orig.data(),T*D*4);
        for(int i=0;i<T;i++)
            control_project<<<1,256>>>(x+i*D,a,D,2,b.scale,mask,nullptr,i%2,1,D);
        CK(cudaDeviceSynchronize());
        memcpy(ref.data(),x,T*D*4);
        for(int i=0;i<T;i++) {
            auto r=orig.data()+i*D;
            if(i%2==0) assert(!memcmp(r,x+i*D,D*4));
            else {
                // Nonorthogonal directions discriminate the original row from sequential updates.
                assert(fabsf(x[i*D+p]-(r[p]-.5f*r[p]-.25f*(r[p]+r[p+1])))<2e-6f);
                assert(fabsf(x[i*D+p+1]-(r[p+1]-.25f*(r[p]+r[p+1])))<2e-6f);
            }
        }
        for(int n:{2,5,8}) {
            memcpy(x,orig.data(),T*D*4);
            control_project<<<n,256>>>(x,a,D,2,b.scale,mask,slots,0,1,D);
            CK(cudaDeviceSynchronize());
            assert(!memcmp(x,ref.data(),n*D*4));
            checks+=n;
        }
        memcpy(x,orig.data(),T*D*4);
        control_project<<<T,256>>>(x,a,D,2,b.scale,mask,nullptr,1,1,D);
        CK(cudaDeviceSynchronize());
        for(int i=1;i<T;i+=2) assert(!memcmp(x+i*D,ref.data()+i*D,D*4));
    }
    auto* window=alloc<int>(T);
    std::string err;
    for(int mode:{0,1,2}) {
        std::vector<float> d(b.directions.begin(),b.directions.begin()+(mode==2?2:1)*D);
        if(!cvec_upload(d,{0.5f},mode,0,0,D,1,err)) return 3;
        assert(cvec_enabled());
        cvec_bind_digest(b.digest);
        assert(cvec().profile==b.digest);
        memcpy(x,orig.data(),T*D*4);
        cvec_apply(x,0,T,D,nullptr,0,nullptr,0,false,nullptr);
        CK(cudaDeviceSynchronize());
        memcpy(ref.data(),x,T*D*4);
        cvec_set_enabled(false);
        memcpy(x,orig.data(),T*D*4);
        cvec_apply(x,0,T,D,nullptr,0,nullptr,0,false,nullptr);
        CK(cudaDeviceSynchronize());
        assert(!memcmp(x,orig.data(),T*D*4));
        int flags[T]={0,1,0,1,0,1,0,1};
        memcpy(window,flags,sizeof(flags));
        for(int i=0;i<T;i+=4) cvec_verify(x+i*D,0,4,D,nullptr,0,nullptr,0,false,nullptr,window+i);
        CK(cudaDeviceSynchronize());
        for(int i=0;i<T;i++) assert(!memcmp(x+i*D,(flags[i]?ref:orig).data()+i*D,D*4));
        // Replay a captured verifier with a changed slot assignment and the same graph.
        cudaStream_t stream;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        cvec_verify(x,0,T,D,nullptr,0,nullptr,0,false,stream,window);
        CK(cudaStreamEndCapture(stream,&graph));
        CK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
        for (int flip:{0,1}) {
            memcpy(x,orig.data(),T*D*4);
            for (int i=0;i<T;i++) window[i]=flags[i]^flip;
            CK(cudaGraphLaunch(exec,stream));
            CK(cudaStreamSynchronize(stream));
            for(int i=0;i<T;i++) assert(!memcmp(x+i*D,(window[i]?ref:orig).data()+i*D,D*4));
        }
        CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph)); CK(cudaStreamDestroy(stream));
        cvec_set_enabled(true);
    }
    // Pending HC writes must use the original activation on disabled rows.
    auto* bo=alloc<float>(T*D);
    auto* inj=alloc<float>(T);
    int flags[T]={0,1,0,1,0,1,0,1};
    std::vector<float> d(b.directions.begin(),b.directions.begin()+2*D);
    for(int mode:{2,3}) {
        if (!cvec_upload(d,{0.5f},mode,0,0,D,1,err)) return 4;
        memcpy(window,flags,sizeof(flags));
        for(int i=0;i<T;i++) {
            inj[i]=0; // gain 1
            for(int j=0;j<D;j++) { bo[i*D+j]=4.f; x[i*D+j]=2.f; }
        }
        cvec_pre_moe(bo,0,T,nullptr,window);
        cvec_verify(x,0,T,D,bo,D,inj,1,true,nullptr,window);
        CK(cudaDeviceSynchronize());
        for(int i=0;i<T;i++) {
            float projected=mode==3 ? 4.f : 6.f;
            assert(fabsf(x[i*D]-(flags[i]?6.f-projected:6.f))<2e-6f);
            assert(fabsf(x[i*D+1]-(flags[i]?6.f-projected*.5f:6.f))<2e-6f);
            for(int j=2;j<D;j++) assert(x[i*D+j]==6.f);
        }
    }
    CK(cudaFree(window));
    CK(cudaFree(bo)); CK(cudaFree(inj));
    CK(cudaFree(x)); CK(cudaFree(dir)); CK(cudaFree(mask)); CK(cudaFree(slots));
    printf("PASS %d mixed rows, 48 visits, 96 sites, graph replay, legacy add/project and bank\n",checks);
}
