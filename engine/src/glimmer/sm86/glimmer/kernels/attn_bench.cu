// Standalone graph timings, one process per GLIMMER_GQA.
#include "attn_prep.cuh"
#include "glimmer/runtime/graph.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace glimmer::target;
void ck(cudaError_t e){if(e){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(1);}}
template<class F> void bench(const char* label,F body,cudaStream_t s){
    glimmer::Graph g;
    ck(g.capture(s,[&](cudaStream_t st){
        for(int i=0;i<32;i++)body(st);
        return cudaGetLastError();
    }));
    cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
    std::vector<float> samples;
    for(int j=-4;j<31;j++){
        ck(cudaEventRecord(a,s));ck(g.replay(s));ck(cudaEventRecord(b,s));ck(cudaEventSynchronize(b));
        float ms;ck(cudaEventElapsedTime(&ms,a,b));
        if(j>=0)samples.push_back(ms*1000/32);
    }
    std::sort(samples.begin(),samples.end());
    printf(" %s=%.3f/%.3f",label,samples[15],samples[29]);
    ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));
}
template<class T> T* alloc(int n){
    T* x;ck(cudaMalloc(&x,n*sizeof(T)));ck(cudaMemset(x,0,n*sizeof(T)));return x;
}
int main(){
    init_attention();
    cudaStream_t s;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    auto k=alloc<B>(8192*256),v=alloc<B>(8192*256);
    auto pos=alloc<int>(1);
    auto q=alloc<B>(16*4096),gate=alloc<B>(16*4096),out=alloc<B>(16*4096);
    auto p=alloc<Partial>(16*32*64);
    Quant z{alloc<signed char>(16*4096),alloc<half>(16),alloc<int>(16*16),alloc<float>(16)};
    std::vector<B> values(16*4096);
    for(int i=0;i<16*4096;i++)values[i]=B((i%43-21)*.04f);
    ck(cudaMemcpy(gate,values.data(),2*values.size(),cudaMemcpyHostToDevice));
    for(int h:{32,8})for(bool global:{false,true})for(int len:{512,global?8192:2048}){
        Cache c{k,v,pos,len,h,global};
        for(int t=0;t<len;t+=16){
            ck(cudaMemcpy(pos,&t,4,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(q,gate,values.size()*2,cudaMemcpyDeviceToDevice));
            prepare(c,16,q,gate,gate,0);
        }
        ck(cudaDeviceSynchronize());
        printf("H=%d L=%d G=%d",h,len,global);
        bench("plain",[&](cudaStream_t st){attention(c,16,256,q,gate,out,p,{},st);},s);
        if(h==32)bench("quant",[&](cudaStream_t st){attention(c,16,256,q,gate,out,p,z,st);},s);
        printf("\n");
    }
    for(void* ptr:std::vector<void*>{k,v,pos,q,gate,out,p,z.a,z.scale,z.sum,z.amax})ck(cudaFree(ptr));
    ck(cudaStreamDestroy(s));
}
