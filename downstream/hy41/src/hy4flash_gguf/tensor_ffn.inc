// SPDX-License-Identifier: MIT
// Dense lead and non-routed SwiGLU branch. Partition the same intermediate
// channels on both legs. Split at 256 even for Q8 to keep IMMA tiles whole.
struct FeedForward {
    int type[3]{};
    int cols[R]{};
    void* planes[R][3]{};
};
std::map<int,FeedForward> feed;

void load_ffn(int block,int width,const int* types,const void* const* planes) override {
    using namespace strata::tp;
    if (!native_tp || (width!=1536 && width!=13824)) return;
    for (int k=0;k<3;++k) if (!own::mmvq_supported(types[k])) return;
    Restore restore;
    auto& f=feed[block];
    std::vector<uint8_t> tmp;
    for (int g=0;g<R;++g) {
        select(g);
        auto s=split(width,g,R,256);
        f.cols[g]=int(s.count);
        for (int k=0;k<3;++k) {
            f.type[k]=types[k];
            const size_t rows=k==2?3072:width, cols=k==2?width:3072;
            const size_t bytes=k==2?rows*row_bytes(types[k],s.count):s.count*row_bytes(types[k],cols);
            tmp.resize(bytes);
            copy_shard(tmp.data(),bytes,planes[k],types[k],rows,cols,
                       k==2?Axis::RowParallel:Axis::ColumnParallel,s);
            auto* dst=a[g].template alloc<uint8_t>(bytes);
            check(cudaMemcpy(dst,tmp.data(),bytes,cudaMemcpyHostToDevice),"TP FFN upload");
            f.planes[g][k]=dst;
        }
    }
}

void shared_window(const FeedForward& f,int g,const void* input,int m,float* y,cudaStream_t st) {
    auto& r=a[g];
    constexpr int h=3072;
    const int w=f.cols[g];
    const auto& t=f.type;
    const auto& p=f.planes[g];
    auto* gate=r.parts;
    auto* up=gate+m*w;
    if (t[0]!=t[1] || !own::mmvq_pair(t[0],p[0],p[1],input,gate,up,h,w,m,st)) {
        own::mmvq(t[0],p[0],input,gate,h,w,m,st);
        own::mmvq(t[1],p[1],input,up,h,w,m,st);
    }
    own::swiglu_quantize_act(gate,up,r.q,w,m,st);
    own::mmvq(t[2],p[2],r.q,y,w,h,m,st);
}

// The shared output and the routed latent have different widths. Keep
// both projections exact by packing them side by side for one rank join.
// The full-width routed projection still runs once after the reduction.
bool moe_with_shared(int block,const float* x,const int32_t* ids,const float* weights,
                     float* latent,const void* hidden_q8,float* shared,int rows,void* stream) override {
#ifdef STRATA_HY41_SM86_MOE
    if (!tensor || !graph_return || compact_tp || !hidden_q8 || !shared || !feed.count(block) ||
        rows<1 || rows>8 || 3*rows>tile || !sm86::fused_window()) return false;
    auto& b=blocks.at(block);
    if (!use_sm86(b.layer) || b.partial) return false;
    Restore restore;
    run(b,rows,0,x,ids,weights,latent,static_cast<cudaStream_t>(stream),false,nullptr,-1,hidden_q8,shared);
    return true;
#else
    return false;
#endif
}

bool ffn(int block,const float* x,const void* q8,int m,float* out,void* stream) override {
#ifdef STRATA_HY41_SM86_MOE
    if (!native_tp || !q8 || m<1 || m>tile) return false;
    const auto it=feed.find(block);
    if (it==feed.end()) return false;
    const auto& f=it->second;
    // For short shared experts the full input and partial output cost
    // two transfers per peer. The trunk already has the dense weights.
    // Leave prompt GEMMs there and distribute the wide and decode paths.
    if (tensor && m>window && !(attention_mode() & 4096) &&
        std::accumulate(f.cols,f.cols+R,0)<3072) return false;
    Restore restore;
    auto main=static_cast<cudaStream_t>(stream);
    if (profile::active) profile::start("tp_shared_ffn",main);
    constexpr int h=3072;
    const bool small=m<=window;
    const auto n=m*h;
    // The routed branch and this one share the team serially. Reuse the
    // inactive parts buffer. All ranks' return rows are disjoint from GU.
    static_assert(picks*dim>=2*7168+2*h && picks*dim>=2*3584+4*h);
    auto* sums=a[0].parts+(picks*dim-R*h)*m;
    // The 2-byte activation image fits exactly in a rank's idle
    // 1536-wide FP32 routed input. Quantize only once on the primary.
    static_assert(h*2 == dim*sizeof(float));
    if (small) {
        for (int g=1;g<R;++g) post_copy(a[g].q,q8,own::act_size(h,m),main);
    } else sm86::encode_dense(x,h,m,a[0].input,main);
    fork(main);
    for (int g=R-1;g>=0;--g) {
        select(g);
        auto& r=a[g];
        auto st=r.stream;
        const int w=f.cols[g];
        auto* gate=r.parts;
        auto* up=gate+m*w;
        auto* y=sums+g*n;
        auto& t=f.type;
        auto& p=f.planes[g];
        if (small) {
            const void* input=g?r.q:q8;
            shared_window(f,g,input,m,g ? gate : y,st);
            if (g) post_copy(y,gate,n*sizeof(float),st);
        } else {
            // scratch(m) has >=17*1536 bytes per token even below the
            // routed IMMA threshold. Inputs and down staging do not overlap.
            auto* local=static_cast<float*>(r.sm_scratch);
            if (g) check(cudaMemcpyPeerAsync(r.input,g,a[0].input,0,n*2,st),"TP FFN input");
            auto* buf=local+n;
            for (int i=0;i<2;++i)
                sm86::dense_packed(t[i],p[i],r.input,h,w,m,i?up:gate,st);
            activate_ffn<<<m*w/256,256,0,st>>>(gate,up);
            sm86::dense_int8(t[2],p[2],gate,w,h,m,local,buf,st);
            check(cudaMemcpyAsync(y,local,n*sizeof(float),cudaMemcpyDefault,st),"TP FFN return");
        }
        check(cudaPeekAtLastError(),"TP FFN");
    }
    join(main);
    gathered_root<R><<<n/threads,threads,0,main>>>(sums,sums+n,out,n,n,box[0].error);
    check(cudaPeekAtLastError(),"TP FFN reduce");
    if (profile::active) profile::stop(main);
    return true;
#else
    return false;
#endif
}
