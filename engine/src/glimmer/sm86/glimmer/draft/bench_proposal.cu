// Exercise the real Rank/Session callbacks without changing the production
// runner. Run with a single P2 graph row (129 tokens) and GLIMMER_DRAFT_TP=2.
#define main original_runner_main
#include "runner/glimmer_runner.cu"
#undef main
#include "proposal.hpp"
namespace {
void round4(Rank& r,int flags){
    if(!flags){r.round(false);return;}
    auto st=r.stream;
    r.mark("draft");
    d::Proposal plan{(float*)r.scratch,r.dp==2?&r.draft_group:nullptr,
                     bool(flags&1),bool(flags&2),bool(flags&4),bool(flags&8)};
    CU(d::propose(r.model,r.ops,r.state,r.w.taps,r.cache,r.buf,plan,st));
    r.mark("verify");
    CU(Rank::verify(&r,r.state,r.buf->ids,r.buf->target,r.w.taps,st));
    d::commit(r.state,r.buf->ids,r.buf->target,r.out,st);
    CU(Rank::publish(&r,r.state,st));
    CU(cudaMemcpyAsync(r.host,r.out,sizeof(*r.out),cudaMemcpyDeviceToHost,st));
    r.mark("end");
}
void run4(Session& s,const Case& test,int flags,int profile){
    int rows=test.ids.size();
    s.each([&](Rank& r){
        r.reset(test.ids,test.tokens,test.precision,test.wire);
        r.profiling=profile==2||(profile==1&&!r.id);
        r.capture(r.decode,[&]{round4(r,flags);});
        r.profiling=false;
    });
    while(rows>16){
        int n=rows>s.ranks[0]->batch?s.ranks[0]->batch:16;
        s.each([&](Rank& r){r.prefill(n,false,true);});
        s.sync();rows-=n;
    }
    s.each([&](Rank& r){r.prefill(rows,true,true);});
    s.sync();s.mesh.verify();
    vector<int> ids{s.ranks[0]->anchor()};
    std::map<string,double> totals;
    int rounds=0;
    double wall=0;
    while(ids.size()<size_t(test.tokens)){
        double start=now();
        s.each([](Rank& r){CU(r.decode->replay(r.stream));});
        s.sync();wall+=now()-start;
        auto& a=*s.ranks[0]->host;
        for(auto& r:s.ranks){
            auto& b=*r->host;
            require(a.count>0&&a.count<=16&&a.count==b.count&&a.pos==b.pos&&
                    std::equal(a.emitted_ids,a.emitted_ids+a.count,b.emitted_ids),"TP mismatch");
            if(r->trace.empty())continue;
            r->use();
            string phase="draft";
            int comm=0;
            for(size_t i=1;i<r->trace.size();i++){
                float ms;
                CU(cudaEventElapsedTime(&ms,r->trace[i-1].second,r->trace[i].second));
                string key=r->trace[i-1].first;
                if(key=="comm"){key+="."+phase;comm++;}
                else phase=key;
                totals[std::to_string(r->id)+"/"+key]+=ms;
            }
            if(r->n>1)require(comm==106+(r->dp>1?10:0),"unexpected SUM/merge count");
        }
        ids.insert(ids.end(),a.emitted_ids,a.emitted_ids+a.count);rounds++;
        if(a.stop_flag)break;
    }
    s.each([&](Rank& r){r.validate(test.ids.size()+ids.size()-1);});s.mesh.verify();
    cout<<"flags="<<flags<<" profile="<<profile<<" rounds="<<rounds<<" ms="<<wall*1000/rounds;
    for(auto& kv:totals)cout<<" "<<kv.first<<"="<<kv.second/rounds;
    cout<<" ids=";
    for(int v:ids)cout<<v<<",";
    cout<<std::endl;
}
}
int main(int argc,char** argv)try{
    require(argc>=4,"bench_proposal MODEL PLAN flags:profile ...");
    std::ifstream f(argv[2]);Case t;
    require(bool(f>>t.topology>>t.mode>>t.precision>>t.wire>>t.tokens>>t.path),"bad case");
    t.load();
    require(t.mode=="graph"&&(t.precision=="mix"||t.precision=="a8")&&t.ids.size()<=2048,"short graph case only");
    Weights wt(string(argv[1])+"/packed-int4",false),dr(string(argv[1])+"/packed-int4-assistant",true);
    Session session(std::stoi(t.topology),false,wt,dr,t.ids.size()+t.tokens+16);
    for(int i=3;i<argc;i++){
        int flags,profile;
        require(sscanf(argv[i],"%d:%d",&flags,&profile)==2,"flags:profile");
        run4(session,t,flags,profile);
    }
    return 0;
}catch(const std::exception& e){cerr<<"FAIL "<<e.what()<<"\n";return 1;}
