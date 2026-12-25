#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::kernels {
enum class BankScope { shared, layer, visit, visit_both };
enum class BankSite { writes, writes_moe, stream_both, stream_moe };

// Flat GGUF order [dim,K,P]. Immutable for the lifetime of a runner and its graphs.
struct ControlBank {
    int dim=0, k=0, points=0;
    float scale=1;
    BankScope scope=BankScope::shared;
    BankSite site=BankSite::writes;
    uint64_t digest=0;
    std::vector<float> directions;

    bool post() const { return site==BankSite::stream_both || site==BankSite::stream_moe; }
    int point(int layer, int visit, bool moe) const {
        if (!moe && (site==BankSite::stream_moe || site==BankSite::writes_moe)) return -1;
        int p=scope==BankScope::shared ? 0 : scope==BankScope::layer ? layer :
              scope==BankScope::visit ? visit : 2*visit+int(moe);
        if (p<0 || p>=points) throw std::out_of_range("control bank point");
        return p;
    }
    uint64_t key(bool enabled) const { return enabled ? digest : 0; }
    void normalize(int layers, int visits) {
        int expected=scope==BankScope::shared ? 1 : scope==BankScope::layer ? layers :
                     scope==BankScope::visit ? visits : 2*visits;
        if (points!=expected || points<=0 || dim<=0 || dim>65536 || k<=0 || k>64 ||
            directions.size()!=size_t(points)*k*dim || !std::isfinite(scale) || scale<=0 ||
            (scope==BankScope::visit_both && (site==BankSite::stream_moe || site==BankSite::writes_moe)))
            throw std::invalid_argument("invalid control bank shape, scope, site or scale");
        bool any=false;
        for(size_t i=0;i<directions.size();i+=dim) {
            double ss=0;
            for(int j=0;j<dim;j++) ss+=double(directions[i+j])*directions[i+j];
            if(!std::isfinite(ss)) throw std::invalid_argument("nonfinite direction");
            if(!ss) continue;
            any=true;
            double inv=1/std::sqrt(ss);
            for(int j=0;j<dim;j++) directions[i+j]=float(directions[i+j]*inv);
        }
        if(!any) throw std::invalid_argument("empty control bank");
        uint64_t h=14695981039346656037ull;
        auto mix=[&](const void* data,size_t n){
            const auto* p=static_cast<const unsigned char*>(data);
            while(n--) h=(h^*p++)*1099511628211ull;
        };
        for(int v:{dim,k,points,layers,visits,int(scope),int(site)}) mix(&v,sizeof(v));
        mix(&scale,sizeof(scale));
        mix(directions.data(),directions.size()*sizeof(float));
        digest=h?h:1;
    }
    static ControlBank load(const std::string& path,int width,int layers,int visits) {
        GgufFile f(path);
        auto str=[&](const char* name,std::string def){
            auto* v=f.get(name);
            if(v && v->type!=MetaType::STRING) throw std::invalid_argument(name);
            return v?v->s:def;
        };
        auto* t=f.find("directions");
        if(str("general.architecture","")!="controlvector" || !t || t->type!=0 || t->shape.empty() ||
           t->shape.size()>3 || t->shape[0]!=uint64_t(width) ||
           (t->shape.size()>1 && t->shape[1]>64) ||
           (t->shape.size()>2 && t->shape[2]>uint64_t(2*visits)))
            throw std::invalid_argument("expected F32 directions[dim,K,P]");
        ControlBank b;
        b.dim=width;
        b.k=t->shape.size()>1 ? int(t->shape[1]) : 1;
        b.points=t->shape.size()>2 ? int(t->shape[2]) : 1;
        auto scope=str("maya.ablate.scope",b.points==1?"shared":b.points==visits?"visit":b.points==layers?"layer":"visit_both");
        if(scope=="shared") b.scope=BankScope::shared;
        else if(scope=="layer") b.scope=BankScope::layer;
        else if(scope=="visit") b.scope=BankScope::visit;
        else if(scope=="visit_both") b.scope=BankScope::visit_both;
        else throw std::invalid_argument("unknown control bank scope");
        auto site=str("maya.ablate.site",scope=="visit_both"?"stream_both":b.points>1?"stream_moe":"writes");
        if(site=="writes") b.site=BankSite::writes;
        else if(site=="writes_moe") b.site=BankSite::writes_moe;
        else if(site=="stream_moe") b.site=BankSite::stream_moe;
        else if(site=="stream_both") b.site=BankSite::stream_both;
        else throw std::invalid_argument("unknown control bank site");
        if(auto* v=f.get("maya.ablate.scale")) b.scale=v->is_num()?float(v->num()):0;
        const size_t n=size_t(width)*b.k*b.points;
        if(!n || f.data_start()>f.file_size() || t->offset>f.file_size()-f.data_start() ||
           n>(f.file_size()-f.data_start()-t->offset)/4) throw std::invalid_argument("truncated control bank");
        b.directions.resize(n);
        std::memcpy(b.directions.data(),f.tensor_data(*t),n*4);
        b.normalize(layers,visits);
        return b;
    }
};
}
