// Compare 8-bit attention with a double-precision reference, and check that
// every batch size returns the same bits.
#include "glimmer/kernels/attn_int8.cuh"
#include "glimmer/kernels/attn_prep.cuh"
#include "glimmer/kernels/kv_quant.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
using namespace glimmer::target;
static void check(cudaError_t e){if(e)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> T* device(size_t n){T* p;check(cudaMalloc(&p,n*sizeof(T)));check(cudaMemset(p,0,n*sizeof(T)));return p;}
struct Rig {
    int heads,capacity,total,groups;
    bool global,packed;
    std::vector<B> q,k,v,gate;
    B *dq,*dk,*dv,*dg,*out;
    int *pos,*error;
    char* kv;
    Mean* sums;
    static constexpr int cells=(48<<20)/sizeof(Mean);
    size_t block()const{return packed?sizeof(KVPacked):sizeof(KVBlock);}
    Rig(int h,bool g,int n,bool p=false):heads(h),capacity(n),total(n),groups(h==32?2:1),global(g),packed(p){
        std::mt19937 rng(5);std::normal_distribution<float> nd;
        auto fill=[&](std::vector<B>& x,size_t n,float s){x.resize(n);for(auto& a:x)a=B(nd(rng)*s);};
        fill(q,size_t(n)*heads*128,1.f);fill(k,size_t(n)*groups*128,2.f);
        fill(v,size_t(n)*groups*128,.3f);fill(gate,size_t(n)*heads*128,1.f);
        // Correlated keys give peaked distributions, as in the model.
        for(int t=0;t<n;t++)for(int i=0;i<groups*128;i++){
            size_t at=size_t(t)*groups*128+i;
            k[at]=B(float(k[at])*.8f+2.f*float(q[size_t(t/7*5)*heads*128+i%128]));
        }
        dq=device<B>(512*heads*128);dk=device<B>(512*groups*128);dv=device<B>(512*groups*128);
        dg=device<B>(512*heads*128);out=device<B>(512*heads*128);
        pos=device<int>(1);error=device<int>(1);sums=device<Mean>(cells);
        kv=device<char>(size_t(global?(n+63)/64*2:ring8/32)*groups*block());
    }
    ~Rig(){for(void* p:{(void*)dq,(void*)dk,(void*)dv,(void*)dg,(void*)out,(void*)pos,(void*)error,(void*)sums,(void*)kv})cudaFree(p);}
    Attention view(){
        int unit=256;
        if(global)while(unit*128<capacity)unit*=2;
        return {kv,pos,error,heads,capacity,unit,global,packed};
    }
    // Queries may come from other rows than the keys.
    void step(int at,int m,int query=-1){
        if(query<0)query=at;
        size_t w=size_t(heads)*128,u=size_t(groups)*128;
        check(cudaMemcpy(dq,&q[query*w],m*w*2,cudaMemcpyHostToDevice));
        check(cudaMemcpy(dg,&gate[at*w],m*w*2,cudaMemcpyHostToDevice));
        check(cudaMemcpy(dk,&k[at*u],m*u*2,cudaMemcpyHostToDevice));
        check(cudaMemcpy(dv,&v[at*u],m*u*2,cudaMemcpyHostToDevice));
        check(cudaMemcpy(pos,&at,4,cudaMemcpyHostToDevice));
        attention8(view(),m,dq,dk,dv,dg,out,sums,cells,nullptr);
    }
    std::vector<B> run(const std::vector<int>& widths){
        std::vector<B> all(size_t(total)*heads*128);
        for(int at=0,i=0;at<total;i++){
            int m=std::min(widths[i%widths.size()],total-at);
            step(at,m);
            check(cudaMemcpy(&all[size_t(at)*heads*128],out,size_t(m)*heads*256,cudaMemcpyDeviceToHost));
            at+=m;
        }
        return all;
    }
    // Only the first of sixteen rows still sees the oldest tile of its window.
    // The others must not notice it, however rarely that would change a bit.
    void window_edge(int tries){
        // That tile must not be the last of its split.
        const int at=window+9*64-2,m=16;
        size_t w=size_t(heads)*128;
        std::vector<B> x(m*w),y(m*w);
        for(int i=0;i<tries;i++){
            int query=i*37%(total-m);
            step(at,m,query);
            check(cudaMemcpy(x.data(),out,m*w*2,cudaMemcpyDeviceToHost));
            for(int r=0;r<m;r++){
                step(at+r,1,query+r);
                check(cudaMemcpy(&y[r*w],out,w*2,cudaMemcpyDeviceToHost));
            }
            if(memcmp(x.data(),y.data(),m*w*2))throw std::runtime_error("attention depends on the batch at the window edge");
        }
    }
    // Largest relative error of some rows. With codes the reference rounds
    // like the cache, which leaves the error of the kernel and of ties: BF16
    // inputs often lie halfway between two codes.
    double error_of(const std::vector<B>& got,bool codes){
        auto code=[&](std::vector<double>& y,bool four){
            double m=0;for(double a:y)m=std::max(m,std::abs(a)/(four?112:127));
            for(int i=0;i<128;i+=8){
                double p=0;for(int j=0;j<8;j++)p=std::max(p,std::abs(y[i+j])/m);
                double s=four?m*std::clamp(std::ceil(p/7-1e-4),1.,16.):m;
                for(int j=0;j<8;j++)y[i+j]=std::nearbyint(y[i+j]/s)*s;
            }
        };
        double worst=0;
        #pragma omp parallel for reduction(max:worst) schedule(dynamic)
        for(int row=0;row<total;row+=std::max(1,total/61))for(int h=0;h<heads;h+=5){
            int g=h/(heads/groups);
            auto unit=[&](const B* x,int t,bool query,std::vector<double>& y){
                double s=0;for(int i=0;i<128;i++)s+=double(float(x[i]))*float(x[i]);
                s=(query?3.87:1)/std::sqrt(s/128+1e-5);
                for(int i=0;i<128;i++)y[i]=float(x[i])*s;
                if(!global)for(int i=0;i<64;i++){
                    double a=t/std::pow(500000.,i/64.),c=std::cos(a),n=std::sin(a),u=y[i],w=y[i+64];
                    y[i]=u*c-w*n;y[i+64]=w*c+u*n;
                }
                if(codes)code(y,false);
            };
            std::vector<double> x(128),z(128),y(128),p;
            unit(&q[(size_t(row)*heads+h)*128],row,true,x);
            double peak=-1e9,mass=0;
            int from=global?0:std::max(0,row-2047);
            for(int t=from;t<=row;t++){
                unit(&k[(size_t(t)*groups+g)*128],t,false,z);
                double d=0;for(int i=0;i<128;i++)d+=x[i]*z[i];
                p.push_back(d/std::sqrt(128.));peak=std::max(peak,p.back());
            }
            for(auto& a:p){a=std::exp(a-peak);mass+=a;}
            for(int t=from;t<=row;t++){
                for(int i=0;i<128;i++)z[i]=float(v[(size_t(t)*groups+g)*128+i]);
                if(codes)code(z,packed);
                for(int i=0;i<128;i++)y[i]+=p[t-from]/mass*z[i];
            }
            double e=0,n=0;
            for(int i=0;i<128;i++){
                size_t at=(size_t(row)*heads+h)*128+i;
                double r=y[i]/(1+std::exp(-double(float(gate[at]))));
                e+=std::pow(float(got[at])-r,2);n+=r*r;
            }
            worst=std::max(worst,std::sqrt(e/n));
        }
        return worst;
    }
};
__global__ void test_fp8_nan_code_kernel(const KV128Fp8* src, float* out) {
    uint4 r = dequant<KvFormat::Fp8>(src, 0, 0);
    const B* b = reinterpret_cast<const B*>(&r);
    for (int i = 0; i < 8; ++i) out[i] = float(b[i]);
}

// Verify bit-exact M=1 vs M=16 parity for selectable raw KV formats (Fp16, Bf16, Fp8),
// including Astra's exact boundary witness (global, H=32, bucket=8192, chunk=256, 48 MiB workspace,
// pos=31, Q*K=1.375 for 0..15 and 0 for 16..31, V[16]=1.3515625, gate=0) AND bounded 256K workspace!
static void test_selectable_kv_parity() {
    init_attention();
    constexpr int kHeads = 32;
    constexpr int kGroups = 2;
    constexpr int kCells = (48 << 20) / sizeof(Partial);

    B* dq = device<B>(128 * kHeads * 128);
    B* dk = device<B>(128 * kGroups * 128);
    B* dv = device<B>(128 * kGroups * 128);
    B* dg = device<B>(128 * kHeads * 128);
    B* dout = device<B>(128 * kHeads * 128);
    int* dpos = device<int>(1);
    int* derr = device<int>(1);
    Partial* dpart = device<Partial>(kCells);

    for (KvFormat fmt : {KvFormat::Fp16, KvFormat::Bf16, KvFormat::Fp8}) {
        const size_t hb = kv_global_head_bytes(fmt);
        const int cap_alloc = 256;
        char* ck = device<char>(size_t(cap_alloc) * kGroups * hb);
        char* cv = device<char>(size_t(cap_alloc) * kGroups * hb);

        // 1) Astra's exact M=1 vs M=16 witness at bucket=8192 and at bounded bucket=262144!
        for (int bucket : {8192, 262144}) {
            std::vector<B> hq(32 * kHeads * 128, B(0.f));
            std::vector<B> hk(32 * kGroups * 128, B(0.f));
            std::vector<B> hv(32 * kGroups * 128, B(0.f));
            std::vector<B> hg(32 * kHeads * 128, B(0.f));

            // Construct keys so post-RMSNorm Q*K ~= 1.375 on positions 0..15 and 0 on 16..31,
            // with V[16][0] = 1.3515625 and gate = 0.
            for (int t = 0; t < 32; ++t) {
                for (int h = 0; h < kHeads; ++h) {
                    hq[(size_t(t) * kHeads + h) * 128 + 0] = B(1.0f);
                }
                for (int g = 0; g < kGroups; ++g) {
                    if (t < 16) {
                        hk[(size_t(t) * kGroups + g) * 128 + 0] = B(0.355f);
                        hk[(size_t(t) * kGroups + g) * 128 + 1] = B(1.0f);
                    } else {
                        hk[(size_t(t) * kGroups + g) * 128 + 2] = B(1.0f);
                    }
                    if (t == 16) hv[(size_t(t) * kGroups + g) * 128 + 0] = B(1.3515625f);
                }
            }
            auto make_cache = [&]() {
                Cache c{ck, cv, dpos, bucket, kHeads, true, derr, false, kCells};
                c.fine = false;
                c.fmt = fmt;
                return c;
            };
            // Populate positions 0..31 via prepare()
            check(cudaMemcpy(dq, hq.data(), 32 * kHeads * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dk, hk.data(), 32 * kGroups * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dv, hv.data(), 32 * kGroups * 256, cudaMemcpyHostToDevice));
            int z0 = 0;
            check(cudaMemcpy(dpos, &z0, 4, cudaMemcpyHostToDevice));
            prepare(make_cache(), 32, dq, dk, dv, nullptr);

            // Save normalized Q so both M=1 and M=16 read exact identical normalized Q
            std::vector<B> norm_q(32 * kHeads * 128);
            check(cudaMemcpy(norm_q.data(), dq, 32 * kHeads * 256, cudaMemcpyDeviceToHost));

            // Run M=1 at pos=31
            int p31 = 31;
            check(cudaMemcpy(dpos, &p31, 4, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dq, &norm_q[31 * kHeads * 128], kHeads * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dg, &hg[31 * kHeads * 128], kHeads * 256, cudaMemcpyHostToDevice));
            attention(make_cache(), 1, 256, dq, dg, dout, dpart, {}, nullptr);
            std::vector<B> out_m1(kHeads * 128);
            check(cudaMemcpy(out_m1.data(), dout, kHeads * 256, cudaMemcpyDeviceToHost));

            // Run M=16 at pos=16, inspect row 15 (position 31)
            int p16 = 16;
            check(cudaMemcpy(dpos, &p16, 4, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dq, &norm_q[16 * kHeads * 128], 16 * kHeads * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dg, &hg[16 * kHeads * 128], 16 * kHeads * 256, cudaMemcpyHostToDevice));
            attention(make_cache(), 16, 256, dq, dg, dout, dpart, {}, nullptr);
            std::vector<B> out_m16(16 * kHeads * 128);
            check(cudaMemcpy(out_m16.data(), dout, 16 * kHeads * 256, cudaMemcpyDeviceToHost));

            if (std::memcmp(out_m1.data(), &out_m16[15 * kHeads * 128], kHeads * 256) != 0) {
                throw std::runtime_error("M=1 vs M=16 parity mismatch on selectable KV format " +
                                         std::to_string(int(fmt)) + " bucket " + std::to_string(bucket));
            }
        }

        // 2) Random multi-width batch parity (M=1 vs M=16 vs M=64) at bucket=262144
        {
            std::mt19937 rng(1182 + int(fmt));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            constexpr int N = 128;
            std::vector<B> hq(N * kHeads * 128), hk(N * kGroups * 128), hv(N * kGroups * 128), hg(N * kHeads * 128);
            for (auto& x : hq) x = B(nd(rng));
            for (auto& x : hk) x = B(nd(rng) * 1.5f);
            for (auto& x : hv) x = B(nd(rng) * 0.4f);
            for (auto& x : hg) x = B(nd(rng));

            auto run_seq = [&](const std::vector<int>& widths) {
                std::vector<B> all(N * kHeads * 128);
                int at = 0;
                for (size_t i = 0; at < N; ++i) {
                    int m = std::min(widths[i % widths.size()], N - at);
                    check(cudaMemcpy(dq, &hq[at * kHeads * 128], m * kHeads * 256, cudaMemcpyHostToDevice));
                    check(cudaMemcpy(dk, &hk[at * kGroups * 128], m * kGroups * 256, cudaMemcpyHostToDevice));
                    check(cudaMemcpy(dv, &hv[at * kGroups * 128], m * kGroups * 256, cudaMemcpyHostToDevice));
                    check(cudaMemcpy(dg, &hg[at * kHeads * 128], m * kHeads * 256, cudaMemcpyHostToDevice));
                    check(cudaMemcpy(dpos, &at, 4, cudaMemcpyHostToDevice));
                    Cache c{ck, cv, dpos, 262144, kHeads, true, derr, false, kCells};
                    c.fine = false;
                    c.fmt = fmt;
                    prepare(c, m, dq, dk, dv, nullptr);
                    attention(c, m, 256, dq, dg, dout, dpart, {}, nullptr);
                    check(cudaMemcpy(&all[at * kHeads * 128], dout, m * kHeads * 256, cudaMemcpyDeviceToHost));
                    at += m;
                }
                return all;
            };
            const auto r_serial = run_seq({1});
            const auto r_dflash = run_seq({16});
            const auto r_mixed  = run_seq({3, 16, 1, 7, 16});
            if (std::memcmp(r_serial.data(), r_dflash.data(), r_serial.size() * 2) != 0 ||
                std::memcmp(r_serial.data(), r_mixed.data(), r_serial.size() * 2) != 0) {
                throw std::runtime_error("multi-width parity mismatch on selectable KV format " +
                                         std::to_string(int(fmt)));
            }
        }
        cudaFree(ck);
        cudaFree(cv);
    }

    // 3) SM86 FP8 0x7F/0xFF reserved codepoint and +Inf input sanitization
    {
        KV128Fp8 hblk{};
        std::memset(hblk.bits, 0, sizeof(hblk.bits));
        hblk.bits[0] = 0x7Fu;
        hblk.bits[1] = 0xFFu;
        hblk.bits[2] = 0x38u; // +1.0f
        hblk.bits[3] = 0xB8u; // -1.0f
        hblk.scale = 2.0f;
        KV128Fp8* dblk = device<KV128Fp8>(1);
        float* ddec = device<float>(8);
        check(cudaMemcpy(dblk, &hblk, sizeof(hblk), cudaMemcpyHostToDevice));
        test_fp8_nan_code_kernel<<<1, 1>>>(dblk, ddec);
        check(cudaDeviceSynchronize());
        float hdec[8] = {};
        check(cudaMemcpy(hdec, ddec, sizeof(hdec), cudaMemcpyDeviceToHost));
        if (hdec[0] != 0.0f || hdec[1] != 0.0f || std::fabs(hdec[2] - 2.0f) > 1e-3f || std::fabs(hdec[3] + 2.0f) > 1e-3f) {
            throw std::runtime_error("SM86 FP8 0x7F/0xFF dequant check failed");
        }
        cudaFree(dblk);
        cudaFree(ddec);

        // Input +Inf on channel 0 must not poison finite channel 1 via Inf scale!
        KV128Fp8* ck = device<KV128Fp8>(2);
        KV128Fp8* cv = device<KV128Fp8>(2);
        std::vector<B> hq(kHeads * 128, B(1.0f)), hk(kGroups * 128, B(1.0f)), hv(kGroups * 128, B(0.0f));
        hv[0] = B(std::numeric_limits<float>::infinity());
        hv[1] = B(1.0f);
        int z0 = 0;
        check(cudaMemcpy(dq, hq.data(), kHeads * 256, cudaMemcpyHostToDevice));
        check(cudaMemcpy(dk, hk.data(), kGroups * 256, cudaMemcpyHostToDevice));
        check(cudaMemcpy(dv, hv.data(), kGroups * 256, cudaMemcpyHostToDevice));
        check(cudaMemcpy(dpos, &z0, 4, cudaMemcpyHostToDevice));
        Cache c{ck, cv, dpos, 256, kHeads, true, derr, false, kCells};
        c.fmt = KvFormat::Fp8;
        prepare(c, 1, dq, dk, dv, nullptr);
        check(cudaDeviceSynchronize());
        KV128Fp8 out_v{};
        check(cudaMemcpy(&out_v, cv, sizeof(out_v), cudaMemcpyDeviceToHost));
        if (!std::isfinite(out_v.scale) || out_v.scale <= 0.0f) {
            throw std::runtime_error("SM86 FP8 prepare produced non-finite scale on +Inf input");
        }
        cudaFree(ck);
        cudaFree(cv);
    }

    for (void* p : {(void*)dq, (void*)dk, (void*)dv, (void*)dg, (void*)dout, (void*)dpos, (void*)derr, (void*)dpart}) {
        cudaFree(p);
    }
    std::printf("selectable KV parity (Fp16/Bf16/Fp8 M=1 vs M=16, 8K & 256K, +Inf/0x7F): PASS\n");
}

// Regression test for P1-1: populated long KV (> 2048 live tokens) at capacity=262144, bucket=262144,
// H=32, 48 MiB workspace where unified_chunk == 2048. Under GLIMMER_STRICT_FP32=1, ordered_attention
// runs with n = 2048 (> old fixed float a[1024]) and must match CPU FP64 reference with zero OOB
// and bit-exact M=1 vs M=16 parity.
static void test_strict_fp32_long_kv_chunk2048() {
    init_attention();
    constexpr int kHeads = 32;
    constexpr int kGroups = 2;
    constexpr int kCells = (48 << 20) / sizeof(Partial);
    constexpr int kCapacity = 262144;
    constexpr int N = 2560; // split 0 has 2048 live tokens (> 1024), split 1 has 512 live tokens

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<B> hq(size_t(N) * kHeads * 128);
    std::vector<B> hk(size_t(N) * kGroups * 128);
    std::vector<B> hv(size_t(N) * kGroups * 128);
    std::vector<B> hg(size_t(N) * kHeads * 128);
    for (auto& x : hq) x = B(nd(rng) * 0.8f);
    for (auto& x : hk) x = B(nd(rng) * 1.2f);
    for (auto& x : hv) x = B(nd(rng) * 0.4f);
    for (auto& x : hg) x = B(nd(rng) * 0.7f);
    // Concentrate some attention mass across both halves of split 0 (t=42 and t=1700 > 1024)
    // and split 1 (t=2400) so any OOB or truncation of a[1024..2047] immediately diverges!
    for (int t : {42, 1700, 2400}) {
        for (int g = 0; g < kGroups; ++g) {
            for (int d = 0; d < 128; ++d) {
                hk[(size_t(t) * kGroups + g) * 128 + d] = hq[(size_t(N - 1) * kHeads + g * 16) * 128 + d];
                hv[(size_t(t) * kGroups + g) * 128 + d] = B(t == 1700 ? 1.5f : (t == 2400 ? -0.75f : 0.5f));
            }
        }
    }

    // Precompute exact CPU FP64 reference for query row pos = N - 1 across all 32 heads.
    auto rms_unit = [](const B* x, bool query, double out[128]) {
        double s = 0.0;
        for (int d = 0; d < 128; ++d) {
            double v = double(float(x[d]));
            s += v * v;
        }
        const double inv = 1.0 / std::sqrt(s / 128.0 + 1e-5);
        for (int d = 0; d < 128; ++d) {
            double v = double(float(x[d])) * inv;
            out[d] = query ? double(float(B(float(v * 3.87)))) : v;
        }
    };
    std::vector<double> ref(size_t(kHeads) * 128, 0.0);
    {
        std::vector<double> kn(size_t(N) * kGroups * 128);
        for (int t = 0; t < N; ++t) {
            for (int g = 0; g < kGroups; ++g) {
                rms_unit(&hk[(size_t(t) * kGroups + g) * 128], false, &kn[(size_t(t) * kGroups + g) * 128]);
            }
        }
        double qn[128];
        std::vector<double> scores(N);
        for (int h = 0; h < kHeads; ++h) {
            const int g = h / (kHeads / kGroups);
            rms_unit(&hq[(size_t(N - 1) * kHeads + h) * 128], true, qn);
            double peak = -1e30;
            for (int t = 0; t < N; ++t) {
                const double* kz = &kn[(size_t(t) * kGroups + g) * 128];
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += qn[d] * kz[d];
                scores[t] = dot * 0.08838834764831845;
                if (scores[t] > peak) peak = scores[t];
            }
            double mass = 0.0;
            for (int t = 0; t < N; ++t) {
                scores[t] = std::exp(scores[t] - peak);
                mass += scores[t];
            }
            double acc[128] = {};
            for (int t = 0; t < N; ++t) {
                const double w = scores[t] / mass;
                const B* vz = &hv[(size_t(t) * kGroups + g) * 128];
                for (int d = 0; d < 128; ++d) acc[d] += w * double(float(vz[d]));
            }
            for (int d = 0; d < 128; ++d) {
                const double gv = double(float(hg[(size_t(N - 1) * kHeads + h) * 128 + d]));
                ref[size_t(h) * 128 + d] = acc[d] / (1.0 + std::exp(-gv));
            }
        }
    }

    B* dq = device<B>(128 * kHeads * 128);
    B* dk = device<B>(128 * kGroups * 128);
    B* dv = device<B>(128 * kGroups * 128);
    B* dg = device<B>(128 * kHeads * 128);
    B* dout = device<B>(128 * kHeads * 128);
    int* dpos = device<int>(1);
    int* derr = device<int>(1);
    Partial* dpart = device<Partial>(kCells);

    for (KvFormat fmt : {KvFormat::Fp16, KvFormat::Bf16, KvFormat::Fp8}) {
        const size_t hb = kv_global_head_bytes(fmt);
        char* ck = device<char>(size_t(N) * kGroups * hb);
        char* cv = device<char>(size_t(N) * kGroups * hb);

        Cache c{ck, cv, dpos, kCapacity, kHeads, true, derr, false, kCells};
        c.fine = false;
        c.fmt = fmt;
        if (unified_chunk(c, 256) != 256) {
            throw std::runtime_error("P1-1 expected invariant unified_chunk == 256");
        }
        if (unified_chunk(c, 2048) != 2048) {
            throw std::runtime_error("P1-1 expected invariant unified_chunk == 2048");
        }

        // Populate all N=2560 live KV rows in 128-row steps.
        for (int at = 0; at < N; at += 128) {
            const int m = std::min(128, N - at);
            check(cudaMemcpy(dq, &hq[size_t(at) * kHeads * 128], size_t(m) * kHeads * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dk, &hk[size_t(at) * kGroups * 128], size_t(m) * kGroups * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dv, &hv[size_t(at) * kGroups * 128], size_t(m) * kGroups * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dpos, &at, 4, cudaMemcpyHostToDevice));
            prepare(c, m, dq, dk, dv, nullptr);
        }
        check(cudaDeviceSynchronize());

        // Test BOTH explicit chunk=2048 (n=2048 > 1024 in ordered_attention dynamic smem)
        // AND default chunk=256 at bucket=262144 / 48 MiB (M=1 single-wave vs M=16 6-wave fold).
        for (int test_chunk : {2048, 256}) {
            const int pos_m1 = N - 1;
            check(cudaMemcpy(dq, &hq[size_t(pos_m1) * kHeads * 128], size_t(kHeads) * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dk, &hk[size_t(pos_m1) * kGroups * 128], size_t(kGroups) * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dv, &hv[size_t(pos_m1) * kGroups * 128], size_t(kGroups) * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dg, &hg[size_t(pos_m1) * kHeads * 128], size_t(kHeads) * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dpos, &pos_m1, 4, cudaMemcpyHostToDevice));
            prepare(c, 1, dq, dk, dv, nullptr);
            attention(c, 1, test_chunk, dq, dg, dout, dpart, {}, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<B> out_m1(size_t(kHeads) * 128);
            check(cudaMemcpy(out_m1.data(), dout, out_m1.size() * 2, cudaMemcpyDeviceToHost));

            const int pos_m16 = N - 16;
            check(cudaMemcpy(dq, &hq[size_t(pos_m16) * kHeads * 128], size_t(16) * kHeads * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dk, &hk[size_t(pos_m16) * kGroups * 128], size_t(16) * kGroups * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dv, &hv[size_t(pos_m16) * kGroups * 128], size_t(16) * kGroups * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dg, &hg[size_t(pos_m16) * kHeads * 128], size_t(16) * kHeads * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dpos, &pos_m16, 4, cudaMemcpyHostToDevice));
            prepare(c, 16, dq, dk, dv, nullptr);
            attention(c, 16, test_chunk, dq, dg, dout, dpart, {}, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<B> out_m16(size_t(16) * kHeads * 128);
            check(cudaMemcpy(out_m16.data(), dout, out_m16.size() * 2, cudaMemcpyDeviceToHost));

            const B* m16_last = &out_m16[size_t(15) * kHeads * 128];
            if (std::memcmp(out_m1.data(), m16_last, out_m1.size() * 2) != 0) {
                throw std::runtime_error("P1-1 M=1 vs M=16 parity mismatch on long populated KV chunk=" +
                                         std::to_string(test_chunk));
            }

            double max_abs = 0.0;
            for (size_t i = 0; i < out_m1.size(); ++i) {
                const double got = double(float(out_m1[i]));
                if (!std::isfinite(got)) {
                    throw std::runtime_error("P1-1 non-finite output on long populated KV chunk=" +
                                             std::to_string(test_chunk));
                }
                max_abs = std::max(max_abs, std::fabs(got - ref[i]));
            }
            const double tol = (fmt == KvFormat::Fp8) ? 0.08 : 0.025;
            if (max_abs > tol) {
                throw std::runtime_error("P1-1 long populated KV max_abs_err=" + std::to_string(max_abs) +
                                         " exceeds tol=" + std::to_string(tol) +
                                         " for fmt=" + std::to_string(int(fmt)) +
                                         " chunk=" + std::to_string(test_chunk));
            }
        }

        cudaFree(ck);
        cudaFree(cv);
    }

    for (void* p : {(void*)dq, (void*)dk, (void*)dv, (void*)dg, (void*)dout, (void*)dpos, (void*)derr, (void*)dpart}) {
        cudaFree(p);
    }
    std::printf("long populated KV chunk=2048 & chunk=256/256K-waves (N=2560 > 1024, Fp16/Bf16/Fp8): PASS\n");
}

// Regression test for P1-2: exact M=1 vs M=16 parity across BOTH bucket boundaries:
//   - 48384 (1 wave) vs 48640 (2 ordered waves)
//   - 96768 (Astra exact counterexample) vs 97280 (3 ordered waves)
// at H=32, 48 MiB workspace, chunk=256 across all 5 KV formats.
static void test_bucket_boundary_m1_vs_m16_parity() {
    init_attention();
    constexpr int kHeads = 32;
    constexpr int kGroups = 2;
    constexpr int kCells = (48 << 20) / sizeof(Partial);
    constexpr int kBucketWave1 = 48384;
    constexpr int kBucketWave2 = 48640;
    constexpr int kBucketM1 = 96768;
    constexpr int kBucketM16 = 97280;
    constexpr int kTargetPos = 96753;

    B* dq = device<B>(16 * kHeads * 128);
    B* dk = device<B>(16 * kGroups * 128);
    B* dv = device<B>(16 * kGroups * 128);
    B* dg = device<B>(16 * kHeads * 128);
    B* dout = device<B>(16 * kHeads * 128);
    int* dpos = device<int>(1);
    int* derr = device<int>(1);
    Partial* dpart = device<Partial>(kCells);

    std::vector<B> hq(16 * kHeads * 128, B(0.f));
    std::vector<B> hk_hi(16 * kGroups * 128, B(0.f));
    std::vector<B> hk_zero(16 * kGroups * 128, B(0.f));
    std::vector<B> hk_neg(16 * kGroups * 128, B(0.f));
    std::vector<B> hv_zero(16 * kGroups * 128, B(0.f));
    std::vector<B> hv_hit(16 * kGroups * 128, B(0.f));
    std::vector<B> hg(16 * kHeads * 128, B(0.f));

    for (int t = 0; t < 16; ++t) {
        for (int h = 0; h < kHeads; ++h) {
            hq[(size_t(t) * kHeads + h) * 128 + 0] = B(1.0f);
        }
        for (int g = 0; g < kGroups; ++g) {
            // Post-RMSNorm Q*K ~= 1.375 on 0..15, 0 on 512..527, negative on neutral slots
            hk_hi[(size_t(t) * kGroups + g) * 128 + 0] = B(0.355f);
            hk_hi[(size_t(t) * kGroups + g) * 128 + 1] = B(1.0f);
            hk_zero[(size_t(t) * kGroups + g) * 128 + 2] = B(1.0f);
            hk_neg[(size_t(t) * kGroups + g) * 128 + 0] = B(-1.0f);
            if (t == 0) hv_hit[(size_t(t) * kGroups + g) * 128 + 0] = B(1.3515625f);
        }
    }

    for (KvFormat fmt : {KvFormat::Fp16, KvFormat::Bf16, KvFormat::Fp8, KvFormat::Int8, KvFormat::Q4}) {
        const size_t hb = kv_global_head_bytes(fmt);
        char* ck = device<char>(size_t(kBucketM16) * kGroups * hb);
        char* cv = device<char>(size_t(kBucketM16) * kGroups * hb);

        auto make_cache = [&](int bucket) {
            Cache c{ck, cv, dpos, bucket, kHeads, true, derr, fmt == KvFormat::Int8, kCells};
            c.fine = false;
            c.fmt = fmt;
            return c;
        };

        const Cache c_w1 = make_cache(kBucketWave1);
        const Cache c_w2 = make_cache(kBucketWave2);
        const Cache c_m1 = make_cache(kBucketM1);
        const Cache c_m16 = make_cache(kBucketM16);
        if (unified_chunk(c_w1, 256) != 256 || unified_chunk(c_w2, 256) != 256 ||
            unified_chunk(c_m1, 256) != 256 || unified_chunk(c_m16, 256) != 256) {
            throw std::runtime_error("P1-2 unified_chunk must stay invariant (256) across all buckets");
        }

        // Populate positions 0..15 (high Q*K), 512..527 (V[512]=1.3515625),
        // 48350..48384 (1-wave vs 2-wave boundary), and 96738..96768 (Astra boundary).
        auto write_block = [&](int pos_start, const std::vector<B>& hk_src, const std::vector<B>& hv_src) {
            check(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dk, hk_src.data(), hk_src.size() * 2, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dv, hv_src.data(), hv_src.size() * 2, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dpos, &pos_start, 4, cudaMemcpyHostToDevice));
            prepare(c_m16, 16, dq, dk, dv, nullptr);
        };
        write_block(0, hk_hi, hv_zero);
        write_block(512, hk_zero, hv_hit);
        write_block(48368 - 15, hk_neg, hv_zero);
        write_block(48368, hk_neg, hv_zero);
        write_block(kTargetPos - 15, hk_neg, hv_zero);
        write_block(kTargetPos, hk_neg, hv_zero);
        check(cudaDeviceSynchronize());

        auto eval_at = [&](const Cache& c, int pos_start, int rows, int pick_row) {
            check(cudaMemcpy(dq, hq.data(), size_t(rows) * kHeads * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dk, hk_neg.data(), size_t(rows) * kGroups * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dv, hv_zero.data(), size_t(rows) * kGroups * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dg, hg.data(), size_t(rows) * kHeads * 256, cudaMemcpyHostToDevice));
            check(cudaMemcpy(dpos, &pos_start, 4, cudaMemcpyHostToDevice));
            prepare(c, rows, dq, dk, dv, nullptr);
            attention(c, rows, 256, dq, dg, dout, dpart, {}, nullptr);
            check(cudaDeviceSynchronize());
            std::vector<B> out(size_t(kHeads) * 128);
            check(cudaMemcpy(out.data(), dout + size_t(pick_row) * kHeads * 128, out.size() * 2, cudaMemcpyDeviceToHost));
            return out;
        };

        // 1) Single-wave (48384) vs 2-wave ordered fold (48640) exact bit parity
        const auto w1_m1  = eval_at(c_w1, 48369,      1,  0);
        const auto w1_m16 = eval_at(c_w1, 48369 - 15, 16, 15);
        const auto w2_m16 = eval_at(c_w2, 48369,      16, 0);
        if (std::memcmp(w1_m1.data(), w1_m16.data(), w1_m1.size() * 2) != 0 ||
            std::memcmp(w1_m1.data(), w2_m16.data(), w1_m1.size() * 2) != 0) {
            throw std::runtime_error("P1-2 1-wave vs 2-wave parity mismatch (48384 vs 48640) for fmt=" +
                                     std::to_string(int(fmt)));
        }

        // 2) Astra's exact 96768 (M=1 1-wave) vs 97280 (M=16 3-wave ordered fold) parity
        const auto m1_low_bkt  = eval_at(c_m1,  kTargetPos,      1,  0); // M=1,  bucket=96768
        const auto m16_hi_bkt  = eval_at(c_m16, kTargetPos,      16, 0); // M=16, bucket=97280 (row 0 = 96753)
        const auto m16_low_bkt = eval_at(c_m1,  kTargetPos - 15, 16, 15); // M=16, bucket=96768 (row 15 = 96753)
        const auto m1_hi_bkt   = eval_at(c_m16, kTargetPos,      1,  0); // M=1,  bucket=97280

        if (std::memcmp(m1_low_bkt.data(), m16_hi_bkt.data(), m1_low_bkt.size() * 2) != 0 ||
            std::memcmp(m1_low_bkt.data(), m16_low_bkt.data(), m1_low_bkt.size() * 2) != 0 ||
            std::memcmp(m1_low_bkt.data(), m1_hi_bkt.data(), m1_low_bkt.size() * 2) != 0) {
            throw std::runtime_error("P1-2 M=1 vs M=16 bucket-boundary parity mismatch (96768 vs 97280) for fmt=" +
                                     std::to_string(int(fmt)));
        }

        cudaFree(ck);
        cudaFree(cv);
    }

    for (void* p : {(void*)dq, (void*)dk, (void*)dv, (void*)dg, (void*)dout, (void*)dpos, (void*)derr, (void*)dpart}) {
        cudaFree(p);
    }
    std::printf("bucket-boundary M=1 vs M=16 parity (96768 vs 97280, cap=262144, all 5 formats): PASS\n");
}

int main(int c,char** v)try{
    if(c>1){
        // timing: heads global capacity rows position [packed]
        int h=atoi(v[1]),g=atoi(v[2]),n=atoi(v[3]),m=atoi(v[4]),at=atoi(v[5]);
        Rig a(h,g,std::min(n,4096),c>6);a.capacity=n;
        if(g){cudaFree(a.kv);a.kv=device<char>(size_t(n/32)*a.groups*a.block());}
        a.step(0,std::min(m,512));
        check(cudaMemcpy(a.pos,&at,4,cudaMemcpyHostToDevice));
        cudaStream_t st;check(cudaStreamCreate(&st));
        cudaEvent_t x,y;check(cudaEventCreate(&x));check(cudaEventCreate(&y));float ms;
        int reps=g&&n>65536?20:200;
        // Reach the working clock first.
        for(auto from=std::chrono::steady_clock::now();std::chrono::steady_clock::now()-from<std::chrono::milliseconds(700);){
            for(int i=0;i<20;i++)attention8(a.view(),m,a.dq,a.dk,a.dv,a.dg,a.out,a.sums,a.cells,st);
            check(cudaStreamSynchronize(st));
        }
        for(int k=0;k<2;k++){
            check(cudaEventRecord(x,st));
            for(int i=0;i<reps;i++)attention8(a.view(),m,a.dq,a.dk,a.dv,a.dg,a.out,a.sums,a.cells,st);
            check(cudaEventRecord(y,st));check(cudaEventSynchronize(y));check(cudaEventElapsedTime(&ms,x,y));
        }
        double pairs=double(m)*h*(g?at:2048);
        std::printf("heads %d %s capacity %d rows %d at %d: %.1f us, %.1f TMAC/s, %.0f GB/s of KV\n",h,g?"global":"local",n,m,at,
                    ms*1e3/reps,pairs*256*reps/ms*1e-9,double(g?at:2048)*a.groups*(a.block()/32.)*reps/ms*1e-6);
        return 0;
    }
    for(int heads:{32,16,8})for(int kind:{0,1,2}){
        bool global=kind<2,packed=kind==1;
        Rig a(heads,global,3000,packed);
        auto wide=a.run({512,512,64,16});
        double e=a.error_of(wide,true),all=a.error_of(wide,false);
        std::printf("heads %d %s error %.4f, with that of the codes %.4f\n",heads,packed?"4-bit":global?"global":"local",e,all);
        if(!(e<(packed?.2:.02)&&all<(packed?1.:.15)))throw std::runtime_error("attention error");
        for(auto widths:{std::vector<int>{1,16,3,7},std::vector<int>{64,128,5,256,9}}){
            auto other=a.run(widths);
            if(memcmp(other.data(),wide.data(),wide.size()*2))throw std::runtime_error("attention depends on the batch");
        }
        if(!global)a.window_edge(2000);
    }
    test_selectable_kv_parity();
    test_strict_fp32_long_kv_chunk2048();
    test_bucket_boundary_m1_vs_m16_parity();
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
