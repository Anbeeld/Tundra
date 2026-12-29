// SPDX-License-Identifier: MIT
#define GLIMMER_KV_EXT 1
#include "glimmer_kv_ext_attn.cuh"
#include "glimmer_kernels.cuh"
#include <cstdio>
#include <vector>
#include <stdexcept>

using namespace strata::glimmer;
using namespace strata::core;
using Config = GlimmerKvExtConfig;

static void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static void require(bool ok,const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
struct Memory {
    std::vector<void*> buffers;
    template<class T> T* get(size_t count) {
        T* p;
        check(cudaMallocManaged(&p,count*sizeof(T)));
        buffers.push_back(p);
        return p;
    }
    ~Memory() { for (auto p:buffers) cudaFree(p); }
};

static void exercise(Config cfg,bool swa,bool encoder_only=false) {
    Memory mem;
    constexpr int rows=257;
    GlimmerLayerKvExt a;
    a.init(cfg,swa,rows,rows);
    a.partial=mem.get<float>(ext::partial_floats);
    auto pos=mem.get<int>(1);
    auto query=mem.get<float>(rows*4096);
    auto out=mem.get<float>(rows*4096);
    for (int i=0;i<rows*4096;++i) query[i]=sinf(i*.013f);
    std::vector<float> decoded[2];
    for (int s=0;s<2;++s) {
        auto exact=mem.get<half>(rows*256);
        a.exact[s]=exact;
        decoded[s].resize(rows*256);
        for (int i=0;i<rows*256;++i) exact[i]=half(sinf((i+31*s)*.137f)+cosf(i*.031f));
        if (cfg.k) {
            const int bytes=4*kvarn_slice_bytes(s ? cfg.v : cfg.k);
            a.tiles[s]=mem.get<uint8_t>(bytes);
            a.preview[s]=mem.get<uint8_t>(bytes);
        } else {
            const bool q4=cfg.standard==Config::Q4;
            a.tiles[s]=mem.get<uint8_t>(rows*(q4 ? 144 : 272));
            for (int t=0;t<rows;++t) for (int i=0;i<256;++i) {
                int code=((t*17+i*7+s*3)%(q4 ? 16 : 255))-(q4 ? 8 : 127);
                float scale=q4 ? .125f : .0078125f;
                decoded[s][t*256+i]=code*scale;
                auto p=a.tiles[s]+t*(q4 ? 144 : 272);
                if (q4) {
                    p+=18*(i/32);
                    *reinterpret_cast<half*>(p)=half(scale);
                    if (i%32<16) p[2+i%16]=uint8_t(code+8);
                    else p[2+i%16]|=uint8_t((code+8)<<4);
                } else {
                    p[i]=uint8_t(code);
                    reinterpret_cast<half*>(p+256)[i/32]=half(scale);
                }
            }
        }
    }
    check(encode_ext(a,nullptr,rows,nullptr));
    check(cudaDeviceSynchronize());
    if (cfg.k) for (int s=0;s<2;++s) {
        const int bits=s ? cfg.v : cfg.k;
        std::vector<uint8_t> cpu(kvarn_slice_bytes(bits));
        std::vector<float> input(128*128);
        for (int g=0;g<a.boundary(rows);++g) for (int h=0;h<2;++h) {
            for (int i=0;i<128*128;++i)
                input[i]=float(static_cast<half*>(a.exact[s])[g*32768+i/128*256+h*128+i%128]);
            require(kv_kvarn_encode_tile_cpu(input.data(),cpu.data(),128,bits),"CPU encode");
            require(!memcmp(cpu.data(),a.tiles[s]+(g*2+h)*cpu.size(),cpu.size()),"encoder byte mismatch");
            require(kv_kvarn_decode_tile_cpu(cpu.data(),input.data(),128,bits),"CPU decode");
            for (int i=0;i<128*128;++i)
                decoded[s][g*32768+i/128*256+h*128+i%128]=input[i];
        }
    }
    if (encoder_only) return;
    auto launch=[&](int start,int n) {
        *pos=start;
        check(ext::launch(a,kernels::ExtIO{query+4096*start,out+4096*start},pos,n,nullptr));
        check(cudaDeviceSynchronize());
    };
    auto verify=[&](int q) {
        int cut=cfg.k ? std::max(0,q-cfg.tail)/128*128 : std::max(0,q+1-cfg.tail);
        for (int h=0;h<32;++h) {
            float acc[128]={}, mass=0;
            int idx=q*4096+h*128;
            for (int t=0;t<=q;++t) {
                auto read=[&](int s,int i) {
                    int j=t*256+(h/16)*128+i;
                    return t<cut ? decoded[s][j] : float(static_cast<half*>(a.exact[s])[j]);
                };
                float dot=0;
                for (int i=0;i<128;++i) dot+=read(0,i)*query[idx+i];
                float weight=expf(dot/sqrtf(128.f));
                mass+=weight;
                for (int i=0;i<128;++i) acc[i]+=weight*read(1,i);
            }
            for (int i=0;i<128;++i)
                require(fabsf(out[idx+i]-acc[i]/mass)<3e-5f,"FP32 attention mismatch");
        }
    };
    launch(0,rows);
    for (int q:{126,127,128,255,256}) verify(q);
    for (int q:{126,127,128,255,256}) { launch(q,1); verify(q); }
    if (cfg.k && !cfg.tail) {
        // Compare the same queries using provisional and sealed tiles, including
        // the first row of a width-16 verification starting at position 136.
        for (int start : {126, 136}) {
            launch(start, 16);
            std::vector<float> wide(out + start*4096, out + (start+16)*4096);
            for (int r = 0; r < 16; ++r) {
                launch(start+r, 1);
                require(!memcmp(wide.data()+r*4096, out+(start+r)*4096, 4096*sizeof(float)),
                        "width-one and width-16 attention differ");
            }
        }
        a.rollback(127);
        auto k=static_cast<half*>(a.exact[0]);
        std::vector<half> clean(k+127*256,k+129*256);
        std::vector<uint8_t> before(a.tiles[0],a.tiles[0]+2*kvarn_slice_bytes(cfg.k));
        std::fill(k+127*256,k+129*256,half(42.f));
        launch(127,2);
        require(!memcmp(before.data(),a.tiles[0],before.size()),"provisional write reached tile");
        a.rollback(127);
        std::copy(clean.begin(),clean.end(),k+127*256);
        check(encode_ext(a,nullptr,128,nullptr));
        check(cudaDeviceSynchronize());
        a.record_commit(128);
        launch(128,1);
        verify(128);
        a.record_commit(129);
        require(a.committed_groups==1,"commit boundary");
    }
}

static void wrapped_swa() {
    Memory mem;
    GlimmerLayerKvExt a;
    a.init({6,4,2048},true,8192,128);
    require(a.native_exact && !a.groups && !a.tiles[0] && !a.tiles[1],"native allocation");
    auto pos=mem.get<int>(1);
    *pos=a.ring+77;
    auto q=mem.get<float>(4096);
    auto out=mem.get<float>(4096);
    std::fill_n(q,4096,0.f);
    a.partial=mem.get<float>(ext::partial_floats);
    auto k=mem.get<half>(a.ring*256);
    auto v=mem.get<half>(a.ring*256);
    a.exact[0]=k;
    a.exact[1]=v;
    std::fill_n(k,a.ring*256,half(0.f));
    std::fill_n(v,a.ring*256,half(99.f));
    for(int t=*pos-2047;t<=*pos;++t)
        std::fill_n(v+t%a.ring*256,256,half(t==*pos-2047 ? 2048.f : 0.f));
    check(ext::launch(a,kernels::ExtIO{q,out},pos,1,nullptr));
    check(cudaDeviceSynchronize());
    for(int i=0;i<4096;++i)require(out[i]==1.f,"wrapped SWA mask");
    a.record_commit(*pos+1);
    require(a.can_resume(*pos) && !a.can_resume(1),"expired exact prefix");
}

static void isolated_slots(int device) {
    check(cudaSetDevice(device));
    check(init_ext_encoder());
    Memory mem;
    GlimmerLayerKvExt slots[2];
    auto pos = mem.get<int>(2);
    auto q = mem.get<float>(4096);
    auto out = mem.get<float>(8192);
    std::fill_n(q, 4096, 0.f);
    for (int s = 0; s < 2; ++s) {
        auto& a = slots[s];
        a.init({4,4,128}, false, 512, 128);
        a.partial = mem.get<float>(ext::partial_floats);
        pos[s] = 256 + 128 * s;
        for (int side = 0; side < 2; ++side) {
            auto exact = mem.get<half>(a.ring * 256);
            std::fill_n(exact, a.ring * 256, half(side ? (s ? -2.f : 2.f) : 0.f));
            a.exact[side] = exact;
            a.tiles[side] = mem.get<uint8_t>(a.groups * 2 * kvarn_slice_bytes(4));
        }
    }
    for (int s = 0; s < 2; ++s) {
        auto& a = slots[s];
        const int end = 256 + 128 * s;
        check(encode_ext(a, nullptr, end, nullptr));
        a.record_commit(end);
        check(ext::launch(a, kernels::ExtIO{q, out + 4096*s}, pos + s, 1, nullptr));
    }
    check(cudaDeviceSynchronize());
    for (int i = 0; i < 4096; ++i)
        require(out[i] > 1.f && out[4096+i] < -1.f, "slot KV contamination");
    slots[1].rollback(255);
    require(slots[1].committed_groups == 0 && slots[1].high_water == 384 &&
            slots[0].committed_tokens == 256 && slots[0].committed_groups == 1, "slot rollback");
    slots[0].rollback(0);
    require(!slots[0].high_water && slots[1].committed_tokens == 255, "slot reset");
    printf("GPU %d independent slot commits and rollback passed\n", device);
}

int main() try {
    Config cfg{4,4,128};
    require(cfg.supported(2,1) && cfg.supported(1,2) && !cfg.supported(2,2) &&
            !cfg.supported(1,3), "device/slot geometry");
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    for (int d = 0; d < std::min(2, devices); ++d) isolated_slots(d);
    check(cudaSetDevice(0));
    wrapped_swa();
    check(init_ext_encoder());
    for (int b=2;b<=8;++b) exercise({b,b,0},false,true);
    puts("D128 CPU/GPU encoder bytes match for bits 2..8");
    for (bool local:{false,true}) {
        GlimmerLayerKvExt layer;
        layer.init({6,4,2048},local,8192,256);
        require(layer.native_exact==local && (layer.groups==0)==local,"SWA collapse");
        for (Config cfg:{Config{4,4,0},Config{6,6,0},Config{6,4,0},Config{6,4,128},
                         Config{0,0,128,Config::Q8},Config{0,0,128,Config::Q4}})
            exercise(cfg,local);
    }
    puts("Global/SWA FP32 prefill and split decode parity, collapse and rollback passed");
    return 0;
} catch (const std::exception& error) {
    fprintf(stderr,"%s\n",error.what());
    return 1;
}
