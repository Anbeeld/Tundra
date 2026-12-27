// SPDX-License-Identifier: MIT
#define SHUNTMOD_EXPERT_KERNELS
#include "shuntmod/experts/ram_cpu_lane.hpp"
#include "strata/platform/aux_cpus.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#define SM_X86_SIMD
#include <immintrin.h>
#endif

namespace shuntmod::experts {
namespace {
using namespace detail;

template<class F>
auto dispatch(Quant type, F fn) {
    switch (type) {
#define CASE(Q) case Quant::Q: return fn.template operator()<Quant::Q>()
    CASE(Q8_0); CASE(Q3_K); CASE(Q4_K); CASE(Q5_K); CASE(Q6_K);
    CASE(IQ3_XXS); CASE(IQ3_S); CASE(IQ4_XS);
#undef CASE
    default: throw std::invalid_argument("unknown expert quantization");
    }
}

int scalar(const int8_t* a, const int8_t* b) {
    int sum = 0;
    for (int i = 0; i < 16; ++i) sum += int(a[i]) * int(b[i]);
    return sum;
}

#ifdef SM_X86_SIMD
// Unpack a complete lane at once. All loads are unaligned (GGUF strides
// are not vector-aligned). Widen both signed operands before multiplying:
// two adjacent (-128)*(-128) products must not saturate at 32767.
#define SM_AVX __attribute__((target("avx2,f16c")))
SM_AVX inline __m128i load16(const void* p) {
    return _mm_loadu_si128(static_cast<const __m128i*>(p));
}
SM_AVX inline int reduce(__m256i sums) {
    auto v = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_srli_si128(v, 4)));
}
SM_AVX inline __m128i field(__m128i x, int shift, int mask) {
    return _mm_and_si128(_mm_srl_epi16(x, _mm_cvtsi32_si128(shift)), _mm_set1_epi8(char(mask)));
}

SM_AVX inline __m256i product16(const uint8_t* w, const int8_t* a) {
    return _mm256_madd_epi16(_mm256_cvtepi8_epi16(load16(w)),_mm256_cvtepi8_epi16(load16(a)));
}

// Fold four independent 16-element integer products without changing the
// order of the two FP32 multiplies or merging adjacent activation lanes.
SM_AVX inline __m128 q8_pair(const uint8_t* w, const Act32* a) {
    const auto p=_mm256_hadd_epi32(product16(w+2,a[0].q),product16(w+18,a[0].q+16));
    const auto q=_mm256_hadd_epi32(product16(w+36,a[1].q),product16(w+52,a[1].q+16));
    const auto halves=_mm256_hadd_epi32(p,q);
    const auto sums=_mm_add_epi32(_mm256_castsi256_si128(halves),_mm256_extracti128_si256(halves,1));
    const auto scales=_mm_cvtph_ps(_mm_setr_epi16(u16(w),u16(w),u16(w+34),u16(w+34),0,0,0,0));
    const auto acts=_mm_setr_ps(a[0].scale,a[0].scale,a[1].scale,a[1].scale);
    return _mm_mul_ps(_mm_mul_ps(_mm_cvtepi32_ps(sums),scales),acts);
}
template<Quant T>
SM_AVX inline __m128i unpack(const uint8_t* b, int h) {
    const int g=h/2, j=(h&1)*16;
    if constexpr (T==Quant::Q8_0) {
        return load16(b+2+j);
    } else if constexpr (T==Quant::Q4_K || T==Quant::Q5_K) {
        const int start=T==Quant::Q4_K ? 16 : 48;
        auto q=field(load16(b+start+32*(g/2)+j),4*(g&1),15);
        if constexpr (T==Quant::Q5_K)
            q=_mm_or_si128(q,_mm_slli_epi16(field(load16(b+16+j),g,1),4));
        return q;
    } else if constexpr (T==Quant::Q3_K) {
        auto q=field(load16(b+32+(g/4)*32+j),2*(g&3),3);
        auto high=_mm_slli_epi16(field(load16(b+j),g,1),2);
        return _mm_sub_epi8(_mm_or_si128(q,high),_mm_set1_epi8(4));
    } else if constexpr (T==Quant::Q6_K) {
        auto q=field(load16(b+(g/4)*64+(g&1)*32+j),2*(g&2),15);
        auto high=_mm_slli_epi16(field(load16(b+128+(g/4)*32+j),2*(g&3),3),4);
        return _mm_sub_epi8(_mm_or_si128(q,high),_mm_set1_epi8(32));
    } else if constexpr (T==Quant::IQ4_XS) {
        return _mm_shuffle_epi8(load16(iq4),field(load16(b+8+16*g),4*(h&1),15));
    } else {
        // Four 4-byte grid rows, then expand two sign bytes in parallel.
        int words[4];
        for (int i=0;i<4;++i) {
            const int pos=j/4+i;
            int index=b[2+8*g+pos];
            if constexpr (T==Quant::IQ3_S) index+=256*((b[66+g]>>pos)&1);
            const auto* grid=T==Quant::IQ3_S ? iq3s : iq3xxs;
            std::memcpy(&words[i],grid+4*index,4);
        }
        int lo,hi;
        if constexpr (T==Quant::IQ3_XXS) {
            uint32_t bits;
            std::memcpy(&bits,b+66+4*g,4);
            bits>>=7*(j/8);
            lo=signs[bits&127]; hi=signs[(bits>>7)&127];
        } else {
            lo=b[74+4*g+j/8]; hi=b[75+4*g+j/8];
        }
        auto sign=_mm_unpacklo_epi64(_mm_set1_epi8(char(lo)),_mm_set1_epi8(char(hi)));
        const auto bits=_mm_set1_epi64x(0x8040201008040201ULL);
        auto neg=_mm_cmpeq_epi8(_mm_and_si128(sign,bits),bits);
        return _mm_sub_epi8(_mm_xor_si128(load16(words),neg),neg);
    }
}

template<Quant T>
SM_AVX float vector_row(const uint8_t* row, const Act32* x, int cols) {
    constexpr int groups=T==Quant::Q8_0 ? 2 : 16;
    constexpr int offset=T==Quant::Q3_K ? 108 : T==Quant::Q6_K ? 208 : 0;
    alignas(64) float lane[32]{};
    int base=0;
    if constexpr (T==Quant::Q8_0) {
        for (;base+4<=cols/16;base+=4,row+=68) {
            auto* dst=lane+(base&31);
            _mm_store_ps(dst,_mm_add_ps(_mm_load_ps(dst),q8_pair(row,x+base/2)));
        }
    }
    for (;base<cols/16;base+=groups,row+=block_size<T>) {
        const float d=_cvtsh_ss(uint16_t(u16(row+offset)));
        float dm=0;
        if constexpr (T==Quant::Q4_K || T==Quant::Q5_K) dm=_cvtsh_ss(uint16_t(u16(row+2)));
        for (int h=0;h<groups;++h) {
            const auto& act=x[(base+h)/2];
            const auto a=_mm256_cvtepi8_epi16(load16(act.q+16*(h&1)));
            const auto q=_mm256_cvtepi8_epi16(unpack<T>(row,h));
            const int dot=reduce(_mm256_madd_epi16(a,q));
            int sum=0;
            if constexpr (T==Quant::Q4_K || T==Quant::Q5_K)
                sum=reduce(_mm256_madd_epi16(a,_mm256_set1_epi16(1)));
            const auto coeff=scaled_affine<T>(row,h,d,dm);
            lane[(base+h)&31]+=(coeff.scale*dot-coeff.minimum*sum)*act.scale;
        }
    }
    for (int offset=16;offset;offset>>=1)
        for (int i=0;i<offset;++i) lane[i]+=lane[i+offset];
    return lane[0];
}
#undef SM_AVX
#endif

template<Quant T>
float row_dot(const uint8_t* row, const Act32* x, int cols) {
    alignas(64) float lane[32]{};
    for (int group = 0; group < cols / 16; ++group) {
        const auto* b = block<T>(row, group);
        const int h = group & (T == Quant::Q8_0 ? 1 : 15);
        const auto& act = x[group >> 1];
        const auto* a = act.q + 16 * (group & 1);
        const auto coeff = affine<T>(b, h);
        int sum = 0;
        alignas(16) int8_t q[16];
        for (int i = 0; i < 16; ++i) {
            q[i] = int8_t(code<T>(b, h, i));
            if constexpr (T == Quant::Q4_K || T == Quant::Q5_K) sum += a[i];
        }
        lane[group & 31] += (coeff.scale * scalar(q, a) - coeff.minimum * sum) * act.scale;
    }
    // Same summation tree as the device warp, including rows >512 wide.
    for (int offset = 16; offset; offset >>= 1)
        for (int i = 0; i < offset; ++i) lane[i] += lane[i + offset];
    return lane[0];
}

std::vector<int> cores() {
    std::vector<int> result;
#ifdef __linux__
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof mask, &mask) == 0) {
        std::vector<int> allowed;
        for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &mask)) allowed.push_back(i);
        std::set<std::pair<long, long>> used;
        for (auto cpu : strata::aux_cpus::read_topology(allowed))
            if (cpu.core < 0 || used.emplace(cpu.pkg, cpu.core).second) result.push_back(cpu.cpu);
    }
#endif
    if (result.empty()) result.resize(std::max(1u, std::thread::hardware_concurrency()), -1);
    return result;
}
} // namespace

std::size_t Projection::row_bytes() const {
    const int elems = type == Quant::Q8_0 ? 32 : 256;
    if (cols <= 0 || cols % elems || rows <= 0) throw std::invalid_argument("invalid expert matrix shape");
    return dispatch(type, [&]<Quant T>() { return std::size_t(cols / elems) * block_size<T>; });
}
std::size_t Projection::end() const {
    const auto stride = row_bytes();
    if (std::size_t(rows) > (SIZE_MAX - offset) / stride) throw std::overflow_error("expert matrix size");
    return offset + stride * rows;
}

std::size_t SwiGLU::end() const {
    if (up.cols != gate.cols || up.rows != gate.rows || down.cols != gate.rows)
        throw std::invalid_argument("incompatible gated expert planes");
    return std::max({gate.end(), up.end(), down.end()});
}

struct RamCpuLane::Pool {
    // Each worker parks on its own generation. Only workers assigned a tile
    // are signalled, and only a parked worker needs a kernel wakeup.
    struct alignas(64) Signal {
        std::atomic<unsigned> epoch{0};
        static constexpr unsigned parked=1;
        void post(unsigned value) {
            if (epoch.exchange(value,std::memory_order_release)&parked) epoch.notify_one();
        }
        unsigned next(unsigned seen) {
            for (int i=0;i<4096;++i) {
                unsigned v=epoch.load(std::memory_order_acquire);
                if (v!=seen) return v;
#ifdef SM_X86_SIMD
                _mm_pause();
#endif
            }
            unsigned v=seen;
            if (!epoch.compare_exchange_strong(v,seen|parked,std::memory_order_acq_rel)) return v;
            epoch.wait(seen|parked,std::memory_order_acquire);
            return epoch.load(std::memory_order_acquire);
        }
    };
    using Row=float (*)(const uint8_t*,const Act32*,int);
    struct Plane {
        const uint8_t* data;
        std::size_t stride;
        Row row;
        float eval(int i,const Act32* x,int cols) const { return row(data+i*stride,x,cols); }
    };
    std::vector<std::thread> workers;
    std::unique_ptr<Signal[]> signals;
    std::mutex submit;
    std::vector<Act32> hidden;
    const char* isa="scalar";
    bool simd=false;
    Plane first{},second{};
    const Act32* input=nullptr;
    float* output=nullptr;
    float weight=0;
    int rows=0, cols=0, tile=0;
    unsigned generation=2;
    alignas(64) std::atomic<int> remaining{0};
    alignas(64) std::atomic<uint64_t> tickets{0};

    Plane plane(const uint8_t* blob,Projection p) const {
        auto row=dispatch(p.type,[&]<Quant T>() -> Row {
#ifdef SM_X86_SIMD
            if (simd) return &vector_row<T>;
#endif
            return &row_dot<T>;
        });
        return {blob+p.offset,p.row_bytes(),row};
    }
    void compute(int start) {
        if (!second.data) {
            const int count=std::min(tile,rows-start);
            for (int j=0;j<count;++j)
                output[start+j]+=weight*first.eval(start+j,input,cols);
            return;
        }
        auto& block=hidden[start/32];
        float values[32], peak=0;
        for (int j=0;j<32;++j) {
            const float g=first.eval(start+j,input,cols);
            values[j]=second.eval(start+j,input,cols)*(g/(1.f+std::exp(-g)));
            peak=std::max(peak,std::fabs(values[j]));
        }
        block.scale=peak/127.f;
        const float inv=peak>1e-30f ? 127.f/peak : 0.f;
        for (int j=0;j<32;++j) block.q[j]=int8_t(std::nearbyint(values[j]*inv));
    }
    void consume(unsigned seen) {
        // Complete tiles, not wakeups. A descheduled worker with no
        // claim must not hold up the pass or steal from the next one.
        int completed=0;
        auto job=tickets.load(std::memory_order_acquire);
        while (unsigned(job>>32)==seen && uint32_t(job)) {
            if (!tickets.compare_exchange_weak(job,job-1,std::memory_order_acquire)) continue;
            compute((int(uint32_t(job))-1)*tile);
            ++completed;
            --job;
        }
        if (completed && remaining.fetch_sub(completed,std::memory_order_acq_rel)==completed)
            remaining.notify_one();
    }
    void run(int id,int cpu) {
#ifdef __linux__
        if (cpu>=0) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpu,&mask);
            (void)sched_setaffinity(0,sizeof mask,&mask);
        }
#else
        (void)cpu;
#endif
        unsigned seen=0;
        for (;;) {
            seen=signals[id].next(seen);
            if (seen==2) return;
            consume(seen);
        }
    }
    void launch(const uint8_t* blob,Projection op,const Act32* x,float w,float* dst,
                const Projection* up=nullptr) {
        first=plane(blob,op);
        second=up ? plane(blob,*up) : Plane{};
        rows=op.rows; cols=op.cols; input=x; output=dst; weight=w;
        tile=up ? 32 : (cols<=512 && rows>=1024 ? 64 : 16);
        const int tiles=1+(rows-1)/tile;
        const int active=std::min(int(workers.size()),tiles-1);
        remaining.store(tiles,std::memory_order_relaxed);
        generation+=2;
        if (!generation) generation=4;
        tickets.store((uint64_t(generation)<<32)|unsigned(tiles),std::memory_order_release);
        for (int i=0;i<active;++i) signals[i].post(generation);
        consume(generation);
        for (int i=0;i<4096;++i) {
            if (!remaining.load(std::memory_order_acquire)) return;
#ifdef SM_X86_SIMD
            _mm_pause();
#endif
        }
        while (int n=remaining.load(std::memory_order_acquire)) remaining.wait(n,std::memory_order_acquire);
    }
    ~Pool() {
        for (size_t i=0;i<workers.size();++i) signals[i].post(2);
        for (auto& t:workers) t.join();
    }
};

RamCpuLane::RamCpuLane(int threads) : pool_(std::make_unique<Pool>()) {
    if (threads<0) throw std::invalid_argument("negative CPU lane thread count");
    auto& p=*pool_;
#ifdef SM_X86_SIMD
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) {
        p.simd=true;
        p.isa="AVX2";
    }
#endif
    const auto cpus=cores();
    if (!threads) threads=int(std::min<unsigned>(unsigned(cpus.size()),16u));
    // The submitter is already running. Count it towards the lane width.
    p.signals=std::make_unique<Pool::Signal[]>(threads-1);
    for (int i=0;i<threads-1;++i)
        p.workers.emplace_back([&p,i,cpu=cpus[i%cpus.size()]] { p.run(i,cpu); });
}

RamCpuLane::~RamCpuLane() = default;
const char* RamCpuLane::isa() const noexcept { return pool_->isa; }

void RamCpuLane::accumulate(const uint8_t* blob, Projection op, const Act32* x, float weight, float* partial) {
    if (!blob || !x || !partial) throw std::invalid_argument("null CPU projection buffer");
    auto& p=*pool_;
    std::lock_guard submit(p.submit);
    p.launch(blob,op,x,weight,partial);
}

void RamCpuLane::accumulate(const uint8_t* blob, SwiGLU op, const Act32* x, float weight, float* partial) {
    if (!blob || !x || !partial) throw std::invalid_argument("null CPU projection buffer");
    op.end();
    auto& p=*pool_;
    std::lock_guard submit(p.submit);
    p.hidden.resize(op.gate.rows/32);
    p.launch(blob,op.gate,x,1.f,nullptr,&op.up);
    p.launch(blob,op.down,p.hidden.data(),weight,partial);
}

} // namespace shuntmod::experts
