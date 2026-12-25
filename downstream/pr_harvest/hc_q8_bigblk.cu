// Q4 Lite Q8_0 hyper-connection reads. Keep the stock fused_gr TU and its
// dispatch tables intact. The private primitives below match Strata 0.2.43.
#include "hc_q8_bigblk.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/q4_opt.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "../../engine/src/kernels/cuda/s26_tsum.cuh"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace strata::kernels::bigblk {
namespace {
using s26ts::pow2_ceil;
using s26ts::tsum;
using s26ts::tsum_lane;
using s26ts::tsum_token;
constexpr int N = core::kCompiledGeometry.n_embd, HC = core::kCompiledGeometry.hc;
constexpr int LR = core::kCompiledGeometry.hc_lr, D = HC * N, PR = LR + HC;
constexpr int Q8B = 34, Q8_KC = 1024, Q8_NKC = D / Q8_KC, Q8_CPS = N / Q8_KC, Q8_SPB = Q8_KC / 128;
static_assert(N == 2048 && HC == 4 && LR == 256 && kFusedGrMaxT == 8 && (PR + 1) * Q8_NKC <= D);
struct GrMulti { const FusedGrArgs* a; };
struct GrQ81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(GrQ81) == 36);
std::atomic<bool> repacked{false};
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
__device__ __forceinline__ uint32_t q8_smem_ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_GR_Q8_TC_SM80 1
__device__ __forceinline__ void gr_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#else
#define STRATA_GR_Q8_TC_SM80 0
#endif

#include "hc_q8_bigblk.cuh"
}  // namespace

// In-place projection repacking is irreversible. Be conservative if any
// model in this process has used it, even if the environment later changes.
void note_repack() { repacked.store(true); }
long long reads() { return g_hc_q8_bigblk_reads.load(); }

bool try_read(const FusedGrArgs* a, int n, float* scratch, void* stream, unsigned long long* stamps, int index) {
    const auto enabled = std::getenv("STRATA_HC_Q8_BIGBLK");
    if (!enabled || *enabled != '1' || !core::q4_opt_enabled() || repacked.load() ||
        !switches(enabled, std::getenv("STRATA_HC_Q8_TC"), std::getenv("STRATA_HC_Q8_FAST"),
                  std::getenv("STRATA_HC_Q8_UP_FAST"), std::getenv("STRATA_HC_SOA128")) ||
        !accepts(a, n, scratch) || !hc_q8_bigblk_on()) return false;
    const GrMulti m{a};
    auto st = static_cast<cudaStream_t>(stream);
    float* ssg = scratch + n * Q8_NKC * PR;
    switch (n) {
#define CASE(T) case T: launch_hc_q8_bigblk<T>(m, scratch, ssg, st, stamps, index); break
        CASE(1); CASE(2); CASE(3); CASE(4); CASE(5); CASE(6); CASE(7); CASE(8);
#undef CASE
        default: return false;
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        std::fprintf(stderr, "Q8 big-block read: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
    return true;
}
}  // namespace strata::kernels::bigblk
