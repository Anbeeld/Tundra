// Strata's own decode matvec family for Q4_K / Q6_K / Q8_0 weights against rule E decode activation images.
// Clean-room (FORMAT-SPEC.md, act_format.hpp and public maths only). One templated kernel serves every variant: the
// variants differ only in how an "item" (one weight matrix applied to up to NC activation columns) is addressed.
//
// A warp computes R output rows (and, for a gate/up pair, the same R rows of the second matrix) of every column of its
// item: S = R (or 2R) independent "streams" of weights share each activation load.  Reduction contract (see
// own_decode.hpp): each lane keeps one fp32 partial per (stream, column), fed in a fixed order by the lane's fixed share
// of the row's blocks:
//   Q8_0: warp iteration it covers blocks 16*it .. 16*it+15; lane = 2*(block % 16) + part, part = 16 of the 32 int8.
//   Q4_K: warp iteration it covers superblocks 4*it .. 4*it+3; lane = 8*sbl + 4*hf + g (sbl: superblock, g: 64-element
//         group = sub-blocks 2g, 2g+1, hf: half of the 32-byte quant slice) owns 16 elements of each of the two sub-blocks;
//         the hf == 0 lane also applies the minimum terms.
//   Q6_K: two superblocks a warp iteration (half-warp each); lane = 16*h + 8*n + u reads 4 consecutive quants of the
//         four 32-runs p = 0..3 of 128-half n (16 elements), one exact int32 dot a run, scaled by its sub-block scale.
// then the 32 partials are added by xor-butterfly 16, 8, 4, 2, 1.  R, pairing, window, grouped and multi-column
// launches therefore give each output the same bits.
//
// Decode activation images (own_decode.hpp) must be 16-byte aligned.
#include "strata/hy41/own_decode.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

#include "own/act_quant.cuh"
#include "../compact.hpp"
#include "own/lowbit.hpp"
#include "tp/head_rows.cuh"

namespace strata::hy41_flash::own {
namespace {

#ifndef DEC_ABLATE
#define DEC_ABLATE 0   // profiling ablations of the Q8_0 row loop (tools/hy4_flash/decode_ablate.cu): 1 no activation loads, 2 no weight loads
#endif
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = 32 * kWarpsPerBlock;
constexpr int kMaxGridY = 65535;
std::atomic<int> g_rows_override{0};

using tp::rows::WType;
using tp::rows::row_dot;
using tp::rows::butterfly1;

// Virtual concatenation avoids repacking resident GGUF tensors. Every warp
// uses the normal MMVQ reduction and writes directly to the consumer layout.
template<int Type, int NC>
__global__ void concat_k(const char* a, int na, float* ya, const char* b, int nb, float* yb,
                         const char* x, int width, int tokens, size_t pitch) {
    int row = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
    if (row >= na + nb) return;
    const bool second = row >= na;
    if (second) row -= na;
    const int stride = second ? nb : na;
    float* out = second ? yb : ya;
    const int lane = threadIdx.x & 31;
    const size_t bytes = (width / WType<Type>::kBlockElems) * WType<Type>::kBlockBytes;
    const char* w[1] = {(second ? b : a) + row * bytes};
    float acc[1][NC] = {};
    row_dot<Type, NC, 1>(w, width, row_dsz(width), x, pitch, tokens, lane, acc);
#pragma unroll
    for (int t = 0; t < NC; ++t) {
        const float v = butterfly1(acc[0][t]);
        if (lane == 0 && t < tokens) out[t * stride + row] = v;
    }
}

template<int Type>
void concat_launch(const void* a, int na, float* ya, const void* b, int nb, float* yb,
                   const void* x, int width, int tokens, void* stream) {
    const int grid = (na + nb + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const auto kernel = tokens == 1 ? concat_k<Type, 1> : tokens <= 2 ? concat_k<Type, 2> :
                        tokens <= 4 ? concat_k<Type, 4> : concat_k<Type, 8>;
    kernel<<<grid, kBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const char*>(a), na, ya, static_cast<const char*>(b), nb, yb,
        static_cast<const char*>(x), width, tokens, act_row_size(width));
}

struct DArgs {
    const char* w0;
    size_t ws0;
    const char* w1;  // pair: the second matrix
    size_t ws1;
    const int32_t* idx;  // group -> matrix; null = identity; negative = skip
    const char* x;
    size_t xs;     // bytes between groups (mode 0) or entries (mode 1)
    size_t rowb;   // bytes of one activation column
    size_t dsz;    // bytes between the d and s arrays of a column
    float* y0;
    float* y1;
    int n_in, n_out, ncols, items, n_group, output_stride;
};

/// MODE 0: item = (group, chunk of NC columns of that group). MODE 1 (window): item = entry; the entry leads a run of
/// up to NC consecutive entries with the same matrix index, which share the weight loads.
/// R rows a warp; PAIR adds the same rows of the second matrix.
template <int T, int NC, bool PAIR, int MODE, int R>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
__global__ void __launch_bounds__(kBlockThreads, (PAIR && NC == 4) ? 4 : 1)
#else
__global__ void __launch_bounds__(kBlockThreads, (PAIR && NC == 4) ? 5 : 1)
#endif
mv_kernel(const DArgs a) {
    constexpr int S = PAIR ? 2 * R : R;
    const int lane = threadIdx.x & 31;
    // MODE 0: the column chunks of one row block are ADJACENT blocks (the fastest grid index), so that two chunks reading the
    // same weight rows run together and the second read is served by the L2 instead of DRAM
    const int nchunk = (a.ncols + NC - 1) / NC;
    const int chunk = MODE == 0 ? static_cast<int>(blockIdx.x % nchunk) : 0;
    const int rblk = MODE == 0 ? static_cast<int>(blockIdx.x / nchunk) : static_cast<int>(blockIdx.x);
    const int row0 = (rblk * kWarpsPerBlock + (threadIdx.x >> 5)) * R;
    if (row0 >= a.n_out) return;
    constexpr size_t kBlk = WType<T>::kBlockBytes;
    const size_t wrow_bytes = (size_t) (a.n_in / WType<T>::kBlockElems) * kBlk;
    for (int item = blockIdx.y; item < a.items; item += gridDim.y) {
        int g, nc;
        const char* xb;
        size_t cs;
        size_t yoff;
        if (MODE == 0) {
            g = item;
            const int c0 = chunk * NC;
            nc = min(NC, a.ncols - c0);
            xb = a.x + (size_t) g * a.xs + (size_t) c0 * a.rowb;
            cs = a.rowb;
            yoff = ((size_t) g * a.ncols + c0) * (size_t) a.output_stride;
        } else {
            g = item;
            const int id = a.idx[g];
            if (id < 0) continue;
            int pos = 0;
            while (g - 1 - pos >= 0 && a.idx[g - 1 - pos] == id) ++pos;
            if (pos % NC != 0) continue;
            nc = 1;
            while (nc < NC && g + nc < a.n_group && a.idx[g + nc] == id) ++nc;
            xb = a.x + (size_t) g * a.xs;
            cs = a.xs;
            yoff = (size_t) g * (size_t) a.n_out;
        }
        const int mi = a.idx != nullptr ? a.idx[g] : g;
        if (mi < 0) continue;
        const char* wr[S];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t rr = (size_t) min(row0 + r, a.n_out - 1) * wrow_bytes;   // a row past the end repeats the last
            wr[r] = a.w0 + (size_t) mi * a.ws0 + rr;
            if constexpr (PAIR) wr[R + r] = a.w1 + (size_t) mi * a.ws1 + rr;
        }
        float acc[S][NC];
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[s][j] = 0.0f;
        row_dot<T, NC, S>(wr, a.n_in, a.dsz, xb, cs, nc, lane, acc);
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[s][j] = butterfly1(acc[s][j]);
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const int row = row0 + (s % R);
                float* y = (PAIR && s >= R) ? a.y1 : a.y0;
                if (row < a.n_out) {
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        if (j < nc) y[yoff + (size_t) j * a.output_stride + row] = acc[s][j];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------------------------

template <int T, int NC, bool PAIR, int MODE, int R>
void launch(const DArgs& a, int grid_y_cap, cudaStream_t s) {
    const int cap = std::min(grid_y_cap, kMaxGridY);
    const int rows_per_block = kWarpsPerBlock * R;
    const int nchunk = MODE == 0 ? (a.ncols + NC - 1) / NC : 1;
    const dim3 grid((unsigned) (((a.n_out + rows_per_block - 1) / rows_per_block) * nchunk), (unsigned) std::max(1, std::min(a.items, cap)), 1);
    mv_kernel<T, NC, PAIR, MODE, R><<<grid, kBlockThreads, 0, s>>>(a);
}

/// R rows a warp amortise the activation loads (the L1 wavefronts that bound the multi-column kernels) over R rows of
/// weights. R never changes a bit of the result (every row has its own accumulators and the same order), so it is
/// picked from the launch size: up to RMAX, fewer when the launch would not fill the GPU with warps.
template <int T, int NC, bool PAIR, int MODE, int RMAX>
void launch_r(const DArgs& a, int cap, cudaStream_t s) {
    int r = RMAX;
    const int forced = g_rows_override.load(std::memory_order_relaxed);
    if (forced > 0) r = forced < RMAX ? forced : RMAX;
    else while (r > 1 && (long long) ((a.n_out + r - 1) / r) * a.items * ((a.ncols + NC - 1) / NC) < 1024) r >>= 1;
    if constexpr (RMAX >= 4) {
        if (r >= 4) return launch<T, NC, PAIR, MODE, 4>(a, cap, s);
    }
    if constexpr (RMAX >= 2) {
        if (r >= 2) return launch<T, NC, PAIR, MODE, 2>(a, cap, s);
    }
    launch<T, NC, PAIR, MODE, 1>(a, cap, s);
}

template <int T, bool PAIR, int MODE>
void launch_nc(int nc_max, const DArgs& a, int cap, cudaStream_t s) {
    // Q8_0 weights cost five load requests a block, so more rows a warp than 2 stops paying there; a pair carries two
    // matrices already and takes half the rows.
    constexpr int kWide = (T == kTypeQ8_0) ? 2 : 4;
    if (nc_max <= 1) launch_r<T, 1, PAIR, MODE, PAIR ? 2 : kWide>(a, cap, s);
    else if (nc_max <= 2) launch_r<T, 2, PAIR, MODE, PAIR ? 2 : kWide>(a, cap, s);
    else if (nc_max <= 4) launch_r<T, 4, PAIR, MODE, PAIR ? 1 : kWide>(a, cap, s);
    else launch_r<T, 8, PAIR, MODE, PAIR ? 1 : 2>(a, cap, s);
}

template <bool PAIR, int MODE>
bool launch_type(int type, int nc_max, const DArgs& a, int cap, cudaStream_t s) {
    switch (type) {
        case kTypeQ8_0: launch_nc<kTypeQ8_0, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ4_K: launch_nc<kTypeQ4_K, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ6_K: launch_nc<kTypeQ6_K, PAIR, MODE>(nc_max, a, cap, s); return true;
        default: return false;
    }
}

int block_elems(int type) { return type == kTypeQ8_0 ? 32 : 256; }
int block_bytes(int type) { return type == kTypeQ8_0 ? 34 : type == kTypeQ4_K ? 144 : 210; }

void check_shape(const char* who, int type, int n_in, int n_out, int ncols, const void* s) {
    if (s == nullptr) throw std::invalid_argument(std::string(who) + ": a stream is required");
    if (n_in <= 0 || n_out <= 0 || ncols < 1 || n_in % block_elems(type) != 0)
        throw std::invalid_argument(std::string(who) + ": bad shape (n_in " + std::to_string(n_in) + " n_out " +
                                    std::to_string(n_out) + " ncols " + std::to_string(ncols) + ") for type " +
                                    std::to_string(type));
}

int nc_for(int nc_max) { return nc_max <= 1 ? 1 : nc_max <= 2 ? 2 : nc_max <= 4 ? 4 : 8; }

/// One matrix per group (stride ws), `ncols` columns, optionally paired, mode 0.
bool run_grouped(const char* who, int type, const void* w1, size_t ws1, const void* w2, size_t ws2, const void* x,
                 size_t xs, float* y1, float* y2, int n_in, int n_out, int n_group, int ncols, void* stream,
                 const int32_t* idx, int grid_cap, bool throw_unsupported, int output_stride = 0) {
    if (!mmvq_supported(type)) {
        if (throw_unsupported) throw std::invalid_argument(std::string(who) + ": unsupported weight type " + std::to_string(type));
        return false;
    }
    check_shape(who, type, n_in, n_out, ncols, stream);
    if (n_group < 1) return true;
    const int nc_max = std::min(ncols, 8);
    DArgs a{};
    a.w0 = static_cast<const char*>(w1);
    a.ws0 = ws1;
    a.w1 = static_cast<const char*>(w2);
    a.ws1 = ws2;
    a.idx = idx;
    a.x = static_cast<const char*>(x);
    a.xs = xs;
    a.rowb = act_row_size(n_in);
    a.dsz = row_dsz(n_in);
    a.y0 = y1;
    a.y1 = y2;
    a.n_in = n_in;
    a.n_out = n_out;
    a.output_stride = output_stride ? output_stride : n_out;
    a.ncols = ncols;
    a.n_group = n_group;
    a.items = n_group;
    const auto s = static_cast<cudaStream_t>(stream);
    return w2 != nullptr ? launch_type<true, 0>(type, nc_max, a, grid_cap, s) : launch_type<false, 0>(type, nc_max, a, grid_cap, s);
}

bool run_window(const char* who, int type, const void* w1, size_t ws1, const void* w2, size_t ws2, const void* x,
                size_t xs, float* y1, float* y2, int n_in, int n_out, int n_group, void* stream, const int32_t* idx, int tokens) {
    if (!mmvq_supported(type)) return false;
    check_shape(who, type, n_in, n_out, 1, stream);
    if (idx == nullptr) throw std::invalid_argument(std::string(who) + ": the window needs its index array");
    if (n_group < 1) return true;
    DArgs a{};
    a.w0 = static_cast<const char*>(w1);
    a.ws0 = ws1;
    a.w1 = static_cast<const char*>(w2);
    a.ws1 = ws2;
    a.idx = idx;
    a.x = static_cast<const char*>(x);
    a.xs = xs;
    a.rowb = act_row_size(n_in);
    a.dsz = row_dsz(n_in);
    a.y0 = y1;
    a.y1 = y2;
    a.n_in = n_in;
    a.n_out = n_out;
    a.output_stride = n_out;
    a.ncols = 1;
    a.n_group = n_group;
    a.items = n_group;
    const auto s = static_cast<cudaStream_t>(stream);
    // the longest run of one expert is the number of tokens of the window: that many columns a leader (0: entries / 16)
    const int nc_max = std::min(8, std::max(1, tokens > 0 ? tokens : (n_group + 15) / 16));
    return w2 != nullptr ? launch_type<true, 1>(type, nc_max, a, kMaxGridY, s) : launch_type<false, 1>(type, nc_max, a, kMaxGridY, s);
}

}  // namespace

void mmvq_set_rows_per_warp(int r) { g_rows_override.store(r, std::memory_order_relaxed); }

bool mmvq_supported(int type) noexcept { return type == kTypeQ8_0 || type == kTypeQ4_K || type == kTypeQ6_K; }

std::size_t mmvq_weight_bytes(int type, int n_in, int n_out) {
    // The smart lane uses indexed products not served by dense mmvq.
    if (const int bytes=lowbit::bytes(type)) {
        if (n_in%256) throw std::invalid_argument("low-bit expert: incomplete superblock");
        return size_t(n_in/256)*bytes*n_out;
    }
    switch (type) {
        case kTypeF32: return (std::size_t) n_in * n_out * 4;
        case kTypeF16:
        case kTypeBF16: return (std::size_t) n_in * n_out * 2;
        case kTypeQ8_0:
        case kTypeQ4_K:
        case kTypeQ6_K:
            if (n_in % block_elems(type) != 0) throw std::invalid_argument("mmvq_weight_bytes: n_in is not a whole number of blocks");
            return (std::size_t) (n_in / block_elems(type)) * block_bytes(type) * (std::size_t) n_out;
        default: throw std::invalid_argument("mmvq_weight_bytes: unsupported weight type " + std::to_string(type));
    }
}

void mmvq_concat(int type, const void* a, int na, float* ya, const void* b, int nb, float* yb,
                 const void* x, int width, int tokens, void* stream) {
    switch (type) {
        case kTypeQ8_0: return concat_launch<kTypeQ8_0>(a, na, ya, b, nb, yb, x, width, tokens, stream);
        case kTypeQ4_K: return concat_launch<kTypeQ4_K>(a, na, ya, b, nb, yb, x, width, tokens, stream);
        case kTypeQ6_K: return concat_launch<kTypeQ6_K>(a, na, ya, b, nb, yb, x, width, tokens, stream);
        default: throw std::invalid_argument("mmvq_concat: unsupported type");
    }
}

void mmvq(int type, const void* weights, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    run_grouped("mmvq", type, weights, 0, nullptr, 0, x, 0, y, nullptr, n_in, n_out, 1, ncols, stream, nullptr,
                kMaxGridY, true);
}

void mmvq_strided(int type, const void* weights, const void* x, float* y, int n_in, int n_out,
                  int ncols, int output_stride, void* stream) {
    if (output_stride < n_out) throw std::invalid_argument("mmvq_strided: overlapping outputs");
    run_grouped("mmvq_strided", type, weights, 0, nullptr, 0, x, 0, y, nullptr, n_in, n_out, 1,
                ncols, stream, nullptr, kMaxGridY, true, output_stride);
}

bool mmvq_pair(int type, const void* w1, const void* w2, const void* x, float* y1, float* y2, int n_in, int n_out,
               int ncols, void* stream) {
    return run_grouped("mmvq_pair", type, w1, 0, w2, 0, x, 0, y1, y2, n_in, n_out, 1, ncols, stream, nullptr,
                       kMaxGridY, false);
}

bool mmvq_grouped_supported(int type, int ncols) { return mmvq_supported(type) && ncols == 1; }

void mmvq_grouped_context(int type, const void* weights, std::size_t w_stride_bytes, const void* x,
                          std::size_t x_stride_bytes, float* y, int n_in, int n_out, int n_group, void* stream,
                          const int32_t* w_index, int) {
    run_grouped("mmvq_grouped", type, weights, w_stride_bytes, nullptr, 0, x, x_stride_bytes, y, nullptr, n_in, n_out,
                n_group, 1, stream, w_index, kMaxGridY, true);
}

void mmvq_grouped(int type, const void* weights, std::size_t w_stride_bytes, const void* x, std::size_t x_stride_bytes,
                  float* y, int n_in, int n_out, int n_group, void* stream, const int32_t* w_index) {
    mmvq_grouped_context(type, weights, w_stride_bytes, x, x_stride_bytes, y, n_in, n_out, n_group, stream, w_index, 1);
}

bool mmvq_grouped_pair(int type, const void* w1, std::size_t w1_stride_bytes, const void* w2,
                       std::size_t w2_stride_bytes, const void* x, std::size_t x_stride_bytes, float* y1, float* y2,
                       int n_in, int n_out, int n_group, void* stream, const int32_t* w_index, int) {
    return run_grouped("mmvq_grouped_pair", type, w1, w1_stride_bytes, w2, w2_stride_bytes, x, x_stride_bytes, y1, y2,
                       n_in, n_out, n_group, 1, stream, w_index, kMaxGridY, false);
}

bool mmvq_grouped_multi(int type, const void* weights, std::size_t w_stride_bytes, const void* x,
                        std::size_t x_stride_bytes, float* y, int n_in, int n_out, int n_group, int ncols, void* stream,
                        const int32_t* w_index) {
    if (ncols < 1 || ncols > 16) return false;
    return run_grouped("mmvq_grouped_multi", type, weights, w_stride_bytes, nullptr, 0, x, x_stride_bytes, y, nullptr,
                       n_in, n_out, n_group, ncols, stream, w_index, kMaxGridY, false);
}

bool mmvq_grouped_compact_pair(int type, const void* gate, std::size_t gs, const void* up, std::size_t us,
                               const void* x, std::size_t xs, float* yg, float* yu, int ni, int no, int ng,
                               void* stream, const int32_t* ids, int) {
    return mmvq_grouped_pair(type, gate, gs, up, us, x, xs, yg, yu, ni, no, ng, stream, ids, 1);
}

void mmvq_grouped_compact_miss(int type, const void* weights, std::size_t ws, const void* x, std::size_t xs, float* y,
                               int ni, int no, int ng, void* stream, const int32_t* ids, int) {
    mmvq_grouped_context(type, weights, ws, x, xs, y, ni, no, ng, stream, ids, 1);
}

bool mmvq_window(int type, const void* weights, std::size_t w_stride, const void* x, std::size_t x_stride, float* y,
                 int n_in, int n_out, int n_group, void* stream, const int32_t* sorted_ids, const void* weights2,
                 std::size_t w_stride2, float* y2) {
    if ((weights2 == nullptr) != (y2 == nullptr)) return false;
    return run_window("mmvq_window", type, weights, w_stride, weights2, w_stride2, x, x_stride, y, y2, n_in, n_out,
                      n_group, stream, sorted_ids, 0);
}

bool mmvq_window_pair(int type, const void* gate, std::size_t gate_stride, const void* up, std::size_t up_stride,
                      const void* x, std::size_t x_stride, float* ygate, float* yup, int ni, int no, int entries,
                      const int32_t* indices, int tokens, void* stream) {
    return run_window("mmvq_window_pair", type, gate, gate_stride, up, up_stride, x, x_stride, ygate, yup, ni, no,
                      entries, stream, indices, tokens);
}

bool mmvq_window_striped_pair(int type, const void* gate, std::size_t gs, const void* up, std::size_t us,
                              const void* x, std::size_t xs, float* yg, float* yu, int ni, int no, int entries,
                              void* stream, const int32_t* ids, int stripes) {
    return run_grouped("mmvq_window_striped_pair", type, gate, gs, up, us, x, xs, yg, yu, ni, no, entries, 1, stream, ids,
                       std::max(1, stripes), false);
}

bool mmvq_window_striped(int type, const void* w, std::size_t ws, const void* x, std::size_t xs, float* y, int ni,
                         int no, int entries, void* stream, const int32_t* ids, int stripes) {
    return run_grouped("mmvq_window_striped", type, w, ws, nullptr, 0, x, xs, y, nullptr, ni, no, entries, 1, stream, ids,
                       std::max(1, stripes), false);
}

}  // namespace strata::hy41_flash::own
