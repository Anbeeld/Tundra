// src/kernels/cuda/cvec.cu - see include/strata/kernels/cvec.hpp.
#include "strata/kernels/cvec.hpp"

#include <cuda_runtime.h>
#include "strata/kernels/control_bank.cuh"

#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* rows = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;
int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const std::vector<int> flags(1,int(g_on_host));
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.rows, flags.size()*sizeof(int)) != cudaSuccess ||
        cudaMemcpy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.rows, flags.data(), flags.size()*sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "control vector: device allocation failed";
        cudaFree(t.dir); cudaFree(t.s); cudaFree(t.rows);
        t = DevTables{};
        return false;
    }
    return true;
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// one block per (stream, token): the pending write, then h . v over the stream, then the update
__global__ void cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ rows, bool verify, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = rows[verify ? t : 0] != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            r[d] = xv;
        }
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (mode >= 2 ? 65536 : THREADS * MAXK)) { err = "control vector: unsupported n_embd"; return false; }
    const size_t width=s.size()*size_t(n_embd);
    const size_t k=width ? dir.size()/width : 0;
    if (!width || k<1 || k>64 || mode<0 || mode>3 || (mode<2 && k!=1) || dir.size()!=width*k) { err = "control vector: bad table sizes"; return false; }
    int prev = 0;   // a new vector replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].rows);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    g_cvec=Cvec{};
    if (!upload_here(err)) return false;
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.directions=int(k);
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_bind_digest(uint64_t profile) { g_cvec.profile = profile; }

// The legacy sequential path is isolated from all verifier row masks.
void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || g_on_host == on) return;
    const int flags[1] = {int(on)};
    int prev=0;
    cudaGetDevice(&prev);
    for (int d=0;d<kDevices;d++) {
        if (!g_dev[d].rows) continue;
        if (cudaSetDevice(d)!=cudaSuccess || cudaDeviceSynchronize()!=cudaSuccess ||
            cudaMemcpy(g_dev[d].rows,flags,sizeof(flags),cudaMemcpyHostToDevice)!=cudaSuccess ||
            cudaDeviceSynchronize()!=cudaSuccess) {
            cudaSetDevice(prev);
            throw std::runtime_error("control row upload failed");
        }
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

bool cvec_tables(const float** dir, const float** s, const int** on) {
    if (!g_cvec.loaded() || g_cvec.mode>=2) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) return false;
    *dir = t.dir; *s = t.s; *on = t.rows;
    return true;
}

void cvec_pre_moe(float* bo, int64_t layer, int64_t T, void* stream, const int* rows) {
    if (g_cvec.mode != 3 || !g_cvec.covers(layer) || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    const bool verify = rows != nullptr;
    if (!t.dir) throw std::runtime_error("control bank write rows");
    const int n = int(g_cvec.n_embd), k = g_cvec.directions;
    control_project<<<unsigned(T), THREADS, 0, (cudaStream_t)stream>>>(
        bo, t.dir + layer*k*n, n, k, g_s_host[layer], verify ? rows : t.rows,
        nullptr, 0, verify ? 0 : 1, n);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("control write launch failed");
}

void cvec_verify(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream, const int* rows) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    const bool verify = rows != nullptr;
    const int* flags = verify ? rows : t.rows;
    if (g_cvec.mode>=2) {
        // A pre-residual bank already projected bo. Only materialize a pending write.
        if (g_cvec.mode==3 && !write) return;
        int n=int(g_cvec.n_embd), k=g_cvec.mode==3 ? 0 : g_cvec.directions;
        control_project<<<dim3(unsigned(T),unsigned(g_cvec.hc)),THREADS,0,(cudaStream_t)stream>>>(
            R,t.dir+layer*k*n,n,k,g_s_host[layer],flags,nullptr,0,verify?0:1,r_ld,
            write?bo:nullptr,bo_ld,inj,inj_ld);
        if(cudaPeekAtLastError()!=cudaSuccess) throw std::runtime_error("control bank launch failed");
        return;
    }
    const dim3 grid((unsigned) g_cvec.hc, (unsigned) T);
    cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, flags, verify, g_cvec.mode, layer,
                                                            (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                            inj, inj_ld, write ? 1 : 0);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    cvec_verify(R,layer,T,r_ld,bo,bo_ld,inj,inj_ld,write,stream,nullptr);
}

}  // namespace strata::kernels
