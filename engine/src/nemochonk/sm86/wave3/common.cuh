#pragma once
#include "../nc_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cassert>
using namespace strata::nemochonk;
using B = __nv_bfloat16;
#define CHECK(x)                                                                                                 \
    do {                                                                                                         \
        auto e_ = (x);                                                                                           \
        if (e_ != cudaSuccess) {                                                                                 \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                           \
            exit(2);                                                                                             \
        }                                                                                                        \
    } while (0)
template <class V> struct Array {
    V *p = nullptr;
    size_t n;
    explicit Array(size_t n) : n(n) {
        if (n) CHECK(cudaMalloc(&p, n * sizeof(V)));
    }
    Array(const Array &) = delete;
    operator V *() const { return p; }
    ~Array() {
        if (p) CHECK(cudaFree(p));
    }
    void put(const V *a) { CHECK(cudaMemcpy(p, a, n * sizeof(V), cudaMemcpyHostToDevice)); }
    void copy(V *a) { CHECK(cudaMemcpy(p, a, n * sizeof(V), cudaMemcpyDeviceToDevice)); }
};
__device__ unsigned hash32(unsigned u) {
    u ^= u >> 16;
    u *= 0x7feb352d;
    u ^= u >> 15;
    u *= 0x846ca68b;
    return u ^ (u >> 16);
}
template <class V> __global__ void noise(V *p, int n, float scale, int seed, float bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = V(bias + scale * (int(hash32(i + seed)) * 0x1p-31f));
}
template <class V> void fill(Array<V> &x, float s, int seed, float bias = 0) {
    noise<<<(x.n + 255) / 256, 256>>>(x.p, int(x.n), s, seed, bias);
}
template <class X, class Y> __global__ void diffkernel(const X *a, const Y *b, int n, unsigned *result) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float d = i < n ? fabsf(float(a[i]) - float(b[i])) : 0;
    if (!isfinite(d)) d = INFINITY;
    for (int j = 16; j; j /= 2)
        d = fmaxf(d, __shfl_xor_sync(~0u, d, j));
    if (!(threadIdx.x % 32)) atomicMax(result, __float_as_uint(d));
}
template <class X, class Y> float diff(X *a, Y *b, int n) {
    Array<unsigned> d(1);
    CHECK(cudaMemset(d, 0, 4));
    diffkernel<<<(n + 255) / 256, 256>>>(a, b, n, d.p);
    float x;
    CHECK(cudaMemcpy(&x, d.p, 4, cudaMemcpyDeviceToHost));
    return x;
}
template <class F> float bench(F f, int it = 20, int warm = 2) {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    for (int i = 0; i < warm; i++)
        f();
    CHECK(cudaEventRecord(a));
    for (int i = 0; i < it; i++)
        f();
    CHECK(cudaEventRecord(b));
    CHECK(cudaGetLastError());
    CHECK(cudaEventSynchronize(b));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
    return ms * 1000 / it;
}
template <class F> void replay(F run) {
    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));
    cudaGraph_t g;
    cudaGraphExec_t e;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    run(s);
    CHECK(cudaStreamEndCapture(s, &g));
    CHECK(cudaGraphInstantiate(&e, g, 0));
    CHECK(cudaGraphLaunch(e, s));
    CHECK(cudaStreamSynchronize(s));
    CHECK(cudaGraphExecDestroy(e));
    CHECK(cudaGraphDestroy(g));
    CHECK(cudaStreamDestroy(s));
}
