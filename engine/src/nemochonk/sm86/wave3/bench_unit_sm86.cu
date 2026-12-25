// One translation unit catches header conflicts in the intended consumer.
#include "common.cuh"
#include "../nc_mqa_fast_sm86.cuh"
#include "../nc_gdp_wy_sm86.cuh"
#include "../nc_mxfp4_tc_sm86.cuh"
using namespace strata::nemochonk::sm86;
__global__ void codes(unsigned *mismatches) {
    unsigned key = blockIdx.x * 256 + threadIdx.x;
    int packed = mx::lut(key);
    unsigned a = mx::pair(key), b = mx::pair(key >> 8);
    for (int i = 0; i < 4; i++) {
        unsigned code = (key >> (4 * i)) & 15;
        int val = int((0xc8643210u >> ((code & 7) * 4)) & 15) * (code & 8 ? -1 : 1);
        unsigned bits = (i < 2 ? a : b) >> (16 * (i % 2));
        if (__uint_as_float(bits << 16) != float(val) || reinterpret_cast<signed char *>(&packed)[i] != val)
            atomicAdd(mismatches, 1);
    }
}
int main() {
    Array<unsigned> err(1);
    CHECK(cudaMemset(err, 0, 4));
    codes<<<256, 256>>>(err);
    unsigned errors;
    CHECK(cudaMemcpy(&errors, err.p, 4, cudaMemcpyDeviceToHost));
    printf("E2M1 mismatches %u of 262144\n", errors);
    constexpr int T = 4, H = 4, N = T * H * 256, K = 2048;
    Array<B> q(N), k(K * 256), v(K * 256), ref(N), out(N);
    Array<float> a(N * 32), ml(N / 4);
    Array<int> live(1), ids(T * K);
    fill(q, 1.25, 777);
    fill(k, 1.5, 7891221);
    fill(v, 1.75, 9348773);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    nc_mqa_fast_sm86(q, k.p, v.p, nullptr, K, out, a, ml, 0, T, H, 256, stream, live, 32, nullptr, true);
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    for (int pos : {0, 125, 510, 2044, 2}) {
        live.put(&pos);
        CHECK(cudaGraphLaunch(exec, stream));
        CHECK(cudaStreamSynchronize(stream));
        nc_mqa_attention(q, k, v, nullptr, K, ref, a, ml, pos, T, H, 256, 0);
        float e = diff(ref.p, out.p, N);
        printf("replay pos %d max_abs %.9g\n", pos, e);
        if (!(e < .002f)) errors++;
    }
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaStreamDestroy(stream));
    std::vector<int> pad(T * K, -1);
    pad[K + 17] = 0;
    pad[3 * K + 13] = 1;
    ids.put(pad.data());
    nc_mqa_fast_sm86(q, k.p, v.p, ids, K, out, a, ml, 0, T, H, 256, 0);
    nc_mqa_attention(q, k, v, ids, K, ref, a, ml, 0, T, H, 256, 0);
    float e = diff(ref.p, out.p, N);
    printf("empty/one valid max_abs %.9g\n", e);
    printf("GDP scratch bytes/chunk/head %zu\n", sizeof(gdp::Block));
    return errors || e != 0;
}
