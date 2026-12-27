// SPDX-License-Identifier: MIT
#include "strata/tp/comm.hpp"
namespace strata::tp {
static __global__ void posted_probe(Word* remote, Word value) {
    *reinterpret_cast<volatile Word*>(remote) = value;
    __threadfence_system();
}

// Do not issue a collective on a partial mesh. A false result means use the
// existing single-device path. CUDA runtime faults propagate instead of retrying
// in a potentially poisoned context. Probe storage: one device word per rank.
bool connect(int ranks, Word* const* scratch) {
    constexpr int ids[] = {0,1,2,3};
    return connect_devices(ranks,ids,scratch);
}

bool connect_devices(int ranks, const int* devices, Word* const* scratch) {
    Restore restore;
    if (!devices || !scratch || (ranks != 1 && ranks != 2 && ranks != 4)) return false;
    for (int i = 0; i < ranks; ++i) for (int j = 0; j < ranks; ++j) if (i != j) {
        const int a=devices[i], b=devices[j];
        if (a==b || !scratch[i] || !scratch[j]) return false;
        int can = 0;
        check(cudaDeviceCanAccessPeer(&can, a, b), "peer capability");
        if (!can) return false;
        check(cudaSetDevice(a), "probe source");
        cudaPointerAttributes peer{};
        check(cudaPointerGetAttributes(&peer,scratch[j]),"probe peer mapping");
        if (!peer.devicePointer) {
            auto status = cudaDeviceEnablePeerAccess(b, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else check(status, "peer enable");
        }
        const Word magic = 0xa7150123fedc0000ULL | (a << 8) | b;
        Word got = 0;
        check(cudaMemcpy(scratch[i], &magic, sizeof(Word), cudaMemcpyHostToDevice), "probe seed");
        check(cudaMemcpyPeer(scratch[j], b, scratch[i], a, sizeof(Word)), "probe DMA");
        check(cudaSetDevice(b), "probe destination");
        check(cudaMemcpy(&got, scratch[j], sizeof(Word), cudaMemcpyDeviceToHost), "probe DMA result");
        if (got != magic) return false;
        check(cudaSetDevice(a), "probe source");
        posted_probe<<<1, 1>>>(scratch[j], ~magic);
        check(cudaDeviceSynchronize(), "posted write");
        check(cudaSetDevice(b), "probe destination");
        check(cudaMemcpy(&got, scratch[j], sizeof(Word), cudaMemcpyDeviceToHost), "posted result");
        if (got != ~magic) return false;
    }
    return true;
}

void Worker::open(int device) {
    if (rank >= 0) throw std::logic_error("TP worker already open");
    check(cudaSetDevice(device),"select TP rank");
    rank = device;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"TP stream");
    check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming),"TP ready");
    check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming),"TP done");
    check(cudaEventCreateWithFlags(&last_collective_done,cudaEventDisableTiming),"TP collective fence");
}

Worker::~Worker() {
    if (rank<0) return;
    int prev=0;
    cudaGetDevice(&prev);
    cudaSetDevice(rank);
    if (stream) cudaStreamDestroy(stream);
    if (ready) cudaEventDestroy(ready);
    if (done) cudaEventDestroy(done);
    if (last_collective_done) cudaEventDestroy(last_collective_done);
    cudaSetDevice(prev);
}

Graph::~Graph() { reset(); }
void Graph::reset() noexcept {
    if (!exec_) return;
    int prev=0;
    cudaGetDevice(&prev);
    cudaSetDevice(rank_);
    cudaGraphExecDestroy(exec_);
    exec_=nullptr;
    rank_=-1;
    cudaSetDevice(prev);
}
void Graph::instantiate(cudaGraph_t graph) {
    if (exec_) throw std::logic_error("TP graph already instantiated");
    check(cudaGetDevice(&rank_),"TP graph rank");
    check(cudaGraphInstantiate(&exec_,graph,0),"TP instantiate");
}
void Graph::replay(cudaStream_t stream) const {
    if (!exec_) throw std::logic_error("empty TP graph");
    Restore restore;
    check(cudaSetDevice(rank_),"TP replay device");
    check(cudaGraphLaunch(exec_,stream),"TP graph replay");
}

void all_gather(int ranks, void* const* data, size_t bytes, cudaStream_t* streams, cudaEvent_t* ready) {
    if ((ranks!=2 && ranks!=4) || !bytes || bytes>size_t(-1)/ranks || !data || !streams || !ready)
        throw std::invalid_argument("invalid TP gather");
    Restore restore;
    int devices[4]{};
    for (int r=0;r<ranks;++r) devices[r]=stream_device(streams[r]);
    for (int r=0; r<ranks; ++r) {
        check(cudaSetDevice(devices[r]),"TP gather rank");
        check(cudaEventRecord(ready[r],streams[r]),"TP shard ready");
    }
    // Pull on each receiver's stream, after its previous use of the destination.
    for (int r=0; r<ranks; ++r) {
        check(cudaSetDevice(devices[r]),"TP gather receiver");
        for (int k=1; k<ranks; ++k) {
            int src=(r+k)%ranks;
            check(cudaStreamWaitEvent(streams[r],ready[src],0),"TP wait shard");
            check(cudaMemcpyPeerAsync(static_cast<char*>(data[r])+src*bytes,devices[r],
                static_cast<char*>(data[src])+src*bytes,devices[src],bytes,streams[r]),"TP gather");
        }
    }
    // All readers must be done before a source can overwrite its local shard.
    for (int r=0; r<ranks; ++r) {
        check(cudaSetDevice(devices[r]),"TP gather fence");
        check(cudaEventRecord(ready[r],streams[r]),"TP read complete");
    }
    for (int r=0; r<ranks; ++r) {
        check(cudaSetDevice(devices[r]),"TP gather join");
        for (int g=0; g<ranks; ++g) if (g!=r)
            check(cudaStreamWaitEvent(streams[r],ready[g],0),"TP wait readers");
    }
}
} // namespace strata::tp
