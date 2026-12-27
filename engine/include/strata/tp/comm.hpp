// SPDX-License-Identifier: MIT
// CUDA only. Rank IDs are CUDA-visible ordinals. All ranks enqueue the same
// sequence on dedicated streams. Scratch is owned by the caller, not the graph.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::tp {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Restore {
    int device;
    Restore() { check(cudaGetDevice(&device), "current device"); }
    ~Restore() { cudaSetDevice(device); }
};

using Word = unsigned long long;

inline int stream_device(cudaStream_t s) {
    int device;
    check(cudaStreamGetDevice(s,&device),"TP stream device");
    return device;
}

bool connect(int ranks, Word* const* scratch);
bool connect_devices(int ranks, const int* devices, Word* const* scratch);

// The local shard already occupies [rank*shard_bytes,(rank+1)*shard_bytes).
// On return each stream waits for every write into its full receive buffer.
void all_gather(int ranks, void* const* data, size_t shard_bytes,
                cudaStream_t* streams, cudaEvent_t* ready);

// One worker per visible ordinal. A capture on the root can fork work onto
// peer streams and rejoin them before end_capture. No host waits on replay.
class Worker {
public:
    int rank = -1;
    cudaStream_t stream{};
    cudaEvent_t ready{}, done{}, last_collective_done{};
    void open(int device);
    Worker() = default;
    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;
    ~Worker();
};

class Graph {
    cudaGraphExec_t exec_{};
    int rank_ = -1;
public:
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph();
    void reset() noexcept;
    explicit operator bool() const { return exec_ != nullptr; }
    void instantiate(cudaGraph_t graph);
    void replay(cudaStream_t stream) const;
    template<class F>
    void capture(cudaStream_t stream, F enqueue) {
        if (exec_) throw std::logic_error("TP graph already captured");
        Restore restore;
        const int device=stream_device(stream);
        check(cudaSetDevice(device),"TP capture device");
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"TP capture");
        try {
            enqueue();
            check(cudaSetDevice(device),"TP end capture device");
        } catch (...) {
            cudaSetDevice(device);
            cudaStreamEndCapture(stream,&graph);
            if (graph) cudaGraphDestroy(graph);
            cudaGetLastError();
            throw;
        }
        const auto status=cudaStreamEndCapture(stream,&graph);
        if (status!=cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            cudaGetLastError();
            check(status,"TP end capture");
        }
        try { instantiate(graph); }
        catch (...) { cudaGraphDestroy(graph); throw; }
        check(cudaGraphDestroy(graph),"TP graph release");
    }
};
} // namespace strata::tp
