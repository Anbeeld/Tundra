// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_runtime_api.h>

namespace shuntmod::experts::detail {
// Destruction can happen on a host thread bound to another rank.
class DeviceGuard {
    int previous_ = -1;
public:
    explicit DeviceGuard(int device) noexcept {
        int current;
        if (device >= 0 && cudaGetDevice(&current) == cudaSuccess && current != device &&
            cudaSetDevice(device) == cudaSuccess) previous_ = current;
    }
    ~DeviceGuard() { if (previous_ >= 0) cudaSetDevice(previous_); }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};
} // namespace shuntmod::experts::detail
