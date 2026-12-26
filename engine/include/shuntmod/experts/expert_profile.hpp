// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace shuntmod::experts {

// Immutable prior: STRP v1, a row-major uint64 LE heat table or a JSON
// matrix of nonnegative counts. Observations never feed back into the prior.
class ExpertProfile {
public:
    ExpertProfile(int layers, int experts, const std::string& path = {});
    const std::vector<int>& ranked() const noexcept { return order_; }
    std::size_t suggested_slots() const noexcept { return slots_; }
    void observe(int key);
    // Creates a NEW binary heat table. Existing names (including links) fail.
    void save_recorded_heat(const std::string& out_path) const;

private:
    std::vector<int> order_;
    std::vector<std::uint64_t> heat_;
    std::size_t slots_ = 0;
    mutable std::mutex mutex_;
};

} // namespace shuntmod::experts
