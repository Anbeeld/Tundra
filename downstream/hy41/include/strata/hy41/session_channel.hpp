// SPDX-License-Identifier: MIT
#pragma once
#include "strata/hy41/session.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>

namespace strata::hy41_flash {
// Single caller, single native submitter. Keep at most one committed token
// ahead of the caller. STOP must unblock a verifier paused inside emit().
class SessionChannel : public SessionPort {
    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<int32_t> history_, prompt_;
    std::optional<int32_t> ready_;
    bool started_ = false, active_ = false, stop_ = false, closed_ = false;
    std::exception_ptr failure_;

public:
    // The native loop calls next() only after weights, KV and drafter are ready.
    void wait_started() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return started_ || closed_; });
        if (failure_) std::rethrow_exception(failure_);
        if (!started_) throw std::runtime_error("Hy4.1 worker exited before reaching the request loop");
    }
    bool next(std::vector<int32_t>& prompt) override {
        std::unique_lock lock(mutex_);
        started_ = true;
        active_ = false;
        changed_.notify_all();
        changed_.wait(lock, [&] { return closed_ || !prompt_.empty(); });
        if (closed_) return false;
        prompt = std::move(prompt_);
        prompt_.clear();
        stop_ = false;
        active_ = true;
        return true;
    }
    void token(int32_t id) override {
        std::unique_lock lock(mutex_);
        if (stop_) return;
        ready_ = id;
        changed_.notify_all();
        changed_.wait(lock, [&] { return stop_ || !ready_; });
    }
    bool cancelled() override {
        std::lock_guard lock(mutex_);
        return stop_;
    }
    void close(std::exception_ptr failure = {}) {
        std::lock_guard lock(mutex_);
        if (failure) failure_ = failure;
        closed_ = stop_ = true;
        changed_.notify_all();
    }
    void reset(std::size_t keep) {
        std::unique_lock lock(mutex_);
        if (keep > history_.size()) throw std::out_of_range("Hy4.1 prefix exceeds committed history");
        stop_ = true;
        ready_.reset();
        changed_.notify_all();
        changed_.wait(lock, [&] { return closed_ || !active_; });
        if (failure_) std::rethrow_exception(failure_);
        history_.resize(keep);
    }
    bool submit(const int32_t* ids, std::size_t count, std::size_t context) {
        if (!ids || !count || count >= context || history_.size() >= context-count ||
            std::any_of(ids, ids+count, [](int32_t id) { return id < 0 || id >= 120832; })) return false;
        reset(history_.size());
        std::unique_lock lock(mutex_);
        if (closed_) return false;
        const auto old = history_.size();
        history_.insert(history_.end(), ids, ids+count);
        prompt_ = history_;
        changed_.notify_all();
        changed_.wait(lock, [&] { return closed_ || ready_ || (!active_ && prompt_.empty()); });
        if (!ready_) history_.resize(old);
        if (failure_) std::rethrow_exception(failure_);
        return ready_.has_value();
    }
    int32_t take(std::vector<int32_t>* accepted) {
        if (accepted) accepted->clear();
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return closed_ || ready_ || !active_; });
        if (failure_) std::rethrow_exception(failure_);
        if (!ready_) return -1;
        const auto id = *ready_;
        history_.push_back(id);
        if (accepted) accepted->push_back(id);
        ready_.reset();
        changed_.notify_all();
        return id;
    }
};
} // namespace strata::hy41_flash
