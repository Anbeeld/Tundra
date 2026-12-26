// SPDX-License-Identifier: MIT
#pragma once
#include "layer_hooks.hpp"
#include "shuntmod/core/model_adapter.hpp"
#include <algorithm>
#include <span>
#include <stdexcept>

namespace shuntmod::adapters::detail {
using namespace shuntmod::core;

ExecutionConfig prepare(const RuntimeContext&, ModelCapabilities);

class SessionHooks final : public LayerHooks {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    SessionHooks(const RuntimeContext&, const ExecutionConfig&, ModelCapabilities, bool native_bank);
    ~SessionHooks() override;
    LayerHooks* layers() noexcept;
    void before_route(int layer, int visit, float*, int rows, int dim, void*) override;
    void after_layer(int layer, int visit, float*, int rows, int dim, void*) override;
    bool external_drafter() const;
    std::vector<int> draft(std::span<const int32_t>, int vocab, int limit);
    void commit(int count, int next);
    void reset(std::size_t keep);
};

// A forward pass consumes its input and produces a prediction, not another
// cached token. Keep the last emitted token outside KV until the next call.
// The native verifier consumes the anchor and every accepted draft but not
// its bonus token. An unbatched caller must never lose an accepted token.
class NativeSession : public IModelSession {
    std::vector<int32_t> history_;
    int32_t next_ = -1;
    bool pending_ = false;
    std::size_t checkpoint_ = 0;
    int32_t checkpoint_next_ = -1;
protected:
    const ExecutionConfig cfg;
    SessionHooks hooks;
    int vocab = 0, capacity = 0;
    std::span<const int32_t> history() const { return history_; }
    NativeSession(const RuntimeContext& ctx, ExecutionConfig c, ModelCapabilities caps, bool native_bank)
        : cfg(std::move(c)), hooks(ctx, cfg, caps, native_bank) {}
    virtual int feed(std::span<const int32_t>, int position) = 0;
    virtual std::vector<int32_t> generate(int anchor, int position, bool batch) = 0;
    virtual void clear() = 0;
    virtual bool save(int) = 0;
    virtual bool restore(int) = 0;
public:
    bool prefill(const int32_t* tokens, std::size_t count) final {
        if (!count) return true;
        if (!tokens || count > std::size_t(capacity) - history_.size() ||
            !std::all_of(tokens, tokens + count, [this](int t){ return t >= 0 && t < vocab; })) return false;
        const auto first = history_.size() - std::size_t(pending_);
        history_.insert(history_.end(), tokens, tokens + count);
        pending_ = false;
        try {
            next_ = feed(std::span<const int32_t>(history_).subspan(first), int(first));
            checkpoint_ = 0;
            if (cfg.defaults.prompt_cache && save(int(history_.size()))) {
                checkpoint_ = history_.size();
                checkpoint_next_ = next_;
            }
            return true;
        } catch (...) {
            reset_kv(0);
            throw;
        }
    }
    int32_t decode_step(std::vector<int32_t>* accepted = nullptr) final {
        if (accepted) accepted->clear();
        if (next_ < 0 || history_.size() >= std::size_t(capacity)) return -1;
        try {
            auto ids = pending_ ? generate(next_, int(history_.size() - 1), accepted != nullptr)
                                : std::vector<int32_t>{next_};
            if (ids.empty() || (!accepted && ids.size() != 1) ||
                ids.size() > std::size_t(capacity) - history_.size() ||
                !std::all_of(ids.begin(), ids.end(), [this](int t){ return t >= 0 && t < vocab; }))
                throw std::runtime_error("invalid native verification result");
            history_.insert(history_.end(), ids.begin(), ids.end());
            next_ = ids.back();
            pending_ = true;
            const auto first = ids.front();
            if (accepted) *accepted = std::move(ids);
            return first;
        } catch (...) {
            reset_kv(0);
            throw;
        }
    }
    void reset_kv(std::size_t keep = 0) final {
        if (keep > history_.size()) throw std::out_of_range("prefix exceeds session length");
        if (keep && keep == checkpoint_ && restore(int(keep))) {
            hooks.reset(keep);
            history_.resize(keep);
            next_ = checkpoint_next_;
            pending_ = false;
            return;
        }
        // ShortConv, compressor and mHC state cannot be truncated as plain KV.
        // Replay the requested prefix if no exact native checkpoint remains.
        std::vector<int32_t> prefix(history_.begin(), history_.begin() + keep);
        clear();
        hooks.reset(0);
        history_.clear();
        pending_ = false;
        checkpoint_ = 0;
        next_ = -1;
        if (keep) prefill(prefix.data(), keep);
    }
};
} // namespace shuntmod::adapters::detail
