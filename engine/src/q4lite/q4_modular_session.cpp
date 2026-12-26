// SPDX-License-Identifier: MIT
// Bind the existing persistent engine, rather than building a second decode
// loop. Its GEN stream already owns the prompt checkpoints and draft journal.
#include "../modular/adapters/qwen4/qwen4_adapter.hpp"
#ifdef SHUNTMOD_QWEN4_HOOKS
#include "../modular/adapters/qwen4/qwen4_runtime.hpp"
#endif

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <utility>
#if defined(__linux__)
#include <cerrno>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace shuntmod::adapters {
namespace {
#if defined(__linux__)
class NativeSession final : public core::IModelSession {
    pid_t pid_ = -1;
    FILE* channel_ = nullptr;
    std::vector<int32_t> prefix_;
    std::size_t limit_ = 0;
    bool streaming_ = false;

    bool send_line(std::string text) {
        text += '\n';
        for (std::size_t sent = 0; sent < text.size();) {
            auto n = ::send(fileno(channel_), text.data() + sent, text.size() - sent, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            sent += n;
        }
        return true;
    }
    bool read_until(const char* key, int* id = nullptr) {
        char buf[4096];
        while (std::fgets(buf, sizeof buf, channel_)) {
            const std::string_view line(buf);
            if (line.starts_with("ERR ")) throw std::runtime_error(buf);
            if (line.starts_with("DONE ")) streaming_ = false;
            if (line.starts_with(key)) {
                if (id) return std::sscanf(buf, "%*s %d", id) == 1;
                return true;
            }
            if (line.starts_with("DONE ")) return false;
        }
        streaming_ = false;
        return false;
    }
    void stop() {
        if (streaming_ && (!send_line("STOP") || !read_until("DONE ")))
            throw std::runtime_error("Qwen4: engine stopped during decode");
    }
    bool request(std::size_t count) {
        std::string line = count ? "GEN " + std::to_string(count) : "GEN 0 prefill=1";
        for (std::size_t i = 0; i < prefix_.size(); ++i) {
            line += i ? ',' : ' ';
            line += std::to_string(prefix_[i]);
        }
        return send_line(std::move(line));
    }

public:
    ~NativeSession() override {
        if (channel_) {
            if (streaming_) send_line("STOP");
            send_line("QUIT");
            // Drain any outstanding verified tokens before closing the pipe.
            ::shutdown(fileno(channel_), SHUT_WR);
            char buf[4096];
            while (std::fgets(buf, sizeof buf, channel_)) {}
            std::fclose(channel_);
        }
        if (pid_ > 0) while (::waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
    }

    void start(std::string exe, std::vector<std::string> args) {
        if (exe.empty()) {
            auto dir = std::filesystem::read_symlink("/proc/self/exe").parent_path();
            exe = (dir / (std::filesystem::exists(dir / "shuntmod") ? "shuntmod" : "strata")).string();
        }
        std::vector<char*> argv{exe.data()};
        for (auto& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        int fd[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fd) != 0)
            throw std::runtime_error("Qwen4: cannot create engine channel");
        posix_spawn_file_actions_t actions;
        int rc = posix_spawn_file_actions_init(&actions);
        if (!rc) {
            rc = posix_spawn_file_actions_adddup2(&actions, fd[1], STDIN_FILENO);
            if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, fd[1], STDOUT_FILENO);
            if (!rc) rc = posix_spawn(&pid_, exe.c_str(), &actions, nullptr, argv.data(), environ);
            posix_spawn_file_actions_destroy(&actions);
        }
        ::close(fd[1]);
        if (rc || !(channel_ = ::fdopen(fd[0], "r"))) {
            ::close(fd[0]);
            throw std::runtime_error("Qwen4: cannot start " + exe);
        }
        int n = 0;
        if (!read_until("READY ", &n) || n <= 8) throw std::runtime_error("Qwen4: engine did not become ready");
        limit_ = n - 8;
    }

    bool prefill(const int32_t* ids, std::size_t n) override {
        if (!ids || !n || n > limit_ - prefix_.size() ||
            std::any_of(ids, ids+n, [](int id) { return id < 0 || id >= 248320; })) return false;
        stop();
        const auto previous = prefix_.size();
        prefix_.insert(prefix_.end(), ids, ids+n);
        // The verifier takes its root from the last prompt token. A single
        // token has no earlier rows to run through GEN 0 prefill=1.
        if (prefix_.size() == 1) return true;
        try {
            if (request(0) && read_until("DONE ")) return true;
        } catch (...) {
            prefix_.resize(previous);
            throw;
        }
        prefix_.resize(previous);
        return false;
    }
    int32_t decode_step(std::vector<int32_t>* accepted) override {
        if (accepted) accepted->clear();
        if (prefix_.empty() || prefix_.size() >= limit_) return -1;
        if (!streaming_) {
            if (!request(limit_ - prefix_.size())) throw std::runtime_error("Qwen4: send failed");
            streaming_ = true;
        }
        int id;
        if (!read_until("T ", &id)) return -1;
        prefix_.push_back(id);
        if (accepted) accepted->push_back(id);
        return id;
    }
    void reset_kv(std::size_t keep) override {
        if (keep > prefix_.size()) throw std::out_of_range("Qwen4: prefix beyond context");
        stop();
        // Re-present exactly this prefix on the next GEN. The native checkpoint
        // matcher rewinds GDN, PLE and KV together (never truncate KV alone).
        prefix_.resize(keep);
    }
};
#endif
} // namespace

Qwen4Adapter::Qwen4Adapter(std::string exe, std::vector<std::string> args)
    : executable_(std::move(exe)), args_(std::move(args)) {}

std::unique_ptr<core::IModelSession> Qwen4Adapter::create_session(const core::RuntimeContext& ctx) {
    if (!ctx.config) throw std::invalid_argument("Qwen4 needs an execution config");
    auto p = qwen4_plan(*ctx.config);
    if (open_) {
        auto live = ctx;
#ifdef SHUNTMOD_QWEN4_GPU_PLUGINS
        if ((!ctx.hooks || ctx.hooks->empty()) &&
            (!p.config.control_vectors.empty() || !p.config.expert_predictor_path.empty())) {
            p.owned_hooks = std::make_shared<Qwen4SessionHooks>(p, ctx.expert_store);
            live.hooks = p.owned_hooks.get();
        }
#endif
#ifdef SHUNTMOD_QWEN4_HOOKS
        p.layer_hooks = qwen4_layer_hooks(live.hooks);
        p.drafter = qwen4_drafter(p, live.hooks);
#endif
#ifdef SHUNTMOD_QWEN4_GPU_RUNTIME
        if (ctx.parallel) {
            for (int rank = 0; rank < ctx.parallel->topology().size(); ++rank)
                p.ranks.push_back(std::make_shared<Qwen4GpuRank>(*ctx.parallel, ctx.expert_store, p, rank));
        } else if (p.shards.size() != 1) {
            throw std::invalid_argument("Qwen4: missing ParallelismEngine");
        }
#endif
        return open_(live, std::move(p));
    }
    // CUDA stream pointers, cache leases and hooks cannot cross process boundaries.
    if (ctx.parallel || ctx.expert_store || ctx.hooks || p.shards.size() != 1 ||
        !p.config.expert_predictor_path.empty() || !p.config.router_plugin_spec.empty())
        throw std::invalid_argument("Qwen4: use the in-process opener for shared GPU resources");
#if defined(__linux__)
    auto args = args_;
    if (std::find(args.begin(), args.end(), "--serve") == args.end()) args.emplace_back("--serve");
    auto session = std::make_unique<NativeSession>();
    session->start(executable_, qwen4_native_args(p, std::move(args)));
    return session;
#else
    throw std::runtime_error("Qwen4: supply an in-process opener on this platform");
#endif
}
} // namespace shuntmod::adapters
