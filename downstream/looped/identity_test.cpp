#include "identity.hpp"
#include <cassert>
#include <chrono>
#include <fstream>
#include <set>
#include <filesystem>

int main(int argc, char** argv) {
    assert(argc == 2);
    namespace fs = std::filesystem;
    using namespace strata::core;
    strata::kernels::LoopAdapter a;
    const auto id_suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    auto dir = fs::path(argv[1]) / ("loop-identity-" + std::to_string(id_suffix));
    if (!fs::create_directory(dir)) return 1;
    const auto stem = (dir / "test").string();
    a.ckpt_path = stem + ".safetensors";
    auto config = [&](std::string coda = "universal") {
        SessionConfig c{};
        ampere::looped::settings(c, a, coda);
        return session_config_fingerprint(c);
    };
    auto files = [&] {
        SessionInputs f;
        ampere::looped::inputs(f, a);
        return session_model_inputs(f);
    };
    auto model = [&] {
        uint64_t id = 0;
        std::string error;
        assert(session_model_fingerprint(files(), id, error));
        return id;
    };
    assert(files().empty() && config() == session_config_fingerprint(SessionConfig{}));
    a.is_loaded = true;
    a.num_passes = 2;
    assert(files().size() == 2 && files()[1].optional);
    std::string error;
    uint64_t id = 0;
    assert(!session_model_fingerprint(files(), id, error));
    std::ofstream(a.ckpt_path) << "weights";
    auto first = model();
    std::ofstream(stem + ".json") << "{}";
    assert(model() != first);
    first = model();
    std::ofstream(stem + ".json") << "[]";
    assert(model() != first);
    first = model();
    std::ofstream(a.ckpt_path) << "changed";
    assert(model() != first);
    // A single pass bypasses the adapter. Multiple passes use both RMS switches.
    for (int passes : {1, 2}) {
        a.num_passes = passes;
        std::set<uint64_t> fingerprints;
        for (unsigned mode = 0; mode < 4; ++mode) {
            a.s_hat_rms = mode & 1;
            a.delta_rms = (mode >> 1) & 1;
            fingerprints.insert(config());
            auto key = strata::kernels::loop_cache_key_for(true, passes, a.cd_omega,
                a.cd_thinking, a.think_start_id, a.think_end_id, mode);
            SessionConfig expected{};
            if (passes == 1) {
                assert(key == 1);
                assert(!a.loaded() && files().empty());
            } else {
                assert(a.loaded() && key > 1);
                expected.loop_passes = passes;
                expected.loop_cd_omega = a.cd_omega;
                expected.switches.emplace_back("loop_key_lo", static_cast<uint32_t>(key));
                expected.switches.emplace_back("loop_key_hi", key >> 32);
            }
            assert(config() == session_config_fingerprint(expected));
        }
        assert(fingerprints.size() == (passes == 1 ? 1u : 4u));
    }
    a.s_hat_rms = a.delta_rms = false;
    auto two = config();
    a.cd_omega = -0.f;
    assert(two == config());
    a.cd_omega = 0.25f;
    assert(two != config());
    auto unconditional = config();
    a.cd_thinking = true;
    assert(unconditional != config());
    a.cd_omega = 0;
    a.num_passes = 3;
    assert(two != config());
    a.dual_coda = true;
    assert(config("compact") != config());
    fs::remove(a.ckpt_path);
    fs::remove(stem + ".json");
    fs::remove(dir);
}
