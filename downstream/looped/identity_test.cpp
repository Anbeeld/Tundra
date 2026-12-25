#include "identity.hpp"
#include <cassert>
#include <fstream>
#include <filesystem>

int main(int argc, char** argv) {
    assert(argc == 2);
    namespace fs = std::filesystem;
    using namespace strata::core;
    strata::kernels::LoopAdapter a;
    const auto stem = (fs::path(argv[1]) / "test").string();
    a.ckpt_path = stem + ".safetensors";
    auto config = [&](std::string coda = "universal") {
        SessionConfig c{};
        ampere::looped::settings(c, a, coda);
        return session_config_fingerprint(c);
    };
    auto files = [&] {
        std::vector<SessionModelFile> f;
        ampere::looped::inputs(f, a);
        return f;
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
}
