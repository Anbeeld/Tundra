#include "strata/kernels/loop_adapter.hpp"
#include "loop_v3.hpp"
#include <map>
#include <cstdio>
#include <set>
#include <vector>
using namespace strata::kernels;
struct Tensor { std::vector<int64_t> shape; std::vector<float> data; };
struct JsonVal {
    enum Kind { kNull, kNum, kBool, kObj, kStr } type = kNull;
    double num = 0;
    bool b = false;
    std::string str;
    std::map<std::string, JsonVal> obj;
};
#include "loop_sidecar.inc"
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main() {
    LoopAdapter cfg;
    bool pass = true;
    JsonVal root;
    root.obj["core_start"].type = JsonVal::kNum;
    root.obj["core_start"].num = 4;
    auto& nested = root.obj["loop_config"];
    nested.type = JsonVal::kObj;
    nested.obj["core_start"].type = JsonVal::kNum;
    nested.obj["core_start"].num = 10;
    read_loop_config(root, cfg, pass);
    CHECK(cfg.core_start == 4 && !cfg.s_hat_rms && !cfg.delta_rms);
    nested.obj["s_hat_mode"].type = JsonVal::kStr;
    nested.obj["s_hat_mode"].str = "rms_match";
    nested.obj["delta_rms_match"].type = JsonVal::kBool;
    nested.obj["delta_rms_match"].b = true;
    read_loop_config(root, cfg, pass);
    CHECK(cfg.core_start == 10 && cfg.s_hat_rms && cfg.delta_rms);
    std::map<std::string, Tensor> ts;
    auto valid = [&] { return loop_v3::valid(ts, 3, 4, 128); };
    for (auto n : {"workspace_entry.g_state_base", "workspace_entry.g_mix_base"}) ts[n].data.resize(4);
    ts["workspace_entry.entry_a"].shape = {2,8};
    CHECK(!valid());
    auto add = [&](std::string prefix, int rank) {
        for (auto n : {"norm.weight", "gamma", "delta_kappa"}) ts[prefix+n].data.resize(4);
        ts[prefix+"mix_a"].shape = {rank,4};
        ts[prefix+"mix_b"].shape = {4,rank};
    };
    add("core_steps.1.mixer.",2);
    CHECK(valid());
    ts["workspace_entry.entry_a"].shape = {0,8};
    CHECK(!valid());
    ts["workspace_entry.entry_a"].shape = {2,8};
    for (auto k : {"g_state_pass", "g_mix_pass", "g_state_rem", "g_mix_rem"}) {
        auto& t = ts[std::string("workspace_entry.") + k];
        t.shape = {2,4};
        t.data.resize(8);
    }
    CHECK(valid());
    ts["workspace_entry.g_mix_rem"].data.resize(4);
    CHECK(!valid());
    ts["workspace_entry.g_mix_rem"].data.resize(8);
    ts["workspace_entry.g_state_pass"].shape.clear();
    CHECK(!valid());
    ts["workspace_entry.g_state_pass"].shape = {2,4};
    ts["core_steps.1.layer.q.pass_delta"].shape = {2,2};
    CHECK(!valid());
    ts["core_steps.1.layer.q.rem_delta"].shape = {1,2};
    CHECK(!valid());
    ts["core_steps.1.layer.q.rem_delta"].shape = {2,2};
    CHECK(valid());
    CHECK(loop_v3::absent(ts,"core_steps.0.mixer."));
    CHECK(!loop_v3::absent(ts,"core_steps.1.mixer."));
    ts["core_steps.0.mixer.gamma"].data.resize(4);
    CHECK(!valid());
    add("core_steps.0.mixer.",3);
    CHECK(!valid());
    add("core_steps.0.mixer.",2);
    CHECK(valid());
    add("core_steps.0.mixer.",129);
    add("core_steps.1.mixer.",129);
    CHECK(!valid());
    add("core_steps.0.mixer.",2);
    add("core_steps.1.mixer.",2);
    ts["core_steps.1.mixer.gamma_pass"].shape = {2,4};
    CHECK(!valid());
    std::set<uint64_t> keys;
    for (unsigned mode=0; mode<4; ++mode) {
        keys.insert(loop_cache_key_for(true,2,0,false,0,1,mode));
        CHECK(loop_cache_key_for(true,1,0,false,0,1,mode) == 1);
    }
    CHECK(keys.size() == 4);
}
