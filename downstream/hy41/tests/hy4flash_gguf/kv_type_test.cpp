// SPDX-License-Identifier: MIT
#include "cli_launch.hpp"
#include <cstdio>
#include <cstdlib>

using namespace strata::hy41_flash;

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static void env(const char* key, const char* value) {
#ifdef _WIN32
    check(_putenv_s(key, value) == 0, key);
#else
    check(setenv(key, value, 1) == 0, key);
#endif
}

static std::string launch(std::vector<std::string> flags) {
    std::vector<std::string> words{"tundra-hy4", "--native", "Maya-S.gguf", "--serve"};
    words.insert(words.end(), flags.begin(), flags.end());
    std::vector<char*> args;
    for (auto& s : words) args.push_back(s.data());
    CliLaunch cli(int(args.size()), args.data());
    for (const auto& s : cli.args) check(!s.starts_with("--kv"), "unconsumed KV flag");
    check(cli.settings.at("STRATA_HY4_FLASH_KV") == "f16", "changed single-rank preset");
    return cli.settings.at("STRATA_KV_TYPE");
}

static void clear_env(const char* key) {
#ifdef _WIN32
    env(key, "");
#else
    check(unsetenv(key) == 0, key);
#endif
}

static void defaults() {
    clear_env("TUNDRA_KV_TYPE");
    clear_env("STRATA_KV_TYPE");
    clear_env("STRATA_HY4_FLASH_KV");
    clear_env("STRATA_HY4_FLASH_KV_F32");
    check(kv_storage_default(false, 32768) == kKvF16, "short library default");
    check(kv_storage_default(false, 32769) == kKvQ8, "long library default");
    check(kv_storage_default(true) == kKvQ8, "TP library default");
    for (const char* type : {"", "auto", "AUTO"}) {
        env("STRATA_KV_TYPE", type);
        check(kv_storage_default(false, 32769) == kKvQ8, "explicit auto changed library default");
    }
    for (const char* type : {"q8", "q8_0", "Q8_0"}) {
        env("STRATA_HY4_FLASH_KV", type);
        check(kv_storage_default(false, 262144) == kKvQ8, "legacy Q8 layout");
    }
    for (const char* type : {"Q8", "int8", "q4", "oops"}) {
        env("STRATA_HY4_FLASH_KV", type);
        check(kv_storage_default(true, 262144) == kKvF16, "legacy unknown must warn and use f16");
    }
    env("STRATA_HY4_FLASH_KV", "q8");
    env("STRATA_KV_TYPE", "q8");
    check(kv_storage_default(true) == kKvI8, "explicit Q8 did not override legacy Q8");
    clear_env("STRATA_HY4_FLASH_KV");
    for (const char* key : {"STRATA_KV_TYPE", "TUNDRA_KV_TYPE"}) {
        env(key, "invalid");
        try { launch({}); } catch (const std::invalid_argument& e) {
            check(std::string_view(e.what()).find(key) != std::string_view::npos, "wrong variable name");
            clear_env(key);
            continue;
        }
        throw std::runtime_error("accepted invalid environment setting");
    }
}

int main() try {
    defaults();
    env("STRATA_KV_TYPE", "bf16");
    env("TUNDRA_KV_TYPE", "");
    check(launch({}) == "bf16", "legacy environment");
    env("TUNDRA_KV_TYPE", "fp8_e4m3");
    check(launch({}) == "fp8", "branded environment");
    env("TUNDRA_KV_TYPE", "invalid");
    for (const auto& [text, name] : std::vector<std::pair<std::string, std::string>>{
            {"auto","auto"}, {"f16","fp16"}, {"fp16","fp16"}, {"bf16","bf16"},
            {"fp8","fp8"}, {"fp8_e4m3","fp8"}, {"e4m3","fp8"}, {"INT8","q8"},
            {"q8","q8"}, {"q8_0","q8"}, {"i8","q8"}, {"q4","q4"}, {"int4","q4"},
            {"q4_0","q4"}, {"q4_1","q4"}, {"i4","q4"}}) {
        check(launch({"--kv", text}) == name, "KV alias");
        check(launch({"--kv-type=" + text}) == name, "KV inline alias");
    }
    for (const auto& bad : std::vector<std::vector<std::string>>{
             {}, {"--kv", "f32"}, {"--kv-type"}, {"--kv="}, {"--kv", "--no-vision"}}) {
        try { launch(bad); } catch (const std::invalid_argument& e) {
            check(std::string_view(e.what()).find("fp16") != std::string_view::npos, "format list");
            continue;
        }
        throw std::runtime_error("accepted bad format");
    }
    static_assert(kv_cache_lat_row_bytes(512, kKvI8) + kv_cache_pe_row_bytes(64, kKvI8) == 592);
    static_assert(kv_cache_lat_row_bytes(512, kKvI4) + kv_cache_pe_row_bytes(64, kKvI4) == 304);
    static_assert(kv_cache_lat_row_bytes(512, kKvFP8) + kv_cache_pe_row_bytes(64, kKvFP8) == 576);
    std::puts("Hy4.1 KV CLI, layout and legacy defaults passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
