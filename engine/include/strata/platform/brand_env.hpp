#pragma once
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#ifdef STRATA_BRAND_PREFIX
#if defined(__APPLE__)
#include <crt_externs.h>
#elif !defined(_WIN32)
#include <unistd.h>
#endif
namespace strata::platform {
inline const char* brand_getenv(const char* canonical_suffix, const char* legacy_strata_suffix) {
    const auto key = std::string(STRATA_BRAND_PREFIX) + canonical_suffix;
    if (auto value = std::getenv(key.c_str())) return value;
    const auto legacy = std::string("STRATA_") + legacy_strata_suffix;
    auto value = std::getenv(legacy.c_str());
    static std::atomic_flag warned = ATOMIC_FLAG_INIT;
    if (value && !warned.test_and_set())
        std::fprintf(stderr, "%s is deprecated, use %s\n", legacy.c_str(), key.c_str());
    return value;
}

// Adapt direct invocations before RuntimeConfig snapshots the process.
// Never mutate environ while walking its pointers.
inline void import_brand_env() {
    const std::string prefix = STRATA_BRAND_PREFIX;
    // KV readers also check the original names directly. Treat blank values
    // as absent before importing aliases or taking configuration snapshots.
    for (const char* key : {STRATA_BRAND_PREFIX "KV_TYPE", "STRATA_KV_TYPE"}) {
        const char* value = std::getenv(key);
        if (!value || std::string(value).find_first_not_of(" \t\r\n\v\f") != std::string::npos) continue;
#ifdef _WIN32
        _putenv_s(key, "");
#else
        unsetenv(key);
#endif
    }
    std::vector<std::string> suffixes;
#ifdef _WIN32
    auto env = _environ;
#elif defined(__APPLE__)
    auto env = *_NSGetEnviron();
#else
    auto env = ::environ;
#endif
    for (; env && *env; ++env) {
        const std::string pair(*env);
        const auto end = pair.find('=');
        if (end == std::string::npos) continue;
        if (pair.compare(0, prefix.size(), prefix) == 0)
            suffixes.push_back(pair.substr(prefix.size(), end - prefix.size()));
        else if (pair.compare(0, 7, "STRATA_") == 0)
            suffixes.push_back(pair.substr(7, end - 7));
    }
    for (auto& suffix : suffixes) {
        const auto value = brand_getenv(suffix.c_str(), suffix.c_str());
        if (!value || !std::getenv((prefix + suffix).c_str())) continue;
        const std::string val(value);
        const auto legacy = "STRATA_" + suffix;
#ifdef _WIN32
        _putenv_s(legacy.c_str(), val.c_str());
#else
        setenv(legacy.c_str(), val.c_str(), 1);
#endif
    }
}
#if defined(__APPLE__)
// Mach-O orders constructors by object file. Import before this header's
// consumers snapshot settings, even when env_alias.cpp is linked last.
inline const bool brand_env_ready = (import_brand_env(), true);
#endif
}
#endif
