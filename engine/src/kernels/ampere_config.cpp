#include "strata/program/runtime_config.hpp"
namespace strata::kernels {
const char* ampere_setting(const char* key) { return program::RuntimeConfig::value(key); }
}
