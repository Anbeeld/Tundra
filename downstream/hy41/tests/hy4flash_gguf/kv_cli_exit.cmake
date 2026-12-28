# SPDX-License-Identifier: MIT
# CTest WILL_FAIL alone would also accept a generic nonzero exit.
function(expect_bad_kv origin)
  execute_process(COMMAND "${RUNNER}" --native unused.gguf --hy41-direct ${ARGN}
    RESULT_VARIABLE rc ERROR_VARIABLE msg OUTPUT_QUIET TIMEOUT 10)
  string(FIND "${msg}" "${origin}" found)
  if(NOT "${rc}" STREQUAL "2" OR found EQUAL -1 OR
     NOT msg MATCHES "auto.*fp16.*bf16.*fp8.*q8.*q4")
    message(FATAL_ERROR "Incorrect KV diagnostic or exit status (${rc}): ${msg}")
  endif()
endfunction()
unset(ENV{TUNDRA_KV_TYPE})
unset(ENV{STRATA_KV_TYPE})
expect_bad_kv("--kv-type/--kv" --kv bad)
expect_bad_kv("--kv-type/--kv" --kv-type=bad)
expect_bad_kv("--kv-type/--kv" --kv-type)
set(ENV{STRATA_KV_TYPE} bad)
expect_bad_kv("STRATA_KV_TYPE")
set(ENV{TUNDRA_KV_TYPE} bad)
expect_bad_kv("TUNDRA_KV_TYPE")
