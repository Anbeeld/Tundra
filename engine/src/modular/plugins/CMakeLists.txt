# SPDX-License-Identifier: MIT
# tundra_plugins: the plugin and hook host library. Host C++20 only: no CUDA,
# no GPU toolkit, no third-party code.
#
# Inside the engine tree this directory is added by cmake/ModularTundra.cmake.
# It also configures on its own, so the host tests run on any machine:
#
#   cmake -S engine/src/modular/plugins -B build/plugins -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/plugins
#   ctest --test-dir build/plugins --output-on-failure

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.20)
  project(tundra_plugins LANGUAGES CXX)
  set(_tundra_plugins_standalone ON)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  enable_testing()
else()
  set(_tundra_plugins_standalone OFF)
endif()

# Standalone, the tests and the strict warnings are on. Inside the engine the
# tests follow the modular switch, and -DTUNDRA_PLUGINS_BUILD_TESTS=ON|OFF
# overrides it.
if(_tundra_plugins_standalone)
  option(TUNDRA_PLUGINS_BUILD_TESTS "Build plugin_registry_test" ON)
  set(_tundra_plugins_tests ${TUNDRA_PLUGINS_BUILD_TESTS})
elseif(DEFINED TUNDRA_PLUGINS_BUILD_TESTS)
  set(_tundra_plugins_tests ${TUNDRA_PLUGINS_BUILD_TESTS})
elseif(DEFINED TUNDRA_MODULAR_TESTS)
  set(_tundra_plugins_tests ${TUNDRA_MODULAR_TESTS})
elseif(DEFINED STRATA_BUILD_TESTS)
  set(_tundra_plugins_tests ${STRATA_BUILD_TESTS})
else()
  set(_tundra_plugins_tests OFF)
endif()
option(TUNDRA_PLUGINS_STRICT "Extra warnings, treated as errors" ${_tundra_plugins_standalone})

get_filename_component(_tundra_engine_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

function(tundra_plugins_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive-)
    if(TUNDRA_PLUGINS_STRICT)
      target_compile_options(${target} PRIVATE /WX)
    endif()
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra)
    if(TUNDRA_PLUGINS_STRICT)
      target_compile_options(${target} PRIVATE -Wpedantic -Wshadow -Wconversion -Werror)
    endif()
  endif()
endfunction()

if(NOT TARGET tundra_plugins)
  add_library(tundra_plugins STATIC
    gguf_module_manifest.cpp
    hook_chain.cpp
    plugin_registry.cpp)
  target_include_directories(tundra_plugins PUBLIC "${_tundra_engine_dir}/include")
  target_compile_features(tundra_plugins PUBLIC cxx_std_20)
  set_target_properties(tundra_plugins PROPERTIES POSITION_INDEPENDENT_CODE ON)
  tundra_plugins_warnings(tundra_plugins)
  if(TARGET tundra_core)
    target_link_libraries(tundra_plugins PUBLIC tundra_core)
  endif()
endif()

if(_tundra_plugins_tests AND NOT TARGET plugin_registry_test)
  add_executable(plugin_registry_test "${_tundra_engine_dir}/tests/modular/plugin_registry_test.cpp")
  target_link_libraries(plugin_registry_test PRIVATE tundra_plugins)
  tundra_plugins_warnings(plugin_registry_test)
  add_test(NAME plugin_registry_test COMMAND plugin_registry_test)
endif()
