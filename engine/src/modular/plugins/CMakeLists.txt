# SPDX-License-Identifier: MIT
# shuntmod_plugins: the plugin and hook host library. Host C++20 only: no CUDA,
# no GPU toolkit, no third-party code.
#
# Inside the engine tree this directory is added by cmake/ModularShuntmod.cmake.
# It also configures on its own, so the host tests run on any machine:
#
#   cmake -S engine/src/modular/plugins -B build/plugins -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/plugins
#   ctest --test-dir build/plugins --output-on-failure

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.20)
  project(shuntmod_plugins LANGUAGES CXX)
  set(_shuntmod_plugins_standalone ON)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  enable_testing()
else()
  set(_shuntmod_plugins_standalone OFF)
endif()

# Standalone, the tests and the strict warnings are on. Inside the engine the
# tests follow the modular switch, and -DSHUNTMOD_PLUGINS_BUILD_TESTS=ON|OFF
# overrides it.
if(_shuntmod_plugins_standalone)
  option(SHUNTMOD_PLUGINS_BUILD_TESTS "Build plugin_registry_test" ON)
  set(_shuntmod_plugins_tests ${SHUNTMOD_PLUGINS_BUILD_TESTS})
elseif(DEFINED SHUNTMOD_PLUGINS_BUILD_TESTS)
  set(_shuntmod_plugins_tests ${SHUNTMOD_PLUGINS_BUILD_TESTS})
elseif(DEFINED SHUNTMOD_MODULAR_TESTS)
  set(_shuntmod_plugins_tests ${SHUNTMOD_MODULAR_TESTS})
elseif(DEFINED STRATA_BUILD_TESTS)
  set(_shuntmod_plugins_tests ${STRATA_BUILD_TESTS})
else()
  set(_shuntmod_plugins_tests OFF)
endif()
option(SHUNTMOD_PLUGINS_STRICT "Extra warnings, treated as errors" ${_shuntmod_plugins_standalone})

get_filename_component(_shuntmod_engine_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

function(shuntmod_plugins_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive-)
    if(SHUNTMOD_PLUGINS_STRICT)
      target_compile_options(${target} PRIVATE /WX)
    endif()
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra)
    if(SHUNTMOD_PLUGINS_STRICT)
      target_compile_options(${target} PRIVATE -Wpedantic -Wshadow -Wconversion -Werror)
    endif()
  endif()
endfunction()

if(NOT TARGET shuntmod_plugins)
  add_library(shuntmod_plugins STATIC
    gguf_module_manifest.cpp
    hook_chain.cpp
    plugin_registry.cpp)
  target_include_directories(shuntmod_plugins PUBLIC "${_shuntmod_engine_dir}/include")
  target_compile_features(shuntmod_plugins PUBLIC cxx_std_20)
  set_target_properties(shuntmod_plugins PROPERTIES POSITION_INDEPENDENT_CODE ON)
  shuntmod_plugins_warnings(shuntmod_plugins)
  if(TARGET shuntmod_core)
    target_link_libraries(shuntmod_plugins PUBLIC shuntmod_core)
  endif()
endif()

if(_shuntmod_plugins_tests AND NOT TARGET plugin_registry_test)
  add_executable(plugin_registry_test "${_shuntmod_engine_dir}/tests/modular/plugin_registry_test.cpp")
  target_link_libraries(plugin_registry_test PRIVATE shuntmod_plugins)
  shuntmod_plugins_warnings(plugin_registry_test)
  add_test(NAME plugin_registry_test COMMAND plugin_registry_test)
endif()
