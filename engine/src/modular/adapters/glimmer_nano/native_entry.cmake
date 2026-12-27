# SPDX-License-Identifier: MIT
# Only rename the original host main. In particular, do not inject host
# switches or adapter headers into the native device translation units.
function(shuntmod_native_entry target family source adapter)
  if(NOT TARGET ${target} OR NOT SHUNTMOD_MODULAR_CUDA)
    return()
  endif()
  get_filename_component(src "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../.." ABSOLUTE)
  set_property(SOURCE "${src}/${source}" TARGET_DIRECTORY ${target}
               APPEND PROPERTY COMPILE_DEFINITIONS main=shuntmod_native_main SHUNTMOD_NATIVE_ENTRY)
  add_library(${target}_entry OBJECT "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/native_entry.cpp")
  target_compile_features(${target}_entry PRIVATE cxx_std_20)
  target_compile_definitions(${target}_entry PRIVATE SM_RUN_${family})
  if(target MATCHES "-sm86$")
    target_compile_definitions(${target}_entry PRIVATE SM_RUN_SM86)
  endif()
  target_link_libraries(${target}_entry PRIVATE shuntmod_core shuntmod_plugins)
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:${target}_entry>)
  target_link_libraries(${target} PRIVATE ${adapter})
  # As in the staged package, resolve CUDA via the system runtime. Do not
  # retain an absolute path to the build machine's toolkit in the ELF.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(${target} PROPERTIES SKIP_BUILD_RPATH YES INSTALL_RPATH "")
  endif()
endfunction()
