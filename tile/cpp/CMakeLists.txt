# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set(_tilelib_dir "${CMAKE_CURRENT_SOURCE_DIR}/tilelib")
set(_sdk_include "${CUDA_COOP_TILE_SDK_ROOT}/include")
add_library(cuda_coop_tile_bytecode OBJECT "${_tile_bytecode_source}")
set_target_properties(
  cuda_coop_tile_bytecode
  PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    POSITION_INDEPENDENT_CODE YES
    C_VISIBILITY_PRESET hidden
)
target_include_directories(
  cuda_coop_tile_bytecode
  PRIVATE "${_sdk_include}" "${_sdk_include}/tile_ir/linkage_provider"
)

add_library(
  cuda_coop_tile_provider
  MODULE
  tilelib/coop_linkage_provider.cpp
  tilelib/provider/metadata_parser.cpp
  tilelib/provider/primitive_spec.cpp
  tilelib/provider/provider_request.cpp
  tilelib/provider/registry.cpp
  tilelib/provider/source_common.cpp
  tilelib/provider/spec_identity.cpp
  tilelib/provider/families/adjacent_difference.cpp
  tilelib/provider/families/discontinuity.cpp
  tilelib/provider/families/emitter.cpp
  tilelib/provider/families/exchange.cpp
  tilelib/provider/families/histogram_rld.cpp
  tilelib/provider/families/merge_sort.cpp
  tilelib/provider/families/radix_rank.cpp
  tilelib/provider/families/radix_sort.cpp
  tilelib/provider/families/reduce.cpp
  tilelib/provider/families/scan.cpp
  tilelib/provider/families/shuffle.cpp
  tilelib/provider/families/topk.cpp
  tilelib/provider/runtime/bundle_builder.cpp
  tilelib/provider/runtime/cache_keys.cpp
  tilelib/provider/runtime/include_paths.cpp
  tilelib/provider/runtime/nvrtc_compiler.cpp
  tilelib/provider/runtime/resource_probe.cpp
  tilelib/provider/runtime/tracing.cpp
  $<TARGET_OBJECTS:cuda_coop_tile_bytecode>
)
file(
  GENERATE OUTPUT
    "$<TARGET_FILE_DIR:cuda_coop_tile_provider>/cuda-coop-tile-cccl-root.txt"
  CONTENT "${CCCL_SOURCE_DIR}\n"
)
target_compile_features(cuda_coop_tile_provider PRIVATE cxx_std_17)
target_include_directories(
  cuda_coop_tile_provider
  PRIVATE "${_tilelib_dir}" "${_sdk_include}"
)
get_filename_component(
  _installed_library_dir
  "${CUDA_COOP_TILE_INSTALL_LIBRARY_DIR}"
  ABSOLUTE
  BASE_DIR "${CMAKE_INSTALL_PREFIX}"
)
# A full CCCL installation already supplies these headers together.
if (
  libcudacxx_ENABLE_INSTALL_RULES
  OR CUB_ENABLE_INSTALL_RULES
  OR Thrust_ENABLE_INSTALL_RULES
)
  set(_cccl_include_dir "${CMAKE_INSTALL_INCLUDEDIR}")
else()
  set(_cccl_include_dir "${CUDA_COOP_TILE_INSTALL_INCLUDE_DIR}/cccl")
endif()
get_filename_component(
  _installed_include_dir
  "${_cccl_include_dir}"
  ABSOLUTE
  BASE_DIR "${CMAKE_INSTALL_PREFIX}"
)
file(
  RELATIVE_PATH
  _installed_include_relative
  "${_installed_library_dir}"
  "${_installed_include_dir}"
)
target_compile_definitions(
  cuda_coop_tile_provider
  PRIVATE
    "CUDA_COOP_TILE_INSTALLED_INCLUDE_RELATIVE=\"${_installed_include_relative}\""
)
target_link_libraries(
  cuda_coop_tile_provider
  PRIVATE CUDA::nvrtc ${CMAKE_DL_LIBS}
)
set_target_properties(
  cuda_coop_tile_provider
  PROPERTIES
    OUTPUT_NAME coop_linkage_provider
    BUILD_WITH_INSTALL_RPATH YES
    INSTALL_RPATH ""
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)

set(_translator_env_sep)
if (CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
  set(_translator_env_sep "--")
elseif (CUDA_COOP_TILE_INTERFACE_TRANSLATOR MATCHES "=")
  message(
    FATAL_ERROR
    "CUDA_COOP_TILE_INTERFACE_TRANSLATOR path contains '=', which requires CMake 3.24 or newer: ${CUDA_COOP_TILE_INTERFACE_TRANSLATOR}"
  )
endif()
set(_interface "${CMAKE_CURRENT_BINARY_DIR}/cuda_coop_tile.tilebc")
add_custom_command(
  OUTPUT "${_interface}"
  COMMAND
    "${CMAKE_COMMAND}" -E env PYTHONPATH= PYTHONNOUSERSITE=
    ${_translator_env_sep} "${CUDA_COOP_TILE_INTERFACE_TRANSLATOR}"
    --mlir-to-cudatilebc --no-implicit-module --preview=simt
    --bytecode-version=13.5 "${_tilelib_dir}/interface/cuda_coop_tile.mlir" -o
    "${_interface}"
  DEPENDS
    "${_tilelib_dir}/interface/cuda_coop_tile.mlir"
    "${CUDA_COOP_TILE_INTERFACE_TRANSLATOR}"
  VERBATIM
)
add_custom_target(cuda_coop_tile_interface DEPENDS "${_interface}")
get_property(_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if (_multi_config)
  set(_tilelib "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/cuda_coop_tile.tilelib")
else()
  set(_tilelib "${CMAKE_CURRENT_BINARY_DIR}/cuda_coop_tile.tilelib")
endif()
add_custom_command(
  OUTPUT "${_tilelib}"
  COMMAND
    "${CUDA_COOP_TILE_TILEIRAS}" --preview-create-tile-lib
    "--preview-interface=${_interface}"
    "--preview-implementation=$<TARGET_FILE:cuda_coop_tile_provider>" -o
    "${_tilelib}"
  DEPENDS cuda_coop_tile_provider "${_interface}" "${CUDA_COOP_TILE_TILEIRAS}"
  VERBATIM
)
add_custom_target(cuda_coop_tile_library ALL DEPENDS "${_tilelib}")

add_library(cuda_coop_tile INTERFACE)
add_library(cuda-coop-tile::tile ALIAS cuda_coop_tile)
add_dependencies(cuda_coop_tile cuda_coop_tile_library)
set_property(
  TARGET cuda_coop_tile
  PROPERTY CUDA_COOP_TILE_LIBRARY "${_tilelib}"
)
target_include_directories(
  cuda_coop_tile
  INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CCCL_SOURCE_DIR}/libcudacxx/include"
    "${CCCL_SOURCE_DIR}/cub"
    "${CCCL_SOURCE_DIR}/thrust"
)
target_compile_features(cuda_coop_tile INTERFACE cuda_std_20)
target_compile_options(
  cuda_coop_tile
  INTERFACE
    "$<$<COMPILE_LANGUAGE:CUDA>:--enable-tile>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--tile-preview=simt>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xtileiras=-l=\"${_tilelib}\">"
)
if (WIN32)
  target_compile_options(
    cuda_coop_tile
    INTERFACE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
  )
endif()
include(cmake/cuda-coop-tile-link.cmake)

# Recheck the install inputs at copy time, including files created since configure.
if (NOT cuda_coop_tile_install_check_registered)
  include(cmake/check-package-inputs.cmake)
  cuda_coop_tile_install_input_check()
endif()
install(FILES "${_tilelib}" DESTINATION "${CUDA_COOP_TILE_INSTALL_LIBRARY_DIR}")
install(
  TARGETS cuda_coop_tile_provider
  LIBRARY DESTINATION "${CUDA_COOP_TILE_INSTALL_LIBRARY_DIR}"
  RUNTIME DESTINATION "${CUDA_COOP_TILE_INSTALL_LIBRARY_DIR}"
)
install(
  DIRECTORY include/
  DESTINATION "${CUDA_COOP_TILE_INSTALL_INCLUDE_DIR}"
  FILES_MATCHING
  PATTERN "*.cuh"
)
if (NOT libcudacxx_ENABLE_INSTALL_RULES)
  install(
    DIRECTORY
      "${CCCL_SOURCE_DIR}/libcudacxx/include/cuda"
      "${CCCL_SOURCE_DIR}/libcudacxx/include/nv"
    DESTINATION "${_cccl_include_dir}"
    PATTERN "CMakeLists.txt" EXCLUDE
  )
endif()
if (NOT CUB_ENABLE_INSTALL_RULES)
  install(
    DIRECTORY "${CCCL_SOURCE_DIR}/cub/cub"
    DESTINATION "${_cccl_include_dir}"
    FILES_MATCHING
    PATTERN "*.cuh"
  )
endif()
if (NOT Thrust_ENABLE_INSTALL_RULES)
  install(
    DIRECTORY "${CCCL_SOURCE_DIR}/thrust/thrust"
    DESTINATION "${_cccl_include_dir}"
    FILES_MATCHING
    PATTERN "*.h"
    PATTERN "*.inl"
  )
endif()
if (SKBUILD_METADATA_DIR)
  set(_tile_sdk_license_dir "${SKBUILD_METADATA_DIR}/licenses/tile-provider")
else()
  set(_tile_sdk_license_dir "${CMAKE_INSTALL_DATADIR}/licenses/cuda-coop-tile")
endif()
install(
  FILES
    "${CUDA_COOP_TILE_SDK_ROOT}/LICENSES/Apache-2.0.txt"
    "${CUDA_COOP_TILE_SDK_ROOT}/LICENSES/NVIDIA.txt"
  DESTINATION "${_tile_sdk_license_dir}"
  ${_tile_sdk_optional_notices}
)
if (NOT SKBUILD)
  foreach (
    _license
    LICENSE
    cub/LICENSE.TXT
    libcudacxx/LICENSE.TXT
    thrust/LICENSE
  )
    get_filename_component(_component "${_license}" DIRECTORY)
    install(
      FILES "${CCCL_SOURCE_DIR}/${_license}"
      DESTINATION
        "${CMAKE_INSTALL_DATADIR}/licenses/cuda-coop-tile/${_component}"
    )
  endforeach()
endif()
configure_package_config_file(
  cmake/cuda-coop-tile-config.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/cuda-coop-tile-config.cmake"
  INSTALL_DESTINATION "${CUDA_COOP_TILE_INSTALL_CMAKE_DIR}"
  PATH_VARS
    _cccl_include_dir
    CUDA_COOP_TILE_INSTALL_INCLUDE_DIR
    CUDA_COOP_TILE_INSTALL_LIBRARY_DIR
)
install(
  FILES
    "${CMAKE_CURRENT_BINARY_DIR}/cuda-coop-tile-config.cmake"
    cmake/cuda-coop-tile-link.cmake
  DESTINATION "${CUDA_COOP_TILE_INSTALL_CMAKE_DIR}"
)
configure_file(
  cmake/install-provider-manifest.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/install-provider-manifest.cmake"
  @ONLY
)
install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/install-provider-manifest.cmake")

if (CUDA_COOP_TILE_BUILD_TESTS)
  enable_language(CUDA)
  if (
    DEFINED CMAKE_CUDA_COMPILER_TOOLKIT_ROOT
    AND NOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}" STREQUAL ""
  )
    file(REAL_PATH "${CUDAToolkit_BIN_DIR}" _tile_ctk_bin)
    file(
      REAL_PATH "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}/bin"
      _tile_cuda_lang_bin
    )
    if (NOT _tile_ctk_bin STREQUAL _tile_cuda_lang_bin)
      message(
        FATAL_ERROR
        "Enabled CUDA compiler toolkit (${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}/bin) disagrees with CUDAToolkit (${CUDAToolkit_BIN_DIR}). Set CMAKE_CUDA_COMPILER or CUDACXX to match the selected CUDA 13.5 toolkit."
      )
    endif()
  endif()
  enable_testing()
  add_subdirectory(test)
endif()
set(CUDA_COOP_TILE_INTERFACE_FILE "${_interface}" PARENT_SCOPE)
set(CUDA_COOP_TILE_LIBRARY_FILE "${_tilelib}" PARENT_SCOPE)
