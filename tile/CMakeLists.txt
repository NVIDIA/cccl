# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

cmake_minimum_required(VERSION 3.21)
project(cuda_coop_tile LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if (NOT CCCL_SOURCE_DIR)
  get_filename_component(
    CCCL_SOURCE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    ABSOLUTE
  )
endif()

set(
  CUDA_COOP_TILE_INSTALL_INCLUDE_DIR
  "${CMAKE_INSTALL_INCLUDEDIR}"
  CACHE PATH
  "Tile and CCCL header installation directory"
)
set(
  CUDA_COOP_TILE_INSTALL_LIBRARY_DIR
  "${CMAKE_INSTALL_LIBDIR}/cuda-coop-tile"
  CACHE PATH
  "TileLib installation directory"
)
set(
  CUDA_COOP_TILE_INSTALL_CMAKE_DIR
  "${CMAKE_INSTALL_LIBDIR}/cmake/cuda-coop-tile"
  CACHE PATH
  "Tile CMake package installation directory"
)
option(CUDA_COOP_TILE_BUILD_TESTS "Build Tile C++ runtime tests" OFF)

include("${CMAKE_CURRENT_SOURCE_DIR}/cpp/cmake/resolve-build-input.cmake")
_cuda_coop_tile_resolve_build_input(
  CUDA_COOP_TILE_SDK_ROOT PATH "Override the bundled Tile linkage-provider SDK"
)
_cuda_coop_tile_resolve_build_input(
  CUDA_COOP_TILE_INTERFACE_TRANSLATOR FILEPATH "CUDA Tile 13.5 declaration translator"
)

if (NOT CUDA_COOP_TILE_SDK_ROOT)
  set(CUDA_COOP_TILE_SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/cpp/tilelib/_vendor")
else()
  # Older external SDKs may not have separate license files.
  set(_tile_sdk_optional_notices OPTIONAL)
endif()
set(_cuda_coop_tile_rejected_translators "")
if (NOT CUDA_COOP_TILE_INTERFACE_TRANSLATOR)
  _cuda_coop_tile_discover_translator(
    CUDA_COOP_TILE_INTERFACE_TRANSLATOR
    _cuda_coop_tile_rejected_translators
  )
  if (CUDA_COOP_TILE_INTERFACE_TRANSLATOR)
    message(
      STATUS
      "Using cuda-tile-translate: ${CUDA_COOP_TILE_INTERFACE_TRANSLATOR}"
    )
  endif()
endif()
if (NOT CUDA_COOP_TILE_INTERFACE_TRANSLATOR)
  if (_cuda_coop_tile_rejected_translators)
    string(
      JOIN ", "
      _rejected_translator_list
      ${_cuda_coop_tile_rejected_translators}
    )
    message(
      FATAL_ERROR
      "Found cuda-tile-translate inside the Tile or CCCL source tree (${_rejected_translator_list}); install or place cuda-tile-translate outside the source tree, or set CUDA_COOP_TILE_INTERFACE_TRANSLATOR to an external executable"
    )
  endif()
  message(
    FATAL_ERROR
    "CUDA_COOP_TILE_INTERFACE_TRANSLATOR must identify the CUDA 13.5 cuda-tile-translate executable when cuda-tile-translate is not installed or on PATH"
  )
endif()

set(_cuda_coop_tile_expected_cuda_root "")
set(_cuda_coop_tile_user_toolkit_root "")
if (DEFINED CUDAToolkit_ROOT AND NOT "${CUDAToolkit_ROOT}" STREQUAL "")
  _cuda_coop_tile_normalize_path(
    "${CUDAToolkit_ROOT}"
    _cuda_coop_tile_user_toolkit_root
  )
elseif (NOT "$ENV{CUDAToolkit_ROOT}" STREQUAL "")
  _cuda_coop_tile_normalize_path(
    "$ENV{CUDAToolkit_ROOT}"
    _cuda_coop_tile_user_toolkit_root
  )
endif()
if (
  _cuda_coop_tile_user_toolkit_root
  AND NOT IS_DIRECTORY "${_cuda_coop_tile_user_toolkit_root}/bin"
)
  message(
    FATAL_ERROR
    "CUDAToolkit_ROOT does not name a CUDA toolkit directory with bin/: ${_cuda_coop_tile_user_toolkit_root}"
  )
endif()
_cuda_coop_tile_resolve_explicit_cuda_root(_cuda_coop_tile_explicit_cuda_root)
_cuda_coop_tile_resolve_compiler_cuda_root(_cuda_coop_tile_compiler_cuda_root)
if (_cuda_coop_tile_explicit_cuda_root AND _cuda_coop_tile_user_toolkit_root)
  file(REAL_PATH "${_cuda_coop_tile_explicit_cuda_root}/bin" _explicit_cuda_bin)
  file(REAL_PATH "${_cuda_coop_tile_user_toolkit_root}/bin" _user_cuda_bin)
  if (NOT _explicit_cuda_bin STREQUAL _user_cuda_bin)
    message(
      FATAL_ERROR
      "CUDA_COOP_TILE_CUDA_ROOT (${_cuda_coop_tile_explicit_cuda_root}) disagrees with CUDAToolkit_ROOT (${_cuda_coop_tile_user_toolkit_root})"
    )
  endif()
endif()
if (_cuda_coop_tile_explicit_cuda_root AND _cuda_coop_tile_compiler_cuda_root)
  file(REAL_PATH "${_cuda_coop_tile_explicit_cuda_root}/bin" _explicit_cuda_bin)
  file(REAL_PATH "${_cuda_coop_tile_compiler_cuda_root}/bin" _compiler_cuda_bin)
  if (NOT _explicit_cuda_bin STREQUAL _compiler_cuda_bin)
    message(
      FATAL_ERROR
      "CUDA_COOP_TILE_CUDA_ROOT (${_cuda_coop_tile_explicit_cuda_root}) disagrees with the CUDA compiler toolkit (${_cuda_coop_tile_compiler_cuda_root})"
    )
  endif()
endif()
if (_cuda_coop_tile_user_toolkit_root)
  set(_cuda_coop_tile_expected_cuda_root "${_cuda_coop_tile_user_toolkit_root}")
elseif (_cuda_coop_tile_explicit_cuda_root)
  set(
    _cuda_coop_tile_expected_cuda_root
    "${_cuda_coop_tile_explicit_cuda_root}"
  )
elseif (_cuda_coop_tile_compiler_cuda_root)
  set(
    _cuda_coop_tile_expected_cuda_root
    "${_cuda_coop_tile_compiler_cuda_root}"
  )
else()
  _cuda_coop_tile_discover_cuda_13_5(_cuda_coop_tile_expected_cuda_root)
endif()
if (
  _cuda_coop_tile_expected_cuda_root
  AND NOT CUDAToolkit_ROOT
  AND "$ENV{CUDAToolkit_ROOT}" STREQUAL ""
)
  set(CUDAToolkit_ROOT "${_cuda_coop_tile_expected_cuda_root}")
endif()
if (_cuda_coop_tile_expected_cuda_root AND CUDAToolkit_BIN_DIR)
  file(REAL_PATH "${CUDAToolkit_BIN_DIR}" _cached_cuda_bin)
  file(REAL_PATH "${_cuda_coop_tile_expected_cuda_root}/bin" _expected_cuda_bin)
  if (NOT _cached_cuda_bin STREQUAL _expected_cuda_bin)
    message(
      FATAL_ERROR
      "CUDAToolkit cached ${CUDAToolkit_BIN_DIR} instead of ${_cuda_coop_tile_expected_cuda_root}/bin. Ensure CUDA_COOP_TILE_CUDA_ROOT agrees with CUDAToolkit_ROOT and any enabled CUDA compiler, or reconfigure in a fresh build directory to clear cached CUDAToolkit_* entries."
    )
  endif()
endif()
set(_cuda_coop_tile_saved_cudacxx "")
set(_cuda_coop_tile_restore_cudacxx FALSE)
set(_cuda_coop_tile_saved_cuda_compiler "")
set(_cuda_coop_tile_restore_cuda_compiler FALSE)
set(_cuda_coop_tile_restore_cuda_compiler_local FALSE)
if (
  NOT _cuda_coop_tile_compiler_cuda_root
  AND (CUDAToolkit_ROOT OR NOT "$ENV{CUDAToolkit_ROOT}" STREQUAL "")
)
  if (NOT "$ENV{CUDACXX}" STREQUAL "")
    set(_cuda_coop_tile_saved_cudacxx "$ENV{CUDACXX}")
    set(_cuda_coop_tile_restore_cudacxx TRUE)
    unset(ENV{CUDACXX})
  endif()
  if (DEFINED CMAKE_CUDA_COMPILER AND NOT "${CMAKE_CUDA_COMPILER}" STREQUAL "")
    set(_cuda_coop_tile_saved_cuda_compiler "${CMAKE_CUDA_COMPILER}")
    if (
      NOT DEFINED CACHE{CMAKE_CUDA_COMPILER}
      OR NOT "$CACHE{CMAKE_CUDA_COMPILER}" STREQUAL "${CMAKE_CUDA_COMPILER}"
    )
      set(_cuda_coop_tile_restore_cuda_compiler_local TRUE)
    endif()
    set(_cuda_coop_tile_restore_cuda_compiler TRUE)
    set(CMAKE_CUDA_COMPILER "")
  endif()
endif()
find_package(CUDAToolkit 13.5 REQUIRED)
if (_cuda_coop_tile_restore_cudacxx)
  set(ENV{CUDACXX} "${_cuda_coop_tile_saved_cudacxx}")
endif()
if (_cuda_coop_tile_restore_cuda_compiler)
  if (_cuda_coop_tile_restore_cuda_compiler_local)
    set(CMAKE_CUDA_COMPILER "${_cuda_coop_tile_saved_cuda_compiler}")
  else()
    unset(CMAKE_CUDA_COMPILER)
  endif()
endif()
if (_cuda_coop_tile_expected_cuda_root)
  file(REAL_PATH "${CUDAToolkit_BIN_DIR}" _actual_cuda_bin)
  file(REAL_PATH "${_cuda_coop_tile_expected_cuda_root}/bin" _expected_cuda_bin)
  if (NOT _actual_cuda_bin STREQUAL _expected_cuda_bin)
    message(
      FATAL_ERROR
      "CUDAToolkit resolved ${CUDAToolkit_BIN_DIR} instead of ${_cuda_coop_tile_expected_cuda_root}/bin. Ensure CUDA_COOP_TILE_CUDA_ROOT agrees with CUDAToolkit_ROOT and any enabled CUDA compiler, or reconfigure in a fresh build directory to clear cached CUDAToolkit_* entries."
    )
  endif()
endif()
if (NOT CUDAToolkit_VERSION VERSION_LESS 13.6)
  message(
    FATAL_ERROR
    "This TileLib targets the CUDA 13.5 SIMT preview; use a CUDA 13.5 toolkit"
  )
endif()
find_program(
  CUDA_COOP_TILE_TILEIRAS
  tileiras
  HINTS "${CUDAToolkit_BIN_DIR}"
  NO_DEFAULT_PATH
  REQUIRED
)

foreach (
  _file
  include/tile_ir/linkage_provider/LinkageProviderAPI.h
  include/tile_ir/linkage_provider/TileIRBytecodeBuilder.h
  include/linkage_providers/TileLinkageProvider.h
  include/linkage_providers/ImplCatalogBuilder.h
)
  if (
    NOT EXISTS "${CUDA_COOP_TILE_SDK_ROOT}/${_file}"
    OR IS_DIRECTORY "${CUDA_COOP_TILE_SDK_ROOT}/${_file}"
  )
    message(FATAL_ERROR "The supplied Tile provider SDK is missing ${_file}")
  endif()
endforeach()
set(
  _tile_bytecode_source
  "${CUDA_COOP_TILE_SDK_ROOT}/src/TileIRBytecodeBuilder.cpp"
)
if (NOT EXISTS "${_tile_bytecode_source}")
  # The original external SDK supplies the builder in C.
  set(
    _tile_bytecode_source
    "${CUDA_COOP_TILE_SDK_ROOT}/src/TileIRBytecodeBuilder.c"
  )
endif()
if (
  NOT EXISTS "${_tile_bytecode_source}"
  OR IS_DIRECTORY "${_tile_bytecode_source}"
)
  message(
    FATAL_ERROR
    "The Tile provider SDK needs src/TileIRBytecodeBuilder.cpp or .c"
  )
endif()
if (
  NOT EXISTS "${CUDA_COOP_TILE_INTERFACE_TRANSLATOR}"
  OR IS_DIRECTORY "${CUDA_COOP_TILE_INTERFACE_TRANSLATOR}"
)
  message(
    FATAL_ERROR
    "CUDA_COOP_TILE_INTERFACE_TRANSLATOR does not name a file"
  )
endif()

if (CUDA_COOP_TILE_BUILD_TESTS)
  enable_testing()
endif()
add_subdirectory(cpp)

if (NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(
    CUDA_COOP_TILE_INTERFACE_FILE
    "${CUDA_COOP_TILE_INTERFACE_FILE}"
    PARENT_SCOPE
  )
  set(CUDA_COOP_TILE_LIBRARY_FILE "${CUDA_COOP_TILE_LIBRARY_FILE}" PARENT_SCOPE)
endif()
