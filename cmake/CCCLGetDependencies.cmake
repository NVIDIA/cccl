set(_cccl_cpm_file "${CMAKE_CURRENT_LIST_DIR}/CPM.cmake")
set(_cccl_find_module_dir "${CMAKE_CURRENT_LIST_DIR}/find_modules")

macro(cccl_get_boost_math)
  include("${_cccl_cpm_file}")
  # Boost.Math is standalone; the boostorg/boost superproject is 176 clones.
  CPMAddPackage(
    NAME boost_math
    GITHUB_REPOSITORY boostorg/math
    GIT_TAG "boost-1.83.0"
    EXCLUDE_FROM_ALL TRUE
    SYSTEM TRUE
    GIT_SHALLOW TRUE
  )
endmacro()

# The CCCL Catch2Helper library:
macro(cccl_get_c2h)
  if (NOT TARGET cccl.c2h)
    add_subdirectory("${CCCL_SOURCE_DIR}/c2h" "${CCCL_BINARY_DIR}/c2h")
  endif()
endmacro()

macro(cccl_get_catch2)
  include("${_cccl_cpm_file}")
  CPMAddPackage("gh:catchorg/Catch2@3.12.0")
  if (Catch2_ADDED AND TARGET cccl.compiler_interface.libcxx)
    # Catch2 is compiled as part of the build, so it and its users need the same standard library.
    target_link_libraries(Catch2 PUBLIC cccl.compiler_interface.libcxx)
  endif()
endmacro()

macro(cccl_get_cccl)
  find_package(
    CCCL
    CONFIG
    REQUIRED
    NO_DEFAULT_PATH # Only check the explicit HINTS below:
    HINTS "${CCCL_SOURCE_DIR}/lib/cmake/cccl/"
  )
endmacro()

macro(cccl_get_cub)
  find_package(
    CUB
    CONFIG
    REQUIRED
    NO_DEFAULT_PATH # Only check the explicit HINTS below:
    HINTS "${CCCL_SOURCE_DIR}/lib/cmake/cub/"
  )
endmacro()

macro(cccl_get_cudatoolkit)
  find_package(CUDAToolkit REQUIRED)
endmacro()

macro(cccl_get_cudax)
  find_package(
    cudax
    CONFIG
    REQUIRED
    NO_DEFAULT_PATH # Only check the explicit HINTS below:
    HINTS "${CCCL_SOURCE_DIR}/lib/cmake/cudax/"
  )
endmacro()

macro(cccl_get_dlpack)
  include("${_cccl_cpm_file}")
  CPMAddPackage("gh:dmlc/dlpack#v1.2")
endmacro()

macro(cccl_get_libcudacxx)
  find_package(
    libcudacxx
    CONFIG
    REQUIRED
    NO_DEFAULT_PATH # Only check the explicit HINTS below:
    HINTS "${CCCL_SOURCE_DIR}/lib/cmake/libcudacxx/"
  )
endmacro()

set(
  CCCL_NVBENCH_SHA
  "2514944a603a71f37cde6aeee7384fda94959542"
  CACHE STRING
  "SHA/tag to use for CCCL's NVBench."
)
mark_as_advanced(CCCL_NVBENCH_SHA)
macro(cccl_get_nvbench)
  include("${_cccl_cpm_file}")
  CPMAddPackage("gh:NVIDIA/nvbench#${CCCL_NVBENCH_SHA}")
  if (nvbench_ADDED AND TARGET cccl.compiler_interface.libcxx)
    # NVBench and the fmt that it builds are compiled as part of the build, see cccl_get_catch2().
    target_link_libraries(nvbench PUBLIC cccl.compiler_interface.libcxx)
    if (TARGET fmt)
      target_link_libraries(fmt PUBLIC cccl.compiler_interface.libcxx)
    endif()
  endif()
endmacro()

# CCCL-specific NVBench utilities
macro(cccl_get_nvbench_helper)
  if (NOT TARGET cccl.nvbench_helper)
    add_subdirectory(
      "${CCCL_SOURCE_DIR}/nvbench_helper"
      "${CCCL_BINARY_DIR}/nvbench_helper"
    )
  endif()
endmacro()

set(
  CCCL_NVHASHMAP_SHA
  "a57c8799972b02dab1c584a0b6bd7d637e1b102b"
  CACHE STRING
  "SHA/tag to use for nvHashMap."
)
mark_as_advanced(CCCL_NVHASHMAP_SHA)
# Provides `cccl.nvhashmap`, an interface target exposing nvHashMap's headers and the
# `nvhashmap_conf.hpp` that nvHashMap's CMake script generates while configuring.
macro(cccl_get_nvhashmap)
  if (NOT TARGET cccl.nvhashmap)
    include("${_cccl_cpm_file}")
    # The source archive omits nvHashMap's submodules, which only its own tests and benchmarks need.
    CPMAddPackage(
      NAME nvhashmap
      URL
        "https://github.com/NVIDIA/nvhashmap/archive/${CCCL_NVHASHMAP_SHA}.tar.gz"
      OPTIONS
        "NVHM_BUILD_TESTS OFF"
        "NVHM_BUILD_BENCH OFF"
        "NVHM_BUILD_TOOLS OFF"
    )
    add_library(cccl.nvhashmap INTERFACE)
    # nvHashMap writes its configuration header into the top-level binary directory.
    target_include_directories(
      cccl.nvhashmap
      SYSTEM
      INTERFACE "${nvhashmap_SOURCE_DIR}/include" "${CMAKE_BINARY_DIR}/include"
    )
  endif()
endmacro()

macro(cccl_get_nvtx)
  include("${_cccl_cpm_file}")
  CPMAddPackage(
    NAME NVTX
    GITHUB_REPOSITORY NVIDIA/NVTX
    GIT_TAG release-v3
    DOWNLOAD_ONLY ON
    SYSTEM ON
  )
  include("${NVTX_SOURCE_DIR}/c/nvtxImportedTargets.cmake")
endmacro()

macro(cccl_get_rapids_test)
  set(rapids-cmake-version "26.06")
  set(rapids-cmake-tag "v26.06.00")
  include("${CCCL_SOURCE_DIR}/cmake/RAPIDS.cmake")
  include(rapids-test)
endmacro()

macro(cccl_get_thrust)
  find_package(
    Thrust
    CONFIG
    REQUIRED
    NO_DEFAULT_PATH # Only check the explicit HINTS below:
    HINTS "${CCCL_SOURCE_DIR}/lib/cmake/thrust/"
  )
endmacro()

macro(cccl_get_nccl)
  list(APPEND CMAKE_MODULE_PATH "${_cccl_find_module_dir}")
  find_package(NCCL ${ARGN})
  list(POP_BACK CMAKE_MODULE_PATH)
endmacro()
