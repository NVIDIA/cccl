# 3.18 is the minimum for including the project with add_subdirectory.
# 3.21 is the minimum for the developer build.
cmake_minimum_required(VERSION 3.18)

# sccache cannot handle the -Fd option generating pdb files:
if (POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
endif()

# Determine whether CCCL is the top-level project or included into
# another project via add_subdirectory()

if (NOT DEFINED CCCL_TOPLEVEL_PROJECT)
  # DO NOT REMOVE THE FOLLOWING LINE
  set(CCCL_TOPLEVEL_PROJECT OFF)
  # REQUIRED FOR CCCL TO WORK VIA CPM WITH INSTALL RULES

  if ("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_CURRENT_LIST_DIR}")
    set(CCCL_TOPLEVEL_PROJECT ON)
  endif()
endif()

# Enable CXX so CMake can configure install paths
project(CCCL LANGUAGES CXX)

# Enable CCCL specific platform files
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

include(cmake/CCCLInstallRules.cmake)

# Support adding CCCL to a parent project via add_subdirectory.
include(cmake/CCCLAddSubdirHelper.cmake) # Always include, this is used by subprojects as well.
if (NOT CCCL_TOPLEVEL_PROJECT)
  include(cmake/CCCLAddSubdir.cmake)
endif()

if (CCCL_TOPLEVEL_PROJECT AND NOT CCCL_SKIP_BUILD_CHECKS)
  # We require a higher cmake version for dev builds
  cmake_minimum_required(VERSION 3.21)

  # Handle special CCCL values for CMAKE_CUDA_ARCHITECTURES
  include(cmake/CCCLCheckCudaArchitectures.cmake)
  cccl_check_cuda_architectures()

  # Perform developer build checks
  include(cmake/CCCLDevBuildChecks.cmake)
  cccl_dev_build_checks()
endif()

option(CCCL_ENABLE_LIBCUDACXX "Enable the libcu++ developer build." OFF)
option(CCCL_ENABLE_CUB "Enable the CUB developer build." OFF)
option(CCCL_ENABLE_THRUST "Enable the Thrust developer build." OFF)
option(CCCL_ENABLE_TESTING "Enable CUDA C++ Core Library tests." OFF)
option(CCCL_ENABLE_EXAMPLES "Enable CUDA C++ Core Library examples." OFF)
option(CCCL_ENABLE_C_PARALLEL "Enable CUDA C Parallel Library." OFF)
option(
  CCCL_ENABLE_C_PARALLEL_V2
  "Enable CUDA C Parallel Library v2 (HostJIT-based)."
  OFF
)
option(CCCL_ENABLE_C_EXPERIMENTAL_STF "Enable CUDA C CUDASTF Library." OFF)
option(CCCL_ENABLE_NVBENCH_HELPER "Enable the NVBench Helper Dev Build." OFF)

if ("NVHPC" STREQUAL "${CMAKE_CXX_COMPILER_ID}")
  set(CCCL_ENABLE_BENCHMARKS OFF)
else()
  option(CCCL_ENABLE_BENCHMARKS "Enable CUDA C++ Core Library benchmarks." OFF)
endif()

option(CCCL_FORCE_TILE_TESTS "Force tests to be run as a tile program" OFF)
option(CCCL_ENABLE_TILE "Enable tile support" ${CCCL_FORCE_TILE_TESTS})

option(
  CCCL_ENABLE_UNSTABLE
  "Enable targets and developer build options for unstable projects."
  OFF
)
if (CCCL_ENABLE_UNSTABLE)
  option(
    CCCL_ENABLE_CUDAX
    "Enable the CUDA Experimental developer build."
    ${CCCL_TOPLEVEL_PROJECT}
  )
else()
  # Always off if unstable disabled:
  # Note that this doesn't override the cache variable, but rather creates a new
  # directory-scoped variable that shadows it. This is sufficient for our purposes.
  set(CCCL_ENABLE_CUDAX OFF)
endif()

include(CTest)
enable_testing()

option(CCCL_USE_LIBCXX "Use libc++ when compiling and linking" OFF)
option(CCCL_ENABLE_CLANG_TIDY "Enable clang-tidy" OFF)
mark_as_advanced(CCCL_ENABLE_CLANG_TIDY)

if (CCCL_TOPLEVEL_PROJECT)
  include(cmake/AppendOptionIfAvailable.cmake)
  include(cmake/CCCLUtilities.cmake) # include this before other CCCL helpers

  include(cmake/CCCLAddExecutable.cmake)
  include(cmake/CCCLBuildCompilerTargets.cmake)
  include(cmake/CCCLClangdCompileInfo.cmake)
  include(cmake/CCCLConfigureTarget.cmake)
  include(cmake/CCCLEnsureMetaTargets.cmake)
  include(cmake/CCCLGenerateHeaderTests.cmake)
  include(cmake/CCCLGetDependencies.cmake)
  include(cmake/CCCLTestParams.cmake)
  include(cmake/CCCLAddTidyTarget.cmake)

  cccl_build_compiler_targets()
  if (CCCL_ENABLE_CLANG_TIDY)
    cccl_tidy_init()
  endif()
endif()

option(
  CCCL_ENABLE_CUDA_SMOKE_TESTS
  "Build the CUDA runtime smoke test (cccl.test.cuda_runtime_smoke)."
  OFF
)
set(CCCL_CUDA_SMOKE_TARGET cccl.test.cuda_runtime_smoke)

add_subdirectory(libcudacxx)
add_subdirectory(cub)
add_subdirectory(thrust)

if (CCCL_ENABLE_UNSTABLE)
  add_subdirectory(cudax)
endif()

if (
  CCCL_ENABLE_C_PARALLEL
  OR CCCL_ENABLE_C_PARALLEL_V2
  OR CCCL_ENABLE_C_EXPERIMENTAL_STF
)
  add_subdirectory(c)
endif()

if (CCCL_ENABLE_TESTING)
  add_subdirectory("ci")
  add_subdirectory("test")
endif()

if (CCCL_ENABLE_CUDA_SMOKE_TESTS AND CCCL_TOPLEVEL_PROJECT)
  add_subdirectory(test/cuda_smoke)
endif()

if (CCCL_ENABLE_EXAMPLES)
  add_subdirectory(examples)
endif()

if (CCCL_ENABLE_NVBENCH_HELPER)
  add_subdirectory(nvbench_helper)
endif()

# TEMPORARY (nvcc parallelism experiment). Letters in -DCCCL_EXP=...:
# F: the compiles that end a cold build start first. L<n>: only the longest of them get nvcc --threads=<n>.
# The names are the steps with the largest weighted time in cold CI builds.
if ("${CCCL_EXP}" MATCHES "F|L[0-9]+")
  execute_process(
    COMMAND "${CMAKE_CUDA_COMPILER}" --version
    OUTPUT_VARIABLE exp_nvcc_version
    COMMAND_ERROR_IS_FATAL ANY
  )
  if (exp_nvcc_version MATCHES "release 12\\.")
    set(
      exp_first_candidates
      thrust.cpp.cuda.test.tuple
      thrust.cpp.cuda.test.unary_transform
      thrust.cpp.cuda.test.zip_iterator
      thrust.cpp.cuda.test.vector_insert
      thrust.cpp.cuda.test.shuffle
      thrust.cpp.cuda.test.binary_transform
      thrust.cpp.cuda.test.set_intersection_by_key
      thrust.cpp.cuda.test.set_intersection_by_key_descending
      thrust.cpp.cuda.test.gather
      thrust.cpp.cuda.test.functional_placeholders_arithmetic
    )
    set(
      exp_threads_candidates
      thrust.cpp.cuda.test.tuple
      thrust.cpp.cuda.test.unary_transform
      thrust.cpp.cuda.test.zip_iterator
    )
  else()
    set(
      exp_first_candidates
      thrust.cpp.cuda.test.scan
      thrust.cpp.cuda.test.cuda.scan.cdp_0
      thrust.cpp.cuda.test.partition
      thrust.cpp.cuda.test.scan_by_key.inclusive
      thrust.cpp.cuda.test.scan_by_key.exclusive
      thrust.cpp.cuda.test.tuple_scan
      thrust.cpp.cuda.test.transform_scan
      thrust.cpp.cuda.test.remove
      thrust.cpp.cuda.test.unique_by_key
      cub.bench.transform.heavy.base
      cub.bench.topk.pairs.base
      cub.test.device.segmented_topk_pairs.lid_0.types_1
      cub.test.device.segmented_reduce.lid_0.types_3
      cudax.test.coop.group.mapping.labeled_partition
      cudax.test.multi_gpu.algorithms.sort.range_basic
      cudax.test.multi_gpu.algorithms.sort.single_comm_basic
      cudax.test.coop.algorithm.reduce.threads_within_warp
      cudax.test.coop.algorithm.reduce.this_grid
      cudax.test.multi_gpu.algorithms.inclusive_scan.range_basic
      cudax.test.multi_gpu.algorithms.exclusive_scan.range_basic
    )
    set(
      exp_threads_candidates
      thrust.cpp.cuda.test.scan
      thrust.cpp.cuda.test.cuda.scan.cdp_0
      cub.bench.transform.heavy.base
      cccl.nvbench_helper
      cudax.test.coop.group.mapping.labeled_partition
    )
  endif()

  set(exp_first "")
  foreach (exp_target IN LISTS exp_first_candidates)
    if (TARGET ${exp_target})
      list(APPEND exp_first ${exp_target})
    endif()
  endforeach()
  set(exp_threads "")
  foreach (exp_target IN LISTS exp_threads_candidates)
    if (TARGET ${exp_target})
      list(APPEND exp_threads ${exp_target})
    endif()
  endforeach()

  if ("${CCCL_EXP}" MATCHES "F")
    message(STATUS "CCCL_EXP=${CCCL_EXP}: start first: ${exp_first}")
    if (NOT exp_first)
      message(FATAL_ERROR "CCCL_EXP=${CCCL_EXP}: no target to start first")
    endif()
    # ninja starts the step with the longest chain of steps behind it, so put a chain behind these executables.
    set(exp_chain ${exp_first})
    foreach (exp_i RANGE 1 5)
      set(exp_stamp "${CMAKE_BINARY_DIR}/exp_first/stamp.${exp_i}")
      add_custom_command(
        OUTPUT "${exp_stamp}"
        COMMAND
          "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/exp_first"
        COMMAND "${CMAKE_COMMAND}" -E touch "${exp_stamp}"
        DEPENDS ${exp_chain}
        VERBATIM
      )
      set(exp_chain "${exp_stamp}")
    endforeach()
    add_custom_target(exp_first ALL DEPENDS "${exp_chain}")
  endif()

  if ("${CCCL_EXP}" MATCHES "L([0-9]+)")
    message(
      STATUS
      "CCCL_EXP=${CCCL_EXP}: nvcc --threads=${CMAKE_MATCH_1} on: ${exp_threads}"
    )
    if (NOT exp_threads)
      message(FATAL_ERROR "CCCL_EXP=${CCCL_EXP}: no target for nvcc threads")
    endif()
    foreach (exp_target IN LISTS exp_threads)
      target_compile_options(
        ${exp_target}
        PRIVATE
          "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--threads=${CMAKE_MATCH_1}>"
      )
    endforeach()
  endif()
endif()

# Must stay at the end of this file.
include(cmake/CCCLHideThirdPartyOptions.cmake)
