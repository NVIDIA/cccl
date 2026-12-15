option(
  LIBCUDACXX_TEST_WITH_NVRTC
  "Test libcu++ with runtime compilation instead of offline compilation. Only runs device side tests."
  OFF
)

###############################################################################
### C2H tests:
cccl_get_c2h()

set(c2h_all_target "libcudacxx.test.c2h_all")
add_custom_target(${c2h_all_target})

if (NOT LIBCUDACXX_TEST_WITH_NVRTC AND NOT CCCL_ENABLE_TILE)
  file(
    GLOB_RECURSE test_srcs
    RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
    CONFIGURE_DEPENDS
    *.cu
  )

  function(libcudacxx_add_test target_name_var source)
    string(REPLACE "/" "." target_name "${source}")
    string(PREPEND target_name "libcudacxx.test.")
    string(REGEX REPLACE "\\.[^.]+$" "" target_name "${target_name}")
    set(${target_name_var} ${target_name} PARENT_SCOPE)

    cccl_add_executable(
      ${target_name}
      ADD_CTEST
      NO_METATARGETS
      DIALECT ${CMAKE_CUDA_STANDARD}
      SOURCES "${source}"
    )
    target_include_directories(
      ${target_name}
      PRIVATE
        "${libcudacxx_SOURCE_DIR}/test/libcudacxx/cuda/ccclrt/common"
        "${libcudacxx_SOURCE_DIR}/test/support"
    )
    target_link_libraries(
      ${target_name}
      PRIVATE #
        libcudacxx.compiler_interface
        cccl.c2h.main
    )

    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(${target_name} PRIVATE "-Wno-attributes")
    endif()

    add_dependencies(${c2h_all_target} ${target_name})
  endfunction()

  foreach (test_src IN LISTS test_srcs)
    libcudacxx_add_test(test_target "${test_src}")
  endforeach()
endif()

###############################################################################
### Lit tests:

cmake_minimum_required(VERSION 3.27)
cmake_file_api(QUERY API_VERSION 1 CODEMODEL 2)

cccl_get_cudatoolkit()
cccl_get_dlpack()

add_executable(libcudacxx.lit EXCLUDE_FROM_ALL ../support/lit_flags_dummy.cu)
target_link_libraries(
  libcudacxx.lit
  PRIVATE libcudacxx.compiler_interface dlpack::dlpack
)

target_compile_definitions(
  libcudacxx.lit
  PRIVATE LIBCUDACXX_IGNORE_DEPRECATED_ABI
)
# The tests use assert even in Release builds.
target_compile_options(libcudacxx.lit PRIVATE -UNDEBUG)

message(STATUS "Lit enabled CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
# lit requests SASS for every architecture and adds PTX only for -virtual.
set_property(TARGET libcudacxx.lit PROPERTY CUDA_ARCHITECTURES OFF)

if (LIBCUDACXX_TEST_WITH_NVRTC)
  set(LIBCUDACXX_CUDA_TEST_WITH_NVRTC "True")

  # TODO: Use project properties to get path to binary.
  # Should also set up dependency on the project when NVRTC is enabled
  set(
    LIBCUDACXX_CUDA_COMPILER
    "${CMAKE_BINARY_DIR}/libcudacxx/test/utils/nvidia/nvrtc/nvrtcc"
  )
  set(LIBCUDACXX_CUDA_COMPILER_ARG1 "")
  # Use the NVRTCC utility to run the built test outputs
  set(
    LIBCUDACXX_EXECUTOR
    "PrefixExecutor(['${LIBCUDACXX_CUDA_COMPILER}'], LocalExecutor())"
  )

  target_compile_options(libcudacxx.lit PRIVATE -device-int128 -device-float128)
  # NVRTC needs the toolkit includes explicitly. We can't just do
  #
  # target_include_directories(libcudacxx.lit PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  #
  # Because cmake tries to be smart and will remove target include directories that it
  # thinks the compiler will already implicitly include.
  #
  # In this case cmake believes we will use either clang or nvcc to compile cuda and so
  # considers any CTK includes originating from the same CTK as the compiler to be
  # implicit. There also seems to be no way to override the compiler to be used for a
  # specific target.
  foreach (dir IN LISTS CUDAToolkit_INCLUDE_DIRS)
    target_compile_options(libcudacxx.lit PRIVATE "-I${dir}")
  endforeach()
else() # NOT LIBCUDACXX_TEST_WITH_NVRTC
  set(LIBCUDACXX_CUDA_TEST_WITH_NVRTC "False")

  set(LIBCUDACXX_CUDA_COMPILER "${CMAKE_CUDA_COMPILER}")

  target_compile_options(
    libcudacxx.lit
    PRIVATE -include "${CMAKE_CURRENT_SOURCE_DIR}/force_include.h"
  )
endif()

if ("${CMAKE_CUDA_COMPILER_ID}" STREQUAL "Clang")
  # The imported runtime target supplies the CUDA runtime for this link.
  set_property(TARGET libcudacxx.lit PROPERTY CUDA_RUNTIME_LIBRARY None)
  target_link_libraries(libcudacxx.lit PRIVATE CUDA::cuda_driver CUDA::cudart)
  target_compile_options(libcudacxx.lit PRIVATE -O1 -Wno-unused-parameter)
elseif (
  "${CMAKE_CUDA_COMPILER_ID}" STREQUAL "NVIDIA"
  AND NOT LIBCUDACXX_TEST_WITH_NVRTC
)
  target_compile_options(libcudacxx.lit PRIVATE --extended-lambda)
  # The lit suite exercises deprecated interfaces and intentionally unused parameters.
  if (MSVC)
    target_compile_definitions(
      libcudacxx.lit
      PRIVATE _CRT_SECURE_NO_WARNINGS _SILENCE_CXX20_CISO646_REMOVED_WARNING
    )
    target_compile_options(
      libcudacxx.lit
      PRIVATE
        -Xcompiler=/wd4100
        -Xcompiler=/wd4127
        -Xcompiler=/wd4180
        -Xcompiler=/wd4309
        -Xcompiler=/wd4996
    )
  else()
    target_compile_options(
      libcudacxx.lit
      PRIVATE
        -Xcompiler=-Wno-unused-parameter
        -Xcompiler=-Wno-deprecated-declarations
    )
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(
        libcudacxx.lit
        PRIVATE -Xcompiler=-Wno-literal-suffix
      )
    elseif (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      target_compile_options(
        libcudacxx.lit
        PRIVATE -Xcompiler=-Wno-user-defined-literals
      )
    endif()
  endif()
elseif ("${CMAKE_CUDA_COMPILER_ID}" STREQUAL "NVHPC")
  target_compile_options(libcudacxx.lit PRIVATE -stdpar)
  target_link_options(libcudacxx.lit PRIVATE -stdpar)
endif()

include(AddLLVM)

set(LIBCUDACXX_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")

set(
  LIBCUDACXX_TARGET_INFO
  "libcudacxx.test.target_info.LocalTI"
  CACHE STRING
  "TargetInfo to use when setting up test environment."
)
set(
  LIBCUDACXX_EXECUTOR
  "None"
  CACHE STRING
  "Executor to use when running tests."
)

set(
  LIBCUDACXX_TEST_TIMEOUT
  "200"
  CACHE STRING
  "Enable test timeouts (Default = 200, Off = 0)"
)

set(
  AUTO_GEN_COMMENT
  "## Autogenerated by libcudacxx configuration.\n# Do not edit!"
)

set(LIBCUDACXX_TEST_STANDARD_VER "c++${CMAKE_CUDA_STANDARD}")

set(lit_site_cfg_path "${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg")
configure_lit_site_cfg(
  "${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.in"
  "${lit_site_cfg_path}"
)

add_lit_testsuite(check-cudacxx
  "Running libcu++ tests"
  "${CMAKE_CURRENT_BINARY_DIR}"
)

find_program(libcudacxx_LIT lit REQUIRED)

set(
  libcudacxx_LIT_FLAGS
  ""
  CACHE STRING
  "Semi-colon separated list of flags passed to the invocation of lit."
)
message(STATUS "libcudacxx_LIT_FLAGS: ${libcudacxx_LIT_FLAGS}")

if (NOT LIBCUDACXX_TEST_WITH_NVRTC)
  # Build but don't run the tests. CI may preserve the executables for GPU test jobs
  # via LIT_OPTS.
  # Only executed if explicitly requested.
  add_custom_target(
    libcudacxx.test.lit.precompile
    # HACK: There is no way to tell CMake/ninja to always build a target serially,
    # so we make this target depend on all other libcudacxx targets to avoid oversubscribing
    # the build machine.
    # FIXME: This has nasty side effects:
    # - It's fragile and must be updated every time we add new targets to libcudacxx
    # - It oversubs `-dev` presets that configure libcudacxx alongside other CCCL projects
    # - It makes it impossible to just build this target alone since it brings in the world
    # See related issue https://github.com/NVIDIA/cccl/issues/6163.
    DEPENDS
      libcudacxx.test.public_headers
      libcudacxx.test.internal_headers
      libcudacxx.test.public_headers_host_only
      libcudacxx.test.c2h_all
    # gersemi: off
    COMMAND
      "${CMAKE_COMMAND}" -E env "LIBCUDACXX_SITE_CONFIG=${lit_site_cfg_path}"
        "${libcudacxx_LIT}"
          -vv --no-progress-bar --time-tests
          "-Dbuild_mode=$<CONFIG>"
          ${libcudacxx_LIT_FLAGS}
          "-Dexecutor=\"NoopExecutor()\""
          "${libcudacxx_SOURCE_DIR}/test/libcudacxx"
    # gersemi: on
    USES_TERMINAL
  )
endif()

# Restricted to avoid oversubscribing the GPU:
set(
  libcudacxx_LIT_PARALLEL_LEVEL
  8
  CACHE STRING
  "Parallelism used to run libcudacxx's lit test suite."
)

add_test(
  NAME libcudacxx.test.lit
  # gersemi: off
  COMMAND
    "${CMAKE_COMMAND}" -E env "LIBCUDACXX_SITE_CONFIG=${lit_site_cfg_path}"
      "${libcudacxx_LIT}"
        -vv --no-progress-bar --time-tests
        "-Dbuild_mode=$<CONFIG>"
        ${libcudacxx_LIT_FLAGS}
        -j "${libcudacxx_LIT_PARALLEL_LEVEL}"
        "${libcudacxx_SOURCE_DIR}/test/libcudacxx"
  # gersemi: on
)

set_tests_properties(
  libcudacxx.test.lit
  PROPERTIES
    # 6hr to match CI timeout
    TIMEOUT 21600
    RUN_SERIAL TRUE
)
