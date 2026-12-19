# Check source code for issues that can be found by pattern matching:
add_test(
  NAME libcudacxx.test.cmake.check_source_files
  # gersemi: off
  COMMAND
    "${CMAKE_COMMAND}"
      -D "LIBCUDACXX_SOURCE_DIR=${libcudacxx_SOURCE_DIR}"
      -P "${CMAKE_CURRENT_LIST_DIR}/check_source_files.cmake"
  # gersemi: on
)

# Configure and build lib/fp, the library behind CCCL_FPMP_LIB=1 of <cuda/fpmp>,
# the way a user does: as a project of its own, with the compilers of this
# build. The device archives are built where the CUDA compiler is nvcc, for an
# architecture that every supported GPU runs. The tests of that project check
# that the generated sources of the library are up to date, and run programs
# that use the libraries; they run where Python is recent enough for the
# generator. The configuration under test is passed on: a multi-config
# generator builds it and finds the tests of that project only when it is
# named. lib/fp requires CMake 4.0.
if (CMAKE_VERSION VERSION_GREATER_EQUAL 4.0)
  set(
    fp_lib_options
    "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
    "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
  )
  if (CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    list(
      APPEND fp_lib_options
      "-DCCCL_FP_ENABLE_DEVICE=ON"
      "-DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}"
      "-DCMAKE_CUDA_ARCHITECTURES=75"
    )
    if (CMAKE_CUDA_HOST_COMPILER)
      list(
        APPEND fp_lib_options
        "-DCMAKE_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER}"
      )
    endif()
  endif()
  set(fp_lib_test_command)
  if (Python_VERSION VERSION_GREATER_EQUAL 3.10)
    list(
      APPEND fp_lib_options
      "-DCCCL_FP_ENABLE_CODEGEN=ON"
      "-DCCCL_FP_ENABLE_TESTING=ON"
      "-DPython3_EXECUTABLE=${Python_EXECUTABLE}"
    )
    set(
      fp_lib_test_command
      --test-command
      "${CMAKE_CTEST_COMMAND}"
      -C
      "$<CONFIG>"
      --output-on-failure
    )
  endif()
  add_test(
    NAME libcudacxx.test.cmake.fp_lib
    # gersemi: off
    COMMAND
      "${CMAKE_CTEST_COMMAND}"
        --build-and-test "${CCCL_SOURCE_DIR}/lib/fp" "${CMAKE_CURRENT_BINARY_DIR}/fp_lib"
        --build-generator "${CMAKE_GENERATOR}"
        --build-config "$<CONFIG>"
        --build-options ${fp_lib_options}
        ${fp_lib_test_command}
    # gersemi: on
  )
endif()
