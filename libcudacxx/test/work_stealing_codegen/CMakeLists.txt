##===----------------------------------------------------------------------===##
##
## Part of libcu++ in the CUDA C++ Core Libraries,
## under the Apache License v2.0 with LLVM Exceptions.
## See https://llvm.org/LICENSE.txt for license information.
## SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
## SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
##
##===----------------------------------------------------------------------===##

add_custom_target(libcudacxx.test.work_stealing.sass)

if (
  CMAKE_CXX_COMPILER_ID STREQUAL NVHPC
  OR CMAKE_CUDA_COMPILER_ID STREQUAL Clang
)
  message(
    "-- Skipping work stealing codegen tests with ${CMAKE_CUDA_COMPILER_ID}"
  )
  return()
endif()

# The implementation for SM100 and newer requires PTX ISA 8.7.
if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
  message(
    STATUS
    "Skipping work stealing SASS codegen tests: CUDA 12.8 or newer is required"
  )
  return()
endif()

libcudacxx_codegen_check_tools(libcudacxx_codegen_tests_enabled)
if (NOT libcudacxx_codegen_tests_enabled)
  return()
endif()

libcudacxx_codegen_get_cuda_architectures(
  requested_work_stealing_codegen_cuda_archs
  SASS
)
set(work_stealing_codegen_cuda_archs)
foreach (arch IN LISTS requested_work_stealing_codegen_cuda_archs)
  string(REGEX MATCH "^[0-9]+" numeric_arch "${arch}")
  if (numeric_arch GREATER_EQUAL 100)
    list(APPEND work_stealing_codegen_cuda_archs "${arch}")
  endif()
endforeach()
if (NOT work_stealing_codegen_cuda_archs)
  message(
    STATUS
    "No compatible CUDA architectures requested; skipping work stealing SASS codegen tests"
  )
  return()
endif()

file(GLOB work_stealing_codegen_tests CONFIGURE_DEPENDS "*.cu")

libcudacxx_codegen_add_sass_tests(
  AGGREGATE_TARGET libcudacxx.test.work_stealing.sass
  TARGET_PREFIX work_stealing_codegen
  ARCHITECTURES ${work_stealing_codegen_cuda_archs}
  TESTS ${work_stealing_codegen_tests}
)
