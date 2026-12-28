//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/version>

// Define these macros to true values. This tests that CCCL_HOST_COMPILER(FOO) is resilient against
// macro expansion in case the user defines FOO, because if CCCL_HOST_COMPILER() expands the macro,
// then the below assertions should fire.
#define NVHPC    1
#define CLANG    1
#define GCC      1
#define MSVC     1
#define MSVC2019 1
#define MSVC2022 1
#define MSVC2026 1

#if CCCL_HOST_COMPILER(NVHPC) != _CCCL_COMPILER(NVHPC)
#  error "CCCL_HOST_COMPILER(NVHPC) does not match _CCCL_COMPILER(NVHPC)"
#endif

#if CCCL_HOST_COMPILER(CLANG) != _CCCL_COMPILER(CLANG)
#  error "CCCL_HOST_COMPILER(CLANG) does not match _CCCL_COMPILER(CLANG)"
#endif

#if CCCL_HOST_COMPILER(GCC) != _CCCL_COMPILER(GCC)
#  error "CCCL_HOST_COMPILER(GCC) does not match _CCCL_COMPILER(GCC)"
#endif

#if CCCL_HOST_COMPILER(GCC, >=, 11) != _CCCL_COMPILER(GCC, >=, 11)
#  error "CCCL_HOST_COMPILER(GCC, >=, 11) does not match _CCCL_COMPILER(GCC, >=, 11)"
#endif

#if CCCL_HOST_COMPILER(CLANG, >=, 19, 0) != _CCCL_COMPILER(CLANG, >=, 19, 0)
#  error "CCCL_HOST_COMPILER(CLANG, >=, 19, 0) does not match _CCCL_COMPILER(CLANG, >=, 19, 0)"
#endif

#if CCCL_HOST_COMPILER(MSVC) != _CCCL_COMPILER(MSVC)
#  error "CCCL_HOST_COMPILER(MSVC) does not match _CCCL_COMPILER(MSVC)"
#endif

#if CCCL_HOST_COMPILER(MSVC2019) != _CCCL_COMPILER(MSVC2019)
#  error "CCCL_HOST_COMPILER(MSVC2019) does not match _CCCL_COMPILER(MSVC2019)"
#endif

#if CCCL_HOST_COMPILER(MSVC2022) != _CCCL_COMPILER(MSVC2022)
#  error "CCCL_HOST_COMPILER(MSVC2022) does not match _CCCL_COMPILER(MSVC2022)"
#endif

#if CCCL_HOST_COMPILER(MSVC2026) != _CCCL_COMPILER(MSVC2026)
#  error "CCCL_HOST_COMPILER(MSVC2026) does not match _CCCL_COMPILER(MSVC2026)"
#endif

#ifdef _CCCL_HOST_COMPILER_NVRTC
#  error "NVRTC must not be exposed as a host compiler"
#endif

// NVRTC is a CUDA compiler without a host compiler
#ifdef __CUDACC_RTC__
#  if !_CCCL_CUDA_COMPILER(NVRTC)
#    error "NVRTC must be detected as a CUDA compiler"
#  endif

#  if _CCCL_COMPILER(NVHPC) || _CCCL_COMPILER(CLANG) || _CCCL_COMPILER(GCC) || _CCCL_COMPILER(MSVC) \
    || _CCCL_COMPILER(MSVC2019) || _CCCL_COMPILER(MSVC2022) || _CCCL_COMPILER(MSVC2026)
#    error "NVRTC must not detect a host compiler"
#  endif

#  if _CCCL_COMPILER(GCC, >=, 11) || _CCCL_COMPILER(CLANG, >=, 19, 0)
#    error "NVRTC must not detect a host compiler version"
#  endif
#elif _CCCL_CUDA_COMPILER(NVRTC)
#  error "_CCCL_CUDA_COMPILER(NVRTC) must only be true when compiling with NVRTC"
#endif

#undef NVHPC
#undef CLANG
#undef GCC
#undef MSVC
#undef MSVC2019
#undef MSVC2022
#undef MSVC2026

// Exercise the CUDA queries with a colliding name and an independently known compiler version.
#define NVCC 1
#if _CCCL_CUDA_COMPILATION() && defined(__NVCC__)
static_assert(_CCCL_CUDA_COMPILER(NVCC));
static_assert(_CCCL_CUDA_COMPILER(NVCC, ==, __CUDACC_VER_MAJOR__));
static_assert(_CCCL_CUDA_COMPILER(NVCC, ==, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__));
static_assert(!_CCCL_CUDA_COMPILER(NVCC, ==, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__ + 1));
#else
static_assert(!_CCCL_CUDA_COMPILER(NVCC));
static_assert(!_CCCL_CUDA_COMPILER(NVCC, !=, 0));
static_assert(!_CCCL_CUDA_COMPILER(NVCC, <, 99, 0));
#endif
#undef NVCC

int main(int, char**)
{
  static_assert(CCCL_HOST_COMPILER(NVHPC) == _CCCL_COMPILER(NVHPC));
  static_assert(CCCL_HOST_COMPILER(CLANG) == _CCCL_COMPILER(CLANG));
  static_assert(CCCL_HOST_COMPILER(GCC) == _CCCL_COMPILER(GCC));
  static_assert(CCCL_HOST_COMPILER(MSVC) == _CCCL_COMPILER(MSVC));
  static_assert(CCCL_HOST_COMPILER(MSVC2019) == _CCCL_COMPILER(MSVC2019));
  static_assert(CCCL_HOST_COMPILER(MSVC2022) == _CCCL_COMPILER(MSVC2022));
  static_assert(CCCL_HOST_COMPILER(MSVC2026) == _CCCL_COMPILER(MSVC2026));

  static_assert(CCCL_HOST_COMPILER(NVHPC, >=, 20) == _CCCL_COMPILER(NVHPC, >=, 20));
  static_assert(CCCL_HOST_COMPILER(CLANG, >=, 19) == _CCCL_COMPILER(CLANG, >=, 19));
  static_assert(CCCL_HOST_COMPILER(GCC, >=, 11) == _CCCL_COMPILER(GCC, >=, 11));
  static_assert(CCCL_HOST_COMPILER(MSVC, >=, 19) == _CCCL_COMPILER(MSVC, >=, 19));

  static_assert(CCCL_HOST_COMPILER(NVHPC, >=, 20, 7) == _CCCL_COMPILER(NVHPC, >=, 20, 7));
  static_assert(CCCL_HOST_COMPILER(CLANG, >=, 19, 1) == _CCCL_COMPILER(CLANG, >=, 19, 1));
  static_assert(CCCL_HOST_COMPILER(GCC, >=, 11, 1) == _CCCL_COMPILER(GCC, >=, 11, 1));
  static_assert(CCCL_HOST_COMPILER(MSVC, >=, 19, 20) == _CCCL_COMPILER(MSVC, >=, 19, 20));
  return 0;
}
