//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CCCL_COMPILER_H
#define __CCCL_COMPILER_H

#include <cuda/std/__cccl/preprocessor.h>

// A detected product supplies its version encoder, major and minor to the selected query.
// An absent product discards the query and its arguments.
// For example:
//   #define MYLIB_MAKE_VERSION(_MAJOR, _MINOR) (((_MAJOR) * 100) + (_MINOR))
//   #define MYLIB_FOO(_QUERY, ...) _QUERY(MYLIB_MAKE_VERSION, 1, 2, __VA_ARGS__)
//   #define MYLIB_BAR(...) 0
//   #define MYLIB(...) _CCCL_VERSION_COMPARE(MYLIB_##__VA_ARGS__)
// MYLIB(FOO), MYLIB(FOO, ==, 1) and MYLIB(FOO, ==, 1, 2) are true. Every query for BAR is false.
#define _CCCL_VERSION_PRESENT(...)                                                        1
#define _CCCL_VERSION_COMPARE_MAJOR(_ENCODE, _MAJOR, _MINOR, _OP, _REQ_MAJOR, _REQ_MINOR) ((_MAJOR) _OP(_REQ_MAJOR))
#define _CCCL_VERSION_COMPARE_MAJOR_MINOR(_ENCODE, _MAJOR, _MINOR, _OP, _REQ_MAJOR, _REQ_MINOR) \
  (_ENCODE(_MAJOR, _MINOR) _OP _ENCODE(_REQ_MAJOR, _REQ_MINOR))

#define _CCCL_VERSION_COMPARE_IMPL(_PRODUCT, _OP, _MAJOR, _MINOR, _QUERY, ...) \
  (_PRODUCT(_QUERY, _OP, _MAJOR, _MINOR) != 0)
#define _CCCL_VERSION_COMPARE(...)       \
  _CCCL_VERSION_COMPARE_IMPL(            \
    __VA_ARGS__,                         \
    _CCCL_VERSION_COMPARE_MAJOR_MINOR,   \
    _CCCL_VERSION_COMPARE_MAJOR,         \
    _CCCL_VERSION_COMPARE_BAD_ARG_COUNT, \
    _CCCL_VERSION_PRESENT,               \
    0)

#define _CCCL_MAKE_VERSION(_MAJOR, _MINOR) (((_MAJOR) * 100) + (_MINOR))

// NVRTC is a CUDA compiler without a host compiler, so no host compiler is ever detected. Use
// _CCCL_CUDA_COMPILER(NVRTC) to detect it.
#ifdef __CUDACC_RTC__
#  define _CCCL_COMPILER(...) 0
#else // ^^^ __CUDACC_RTC__ ^^^ / vvv !__CUDACC_RTC__ vvv
#  define _CCCL_COMPILER(...) _CCCL_VERSION_COMPARE(_CCCL_COMPILER_##__VA_ARGS__)
#endif // ^^^ !__CUDACC_RTC__ ^^^

#define _CCCL_COMPILER_NVHPC(...)    0
#define _CCCL_COMPILER_CLANG(...)    0
#define _CCCL_COMPILER_GCC(...)      0
#define _CCCL_COMPILER_MSVC(...)     0
#define _CCCL_COMPILER_MSVC2019(...) 0
#define _CCCL_COMPILER_MSVC2022(...) 0
#define _CCCL_COMPILER_MSVC2026(...) 0

// Determine the host compiler and its version
#ifdef __CUDACC_RTC__
// NVRTC has no host compiler
#elif defined(__INTEL_COMPILER)
#  ifndef CCCL_IGNORE_DEPRECATED_COMPILER
#    warning \
      "The Intel C++ Compiler Classic (icc/icpc) is not supported by CCCL. Define CCCL_IGNORE_DEPRECATED_COMPILER to suppress this message."
#  endif // !CCCL_IGNORE_DEPRECATED_COMPILER
#elif defined(__NVCOMPILER)
#  undef _CCCL_COMPILER_NVHPC
#  define _CCCL_COMPILER_NVHPC(_QUERY, ...) \
    _QUERY(_CCCL_MAKE_VERSION, __NVCOMPILER_MAJOR__, __NVCOMPILER_MINOR__, __VA_ARGS__)
#elif defined(__clang__)
#  undef _CCCL_COMPILER_CLANG
#  define _CCCL_COMPILER_CLANG(_QUERY, ...) _QUERY(_CCCL_MAKE_VERSION, __clang_major__, __clang_minor__, __VA_ARGS__)
#elif defined(__GNUC__)
#  undef _CCCL_COMPILER_GCC
#  define _CCCL_COMPILER_GCC(_QUERY, ...) _QUERY(_CCCL_MAKE_VERSION, __GNUC__, __GNUC_MINOR__, __VA_ARGS__)
#elif defined(_MSC_VER)
// see https://learn.microsoft.com/en-us/cpp/overview/compiler-versions?view=msvc-180#version-macros
#  undef _CCCL_COMPILER_MSVC
#  define _CCCL_COMPILER_MSVC(_QUERY, ...) _QUERY(_CCCL_MAKE_VERSION, _MSC_VER / 100, _MSC_VER % 100, __VA_ARGS__)
#  if _CCCL_COMPILER(MSVC, <, 19, 20)
#    ifndef CCCL_IGNORE_DEPRECATED_COMPILER
#      error \
        "Visual Studio 2017 (MSC_VER < 1920) and older are not supported by CCCL. Define CCCL_IGNORE_DEPRECATED_COMPILER to suppress this error."
#    endif
#  endif // _CCCL_COMPILER(MSVC, <, 19, 20)
#  if _CCCL_COMPILER(MSVC, >=, 19, 20) && _CCCL_COMPILER(MSVC, <, 19, 30)
#    undef _CCCL_COMPILER_MSVC2019
#    define _CCCL_COMPILER_MSVC2019 _CCCL_COMPILER_MSVC
#  endif // _CCCL_COMPILER(MSVC, >=, 19, 20) && _CCCL_COMPILER(MSVC, <, 19, 30)
#  if _CCCL_COMPILER(MSVC, >=, 19, 30) && _CCCL_COMPILER(MSVC, <, 19, 50)
#    undef _CCCL_COMPILER_MSVC2022
#    define _CCCL_COMPILER_MSVC2022 _CCCL_COMPILER_MSVC
#  endif // _CCCL_COMPILER(MSVC, >=, 19, 30) && _CCCL_COMPILER(MSVC, <, 19, 50)
#  if _CCCL_COMPILER(MSVC, >=, 19, 50)
#    undef _CCCL_COMPILER_MSVC2026
#    define _CCCL_COMPILER_MSVC2026 _CCCL_COMPILER_MSVC
#  endif // _CCCL_COMPILER(MSVC, >=, 19, 45)
#endif

#if defined(__CUDACC__) || defined(_NVHPC_CUDA)
#  define _CCCL_CUDA_COMPILATION() 1
#else // ^^^ compiling .cu file ^^^ / vvv not compiling .cu file vvv
#  define _CCCL_CUDA_COMPILATION() 0
#endif // ^^^ not compiling .cu file ^^^

// Without a CUDA compilation no CUDA compiler is ever detected.
#if _CCCL_CUDA_COMPILATION()
#  define _CCCL_CUDA_COMPILER(...) _CCCL_VERSION_COMPARE(_CCCL_CUDA_COMPILER_##__VA_ARGS__)
#else // ^^^ _CCCL_CUDA_COMPILATION() ^^^ / vvv !_CCCL_CUDA_COMPILATION() vvv
#  define _CCCL_CUDA_COMPILER(...) 0
#endif // ^^^ !_CCCL_CUDA_COMPILATION() ^^^

#define _CCCL_CUDA_COMPILER_NVCC(...)  0
#define _CCCL_CUDA_COMPILER_NVHPC(...) 0
#define _CCCL_CUDA_COMPILER_CLANG(...) 0
#define _CCCL_CUDA_COMPILER_NVRTC(...) 0

// Determine the cuda compiler
#if _CCCL_CUDA_COMPILATION()
#  ifdef __NVCC__
#    undef _CCCL_CUDA_COMPILER_NVCC
#    define _CCCL_CUDA_COMPILER_NVCC(_QUERY, ...) \
      _QUERY(_CCCL_MAKE_VERSION, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __VA_ARGS__)
#  elif defined(_NVHPC_CUDA)
#    undef _CCCL_CUDA_COMPILER_NVHPC
#    define _CCCL_CUDA_COMPILER_NVHPC _CCCL_COMPILER_NVHPC
#  elif defined(__CUDA__) && _CCCL_COMPILER(CLANG)
#    undef _CCCL_CUDA_COMPILER_CLANG
#    define _CCCL_CUDA_COMPILER_CLANG _CCCL_COMPILER_CLANG
#  elif defined(__CUDACC_RTC__)
#    undef _CCCL_CUDA_COMPILER_NVRTC
#    define _CCCL_CUDA_COMPILER_NVRTC(_QUERY, ...) \
      _QUERY(_CCCL_MAKE_VERSION, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __VA_ARGS__)
#  endif // ^^^ __CUDACC_RTC__ ^^^
#endif // _CCCL_CUDA_COMPILATION()

// Determine if we are compiling host code, this includes both CUDA and C++ compilation
// nvc++ does not define __CUDA_ARCH__, but it compiles both host and device code at the same time
#ifndef __CUDA_ARCH__
#  define _CCCL_HOST_COMPILATION() 1
#else // ^^^ compiling host code ^^^ / vvv not compiling host code vvv
#  define _CCCL_HOST_COMPILATION() 0
#endif // ^^^ not compiling host code ^^^

#if (_CCCL_CUDA_COMPILATION() && defined(__CUDA_ARCH__)) || _CCCL_CUDA_COMPILER(NVHPC)
#  define _CCCL_DEVICE_COMPILATION() 1
#else // ^^^ compiling device code ^^^ / vvv not compiling device code vvv
#  define _CCCL_DEVICE_COMPILATION() 0
#endif // ^^^ not compiling device code ^^^

// Disable tile support for now
// NOLINTNEXTLINE(readability-avoid-unconditional-preprocessor-if)
#if 0 // defined(__CUDACC_TILE__) && _CCCL_CUDA_COMPILER(NVCC, >, 13, 3)
#  define _CCCL_TILE_COMPILATION() 1
#else // ^^^ compiling .cu file in tile mode ^^^ / vvv not compiling in tile mode vvv
#  define _CCCL_TILE_COMPILATION() 0
#endif // ^^^ not compiling .cu file ^^^

#define _CCCL_CUDA_MAKE_VERSION(_MAJOR, _MINOR) ((_MAJOR) * 1000 + (_MINOR) * 10)

// clang-cuda does not define __CUDACC_VER_MAJOR__ and friends. They are instead retrieved from the CUDA_VERSION macro
// defined in "cuda.h". clang-cuda automatically pre-includes "__clang_cuda_runtime_wrapper.h" which includes "cuda.h"
#if _CCCL_CUDA_COMPILER(NVCC) || _CCCL_CUDA_COMPILER(NVHPC) || _CCCL_CUDA_COMPILER(NVRTC)
#  define _CCCL_CUDACC(_QUERY, ...) \
    _QUERY(_CCCL_CUDA_MAKE_VERSION, __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __VA_ARGS__)
#elif _CCCL_CUDA_COMPILER(CLANG)
#  define _CCCL_CUDACC(_QUERY, ...) \
    _QUERY(_CCCL_CUDA_MAKE_VERSION, CUDA_VERSION / 1000, (CUDA_VERSION % 1000) / 10, __VA_ARGS__)
#endif // ^^^ _CCCL_CUDA_COMPILER(CLANG) ^^^

#ifdef _CCCL_CUDACC
#  define _CCCL_CUDACC_EQUAL(...)    _CCCL_VERSION_COMPARE(_CCCL_CUDACC, ==, __VA_ARGS__)
#  define _CCCL_CUDACC_BELOW(...)    _CCCL_VERSION_COMPARE(_CCCL_CUDACC, <, __VA_ARGS__)
#  define _CCCL_CUDACC_AT_LEAST(...) _CCCL_VERSION_COMPARE(_CCCL_CUDACC, >=, __VA_ARGS__)
#else // ^^^ has a CUDA compiler ^^^ / vvv no CUDA compiler vvv
#  define _CCCL_CUDACC_EQUAL(...)    0
#  define _CCCL_CUDACC_BELOW(...)    0
#  define _CCCL_CUDACC_AT_LEAST(...) 0
#endif // ^^^ no CUDA compiler ^^^

#if _CCCL_CUDA_COMPILATION() && _CCCL_CUDACC_BELOW(12) && !defined(CCCL_IGNORE_DEPRECATED_CUDA_BELOW_12)
#  error "CUDA versions below 12 are not supported." \
"Define CCCL_IGNORE_DEPRECATED_CUDA_BELOW_12 to suppress this message."
#endif

// Define the pragma for the host compiler
#if _CCCL_COMPILER(MSVC)
#  define _CCCL_PRAGMA(_ARG) __pragma(_ARG)
#else
// _ARG has already been macro-expanded when it reaches the stringizing helper.
#  define _CCCL_PRAGMA(_ARG) _Pragma(_CCCL_TO_STRING2(_ARG))
#endif // _CCCL_COMPILER(MSVC)

// Define the proper object format for NVHPC and NVRTC
#if (_CCCL_COMPILER(NVHPC) && defined(__linux__)) || _CCCL_CUDA_COMPILER(NVRTC)
#  ifndef __ELF__
#    define __ELF__
#  endif // !__ELF__
#endif // _CCCL_COMPILER(NVHPC) || _CCCL_CUDA_COMPILER(NVRTC)

#if _CCCL_DEVICE_COMPILATION()
#  define _CCCL_PRAGMA_UNROLL(_N)    _CCCL_PRAGMA(unroll _N)
#  define _CCCL_PRAGMA_UNROLL_FULL() _CCCL_PRAGMA(unroll)
#elif _CCCL_COMPILER(NVHPC) || _CCCL_CUDA_COMPILER(NVRTC) || _CCCL_COMPILER(CLANG)
#  define _CCCL_PRAGMA_UNROLL(_N)    _CCCL_PRAGMA(unroll _N)
#  define _CCCL_PRAGMA_UNROLL_FULL() _CCCL_PRAGMA(unroll)
#elif _CCCL_COMPILER(GCC, >=, 8)
// gcc supports only #pragma GCC unroll, but that causes problems when compiling with nvcc. So, we use #pragma unroll
// when compiling device code, and #pragma GCC unroll when compiling host code, but we need to suppress the warning
// about the unknown pragma for nvcc.
// #pragma GCC unroll does not support full unrolling, so we use the maximum value that it supports.
#  define _CCCL_PRAGMA_UNROLL(_N) \
    _CCCL_BEGIN_NV_DIAG_SUPPRESS(1675) _CCCL_PRAGMA(GCC unroll _N) _CCCL_END_NV_DIAG_SUPPRESS()
#  define _CCCL_PRAGMA_UNROLL_FULL() _CCCL_PRAGMA_UNROLL(65534)
#else // ^^^ has pragma unroll support ^^^ / vvv no pragma unroll support vvv
#  define _CCCL_PRAGMA_UNROLL(_N)
#  define _CCCL_PRAGMA_UNROLL_FULL()
#endif // ^^^ no pragma unroll support ^^^

#define _CCCL_PRAGMA_NOUNROLL() _CCCL_PRAGMA_UNROLL(1)

#if _CCCL_COMPILER(MSVC)
#  define _CCCL_WARNING(_MSG) _CCCL_PRAGMA(message(__FILE__ ":" _CCCL_TO_STRING(__LINE__) ": warning: " _MSG))
#else // ^^^ _CCCL_COMPILER(MSVC) ^^^ / vvv !_CCCL_COMPILER(MSVC) vvv
#  define _CCCL_WARNING(_MSG) _CCCL_PRAGMA(GCC warning _MSG)
#endif // !_CCCL_COMPILER(MSVC)

// Freestanding environment detection
// NVRTC is treated as freestanding since it has no access to the host standard library
#if defined(_CCCL_ENABLE_FREESTANDING) || _CCCL_CUDA_COMPILER(NVRTC)
#  define _CCCL_FREESTANDING() 1
#  define _CCCL_HOSTED()       0
#  if !_CCCL_CUDA_COMPILER(NVRTC)
#    define _CCCL_HOSTJIT() 1
#  else // ^^^ !_CCCL_CUDA_COMPILER(NVRTC) ^^^ / vvv _CCCL_CUDA_COMPILER(NVRTC) vvv
#    define _CCCL_HOSTJIT() 0
#  endif // ^^^ _CCCL_CUDA_COMPILER(NVRTC) ^^^
#  define _CCCL_NO_TYPEID
#else // ^^^ _CCCL_ENABLE_FREESTANDING ||  _CCCL_CUDA_COMPILER(NVRTC) ^^^ / vvv Hosted environment vvv
#  define _CCCL_FREESTANDING() 0
#  define _CCCL_HOSTED()       1
#  define _CCCL_HOSTJIT()      0
#endif // Hosted environment

#endif // __CCCL_COMPILER_H
