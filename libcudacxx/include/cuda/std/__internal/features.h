//===---------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===---------------------------------------------------------------------===//

#ifndef _CUDA_STD___INTERNAL_FEATURES_H
#define _CUDA_STD___INTERNAL_FEATURES_H

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#define _LIBCUDACXX_HAS_CXX20_CHRONO_LITERALS() (!_CCCL_COMPILER(CLANG) || _CCCL_STD_VER >= 2020)
#define _LIBCUDACXX_HAS_MONOTONIC_CLOCK()       0
#define _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()    0

// We need `is_constant_evaluated` for clang and gcc. MSVC also needs extensive rework
#ifndef _CCCL_BUILTIN_IS_CONSTANT_EVALUATED
#  define _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS() 0
#elif _CCCL_CUDA_COMPILER(NVRTC)
#  define _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS() 0
#elif _CCCL_COMPILER(MSVC)
#  define _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS() 0
#elif _CCCL_CUDA_COMPILER(CLANG)
#  define _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS() 0
#else
#  define _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS() 1
#endif

#if _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS()
#  define _CCCL_CONSTEXPR_COMPLEX constexpr
#else
#  define _CCCL_CONSTEXPR_COMPLEX
#endif // !_LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS()

#ifndef _LIBCUDACXX_HAS_NO_INCOMPLETE_RANGES
#  define _LIBCUDACXX_HAS_NO_INCOMPLETE_RANGES
#endif // _LIBCUDACXX_HAS_NO_INCOMPLETE_RANGES

// libcu++ requires host device support for its tests. Until then restrict usage to at least 12.2
#if _CCCL_HAS_NVFP16() && _CCCL_CTK_AT_LEAST(12, 2)
#  define _LIBCUDACXX_HAS_NVFP16() 1
#else
#  define _LIBCUDACXX_HAS_NVFP16() 0
#endif // _CCCL_HAS_NVFP16() && _CCCL_CTK_AT_LEAST(12, 2)

// libcu++ requires host device support for its tests. Until then restrict usage to at least 12.2
#if _CCCL_HAS_NVBF16() && _CCCL_CTK_AT_LEAST(12, 2)
#  define _LIBCUDACXX_HAS_NVBF16() 1
#else
#  define _LIBCUDACXX_HAS_NVBF16() 0
#endif // _CCCL_HAS_NVBF16() && _CCCL_CTK_AT_LEAST(12, 2)

#if _CCCL_COMPILER(MSVC)
#  define _CCCL_ALIGNAS_TYPE(x) alignas(x)
#  define _CCCL_ALIGNAS(x)      __declspec(align(x))
#elif _CCCL_HAS_FEATURE(cxx_alignas)
#  define _CCCL_ALIGNAS_TYPE(x) alignas(x)
#  define _CCCL_ALIGNAS(x)      alignas(x)
#else
#  define _CCCL_ALIGNAS_TYPE(x) __attribute__((__aligned__(alignof(x))))
#  define _CCCL_ALIGNAS(x)      __attribute__((__aligned__(x)))
#endif // !_CCCL_COMPILER(MSVC) && !_CCCL_HAS_FEATURE(cxx_alignas)

// We can only expose constexpr allocations if the compiler supports it
// For now disable constexpr allocation support until we can actually use
#if 0 && __cpp_constexpr_dynamic_alloc >= 201907L && __cpp_lib_constexpr_dynamic_alloc >= 201907L \
  && _CCCL_STD_VER >= 2020 && !_CCCL_CUDA_COMPILER(NVRTC)
#  define _CCCL_HAS_CONSTEXPR_ALLOCATION
#  define _CCCL_CONSTEXPR_CXX20_ALLOCATION constexpr
#else // ^^^ has constexpr allocations ^^^ / vvv no constexpr allocations vvv
#  define _CCCL_CONSTEXPR_CXX20_ALLOCATION
#endif // ^^^ no constexpr allocations ^^^

// Enable removed C++17 features
#ifdef _LIBCUDACXX_ENABLE_CXX17_REMOVED_FEATURES
#  define _LIBCUDACXX_ENABLE_CXX17_REMOVED_BINDERS
#endif // _LIBCUDACXX_ENABLE_CXX17_REMOVED_FEATURES

#ifndef _CCCL_DISABLE_ADDITIONAL_DIAGNOSTICS
#  define _CCCL_DIAGNOSE_WARNING(_COND, _MSG) _CCCL_DIAGNOSE_IF(_COND, _MSG, "warning")
#  define _CCCL_DIAGNOSE_ERROR(_COND, _MSG)   _CCCL_DIAGNOSE_IF(_COND, _MSG, "error")
#else
#  define _CCCL_DIAGNOSE_WARNING(_COND, _MSG)
#  define _CCCL_DIAGNOSE_ERROR(_COND, _MSG)
#endif

#define _CCCL_HAS_SIMD_F32X2_INTRINSICS() \
  (_CCCL_CUDACC_AT_LEAST(12, 8) && _CCCL_HAS_CTK() && !_CCCL_CUDA_COMPILER(CLANG))
#define _CCCL_HAS_SIMD_F32X2_PTX() (__cccl_ptx_isa >= 860ULL)
#define _CCCL_HAS_SIMD_F32X2()                                                                   \
  ((_CCCL_HAS_SIMD_F32X2_INTRINSICS() || _CCCL_HAS_SIMD_F32X2_PTX()) && _CCCL_CUDA_COMPILATION() \
   && !_CCCL_TILE_COMPILATION())

// nvcc >= 12.8 already optimizes 16-bit X2 min/max operations to SIMD instructions
#define _CCCL_HAS_SIMD_16BIT_MIN_MAX_COMPILER_OPTIMIZATION() _CCCL_CUDA_COMPILER(NVCC, >=, 12, 8)

#define _CCCL_HAS_SIMD_8BIT_INTRINSICS() 0 // TODO(fbusato): CTK 13.2 produces non-optimal code for 8-bit SIMD instrs.
#define _CCCL_HAS_SIMD_8BIT_PTX()        (__cccl_ptx_isa >= 920ULL)
#define _CCCL_HAS_SIMD_8BIT()                                                                  \
  ((_CCCL_HAS_SIMD_8BIT_PTX() || _CCCL_HAS_SIMD_8BIT_INTRINSICS()) && _CCCL_CUDA_COMPILATION() \
   && !_CCCL_TILE_COMPILATION())

// 8-bit arithmetic and packed saturating arithmetic are natively supported on:
//   - SM120f in PTX ISA 9.2
//   - SM107f in PTX ISA 9.4
#if __cccl_ptx_isa >= 940ULL
#  define _CCCL_DISPATCH_NATIVE_SIMD_SAT_TARGET(...) \
    NV_DISPATCH_TARGET(NV_HAS_FEATURE_SM_107f, (__VA_ARGS__), NV_HAS_FEATURE_SM_120f, (__VA_ARGS__))
#else
#  define _CCCL_DISPATCH_NATIVE_SIMD_SAT_TARGET(...) NV_IF_TARGET(NV_HAS_FEATURE_SM_120f, (__VA_ARGS__))
#endif

// TODO(fbusato): CTK 13.5 produces non-optimal code for SIMD saturation intrinsics on SM107f and SM120f
#define _CCCL_HAS_SIMD_SAT_INTRINSICS() 0
#define _CCCL_HAS_SIMD_SAT_PTX()        (__cccl_ptx_isa >= 920ULL)
#define _CCCL_HAS_SIMD_SAT()                                                                 \
  ((_CCCL_HAS_SIMD_SAT_PTX() || _CCCL_HAS_SIMD_SAT_INTRINSICS()) && _CCCL_CUDA_COMPILATION() \
   && !_CCCL_TILE_COMPILATION())

// TODO(fbusato): CTK 13.4 produces non-optimal code for SIMD VABSDIFF intrinsics
#define _CCCL_HAS_SIMD_VABSDIFF_INTRINSICS() 0
#define _CCCL_HAS_SIMD_VABSDIFF_PTX()        (__cccl_ptx_isa >= 700ULL)
#define _CCCL_HAS_SIMD_VABSDIFF()                                                                      \
  ((_CCCL_HAS_SIMD_VABSDIFF_PTX() || _CCCL_HAS_SIMD_VABSDIFF_INTRINSICS()) && _CCCL_CUDA_COMPILATION() \
   && !_CCCL_TILE_COMPILATION())

// _dp4a/__dp2a were introduced in CUDA 8
#define _CCCL_HAS_SIMD_IDOT_INTRINSICS() _CCCL_HAS_CTK()
#define _CCCL_HAS_SIMD_IDOT_PTX()        (__cccl_ptx_isa >= 700ULL)
#define _CCCL_HAS_SIMD_IDOT()                                                                  \
  ((_CCCL_HAS_SIMD_IDOT_INTRINSICS() || _CCCL_HAS_SIMD_IDOT_PTX()) && _CCCL_CUDA_COMPILATION() \
   && !_CCCL_TILE_COMPILATION())

#define _CCCL_HAS_SIMD_MIN_MAX_RELU() (_CCCL_HAS_CTK() && _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION())
#define _CCCL_HAS_SIMD_ADD_MIN_MAX()  (_CCCL_HAS_CTK() && _CCCL_CUDA_COMPILATION() && !_CCCL_TILE_COMPILATION())

// Third party libraries

#if (__has_include(<dlpack/dlpack.h>) || __has_include(<dlpack.h>)) && \
     !_CCCL_CUDA_COMPILER(NVRTC) && !defined(CCCL_DISABLE_DLPACK)
#  define _CCCL_HAS_DLPACK() 1
#else // ^^^ has dlpack ^^^ / vvv no dlpack vvv
#  define _CCCL_HAS_DLPACK() 0
#endif // ^^^ no dlpack ^^^

#endif // _CUDA_STD___INTERNAL_FEATURES_H
