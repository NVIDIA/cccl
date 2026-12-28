//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CCCL_EXECUTION_SPACE_H
#define __CCCL_EXECUTION_SPACE_H

#include <cuda/std/__cccl/compiler.h>
#include <cuda/std/__cccl/system_header.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cccl/cuda_capabilities.h>

// For nvcc with a host compiler that has GNU attributes, the CUDA Toolkit defines __host__ and __device__ as the
// attributes below, through two function-like macros each. Almost every function is annotated, so spell them out.
#if _CCCL_CUDA_COMPILER(NVCC) && defined(__GNUC__)
#  define _CCCL_HOST        __attribute__((host))
#  define _CCCL_DEVICE      __attribute__((device))
#  define _CCCL_HOST_DEVICE __attribute__((host)) __attribute__((device))
#elif _CCCL_CUDA_COMPILATION()
#  define _CCCL_HOST        __host__
#  define _CCCL_DEVICE      __device__
#  define _CCCL_HOST_DEVICE __host__ __device__
#else // ^^^ _CCCL_CUDA_COMPILATION ^^^ / vvv !_CCCL_CUDA_COMPILATION vvv
#  define _CCCL_HOST
#  define _CCCL_DEVICE
#  define _CCCL_HOST_DEVICE
#endif // !_CCCL_CUDA_COMPILATION

#if _CCCL_TILE_COMPILATION()
#  define _CCCL_TILE __tile__
#else // ^^^ _CCCL_TILE_COMPILATION() ^^^ / vvv !_CCCL_TILE_COMPILATION() vvv
#  define _CCCL_TILE
#endif // ^^^ !_CCCL_TILE_COMPILATION() ^^^

// `_CCCL_CUDA_TARGET_IF(SIMT)` keeps the following block on SIMT and
// `_CCCL_CUDA_TARGET_IF(TILE)` keeps it on tile. The fallback belongs after the
// statement: the `else` of `[[cuda::target_if]]` must itself be `_CCCL_CUDA_TARGET_IF`.
// Do not wrap `_CCCL_IF_NOT_CONSTEVAL`: a `[[cuda::target_if]]` statement cannot be
// evaluated in a constant expression, so the macro belongs inside that guard.
//
// NVCC 13.6 is the first version that implements the attribute. It is ill-formed in host
// context, including the host pass of an `__host__ __device__` function, so that pass uses
// `if constexpr` as well. SIMT is the taken arm there and TILE is discarded.
#if _CCCL_CUDA_COMPILER(NVCC, >=, 13, 6) && _CCCL_DEVICE_COMPILATION()
#  define _CCCL_CUDA_TARGET_IF_SIMT() [[cuda::target_if]] if (::cuda::target::device())
#  define _CCCL_CUDA_TARGET_IF_TILE() [[cuda::target_if]] if (::cuda::target::tile())
#else // ^^^ NVCC >= 13.6 device pass ^^^ / vvv no [[cuda::target_if]] vvv
#  define _CCCL_CUDA_TARGET_IF_SIMT() if constexpr (true)
#  define _CCCL_CUDA_TARGET_IF_TILE() if constexpr (false)
#endif // ^^^ no [[cuda::target_if]] ^^^
#define _CCCL_CUDA_TARGET_IF(_TARGET) _CCCL_CUDA_TARGET_IF_##_TARGET()

// clang-cuda before version 22 requires __host__ __device__ annotations on deduction guides
#if _CCCL_CUDA_COMPILER(CLANG, <, 22)
#  define _CCCL_DEDUCTION_GUIDE_ATTRIBUTES _CCCL_HOST_DEVICE
#else // ^^^ _CCCL_CUDA_COMPILER(CLANG, <, 22) ^^^ / vvv !_CCCL_CUDA_COMPILER(CLANG, <, 22) vvv
#  define _CCCL_DEDUCTION_GUIDE_ATTRIBUTES
#endif // ^^ !_CCCL_CUDA_COMPILER(CLANG, <, 22) ^^^

// Global variables of non builtin types are only device accessible if they are marked as `__device__`
#if _CCCL_DEVICE_COMPILATION() && !_CCCL_CUDA_COMPILER(NVHPC)
#  define _CCCL_GLOBAL_VARIABLE _CCCL_DEVICE
#else // ^^^ _CCCL_DEVICE_COMPILATION() && !_CCCL_CUDA_COMPILER(NVHPC) ^^^ /
      // vvv !_CCCL_DEVICE_COMPILATION() || _CCCL_CUDA_COMPILER(NVHPC) vvv
#  define _CCCL_GLOBAL_VARIABLE
#endif // ^^^ !_CCCL_DEVICE_COMPILATION() || _CCCL_CUDA_COMPILER(NVHPC) ^^^

#if (_CCCL_CUDA_COMPILER(NVCC, >=, 12, 8) || _CCCL_CUDA_COMPILER(NVRTC) || _CCCL_CUDA_COMPILER(CLANG, >=, 20)) \
  && _CCCL_PTX_ARCH() >= 700
#  define _CCCL_HAS_GRID_CONSTANT() 1
#  define _CCCL_GRID_CONSTANT       __grid_constant__
#else // ^^^ has __grid_constant__ ^^^ / vvv no __grid_constant__ vvv
#  define _CCCL_HAS_GRID_CONSTANT() 0
#  define _CCCL_GRID_CONSTANT
#endif // ^^^ no __grid_constant__ ^^^

#ifndef _CCCL_EXEC_CHECK_DISABLE
#  if _CCCL_CUDA_COMPILER(NVCC)
#    define _CCCL_EXEC_CHECK_DISABLE _CCCL_PRAGMA(nv_exec_check_disable)
#  else
#    define _CCCL_EXEC_CHECK_DISABLE
#  endif // _CCCL_CUDA_COMPILER(NVCC)
#endif // !_CCCL_EXEC_CHECK_DISABLE

#if _CCCL_CUDA_COMPILER(NVHPC)
#  define _CCCL_TARGET_CONSTEXPR
#else // ^^^ _CCCL_CUDA_COMPILER(NVHPC) ^^^ / vvv !_CCCL_CUDA_COMPILER(NVHPC) vvv
#  define _CCCL_TARGET_CONSTEXPR constexpr
#endif // ^^^ !_CCCL_CUDA_COMPILER(NVHPC) ^^^

//! @brief List of all known PTX architectures supported by this CCCL version.
#define _CCCL_KNOWN_CUDA_ARCH_LIST 50, 52, 53, 60, 61, 62, 70, 75, 80, 86, 87, 88, 89, 90, 100, 103, 107, 110, 120, 121

//! @brief List of all known architecture specific architectures supported by this CCCL version.
#define _CCCL_KNOWN_CUDA_ARCH_SPECIFIC_LIST 90, 100, 103, 107, 110, 120, 121

#endif // __CCCL_EXECUTION_SPACE_H
