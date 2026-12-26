//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___RUNTIME_TYPES_H
#define _CUDA___RUNTIME_TYPES_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK() && !_CCCL_CUDA_COMPILER(NVRTC)

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_CLANG("-Wmissing-braces")
// clang complains about missing braces in CUmemLocation constructor but GCC complains if we add them

using memory_location = ::cudaMemLocation;

#  if _CCCL_CTK_AT_LEAST(12, 2)
inline constexpr memory_location host_memory_location = {::cudaMemLocationTypeHost, 0};
#  else // ^^^ CUDA 12.2+ ^^^ / vvv CUDA 12.1- vvv
// Not constexpr: for CUDA 12.1-, cudaMemLocationTypeHost isn't a named
// enumerator yet, so the fallback casts a raw int into cudaMemLocationType.
// That cast's result is only an "unspecified value" (not ill-formed) per
// [dcl.enum] when evaluated at runtime, but a constant-expression context
// (constexpr) requires it to name an enumerator, which this doesn't, so
// strict compilers reject it.
inline const memory_location host_memory_location = {
  /*cudaMemLocationTypeHost*/ static_cast<::cudaMemLocationType>(2), 0};
#  endif // ^^^ CUDA 12.1- ^^^

_CCCL_DIAG_POP

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK() && !_CCCL_CUDA_COMPILER(NVRTC)

#endif // __CUDA___RUNTIME_TYPES_H
