//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_SPLIT_COMMON_H
#define _CUDA_STD___RANGES_SPLIT_COMMON_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__functional/ranges_operations.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class _Iter, class _Sentinel, class _PatternIter, class _PatternSentinel>
[[nodiscard]] _CCCL_API constexpr bool
__split_match(_Iter& __it, const _Sentinel& __last, _PatternIter __pat, const _PatternSentinel& __pat_end)
{
  while (__pat != __pat_end)
  {
    if (__it == __last || !::cuda::std::ranges::equal_to{}(*__it, *__pat))
    {
      return false;
    }
    ++__it;
    ++__pat;
  }
  return true;
}

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_SPLIT_COMMON_H
