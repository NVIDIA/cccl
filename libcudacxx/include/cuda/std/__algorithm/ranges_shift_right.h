//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ALGORITHM_RANGES_SHIFT_RIGHT_H
#define _CUDA_STD___ALGORITHM_RANGES_SHIFT_RIGHT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__algorithm/iterator_operations.h>
#include <cuda/std/__algorithm/shift_right.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/incrementable_traits.h>
#include <cuda/std/__iterator/iter_move.h>
#include <cuda/std/__iterator/next.h>
#include <cuda/std/__iterator/permutable.h>
#include <cuda/std/__iterator/prev.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/subrange.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CPO(__shift_right)
struct __fn
{
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Iter, class _Sent)
  _CCCL_REQUIRES(permutable<_Iter> _CCCL_AND sentinel_for<_Sent, _Iter>)
  _CCCL_API constexpr subrange<_Iter>
  _CCCL_STATIC_CALL_OPERATOR(_Iter __first, _Sent __last, iter_difference_t<_Iter> __n)
  {
    _CCCL_ASSERT(__n >= 0, "The shift count must be non-negative");
    if (__n == 0)
    {
      return {__first, ::cuda::std::ranges::next(__first, __last)};
    }

    if constexpr (bidirectional_iterator<_Iter>)
    {
      const auto __end = ::cuda::std::ranges::next(__first, __last);
      auto __mid       = ::cuda::std::ranges::prev(__end, __n, __first);
      auto __result    = __end;
      while (__first != __mid)
      {
        *--__result = ::cuda::std::ranges::iter_move(--__mid);
      }
      return {__result, __end};
    }
    else
    {
      const auto __ret = ::cuda::std::ranges::next(__first, __n, __last);
      return {__ret, ::cuda::std::__shift_right_forward<_RangeAlgPolicy>(__first, __ret, __last)};
    }
  }

  _CCCL_TEMPLATE(class _Range)
  _CCCL_REQUIRES(forward_range<_Range> _CCCL_AND permutable<iterator_t<_Range>>)
  _CCCL_API constexpr borrowed_subrange_t<_Range>
  _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, range_difference_t<_Range> __n)
  {
    return __fn{}(::cuda::std::ranges::begin(__range), ::cuda::std::ranges::end(__range), __n);
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Shift elements to the right and return the subrange of retained elements.
_CCCL_GLOBAL_CONSTANT auto shift_right = __shift_right::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ALGORITHM_RANGES_SHIFT_RIGHT_H
