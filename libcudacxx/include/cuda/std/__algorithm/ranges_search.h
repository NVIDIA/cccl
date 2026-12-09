//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ALGORITHM_RANGES_SEARCH_H
#define _CUDA_STD___ALGORITHM_RANGES_SEARCH_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__algorithm/search.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__functional/identity.h>
#include <cuda/std/__functional/ranges_operations.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/indirectly_comparable.h>
#include <cuda/std/__iterator/next.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/subrange.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CPO(__search)
struct __fn
{
  _CCCL_TEMPLATE(class _Iter1,
                 class _Sent1,
                 class _Iter2,
                 class _Sent2,
                 class _Pred  = ::cuda::std::ranges::equal_to,
                 class _Proj1 = identity,
                 class _Proj2 = identity)
  _CCCL_REQUIRES(
    forward_iterator<_Iter1> _CCCL_AND sentinel_for<_Sent1, _Iter1> _CCCL_AND forward_iterator<_Iter2> _CCCL_AND
      sentinel_for<_Sent2, _Iter2> _CCCL_AND indirectly_comparable<_Iter1, _Iter2, _Pred, _Proj1, _Proj2>)
  [[nodiscard]] _CCCL_API constexpr subrange<_Iter1> _CCCL_STATIC_CALL_OPERATOR(
    _Iter1 __first1,
    _Sent1 __last1,
    _Iter2 __first2,
    _Sent2 __last2,
    _Pred __pred   = {},
    _Proj1 __proj1 = {},
    _Proj2 __proj2 = {})
  {
    const auto __match = ::cuda::std::__search_impl(
      ::cuda::std::move(__first1),
      ::cuda::std::move(__last1),
      ::cuda::std::move(__first2),
      ::cuda::std::move(__last2),
      __pred,
      __proj1,
      __proj2);
    return {__match.first, __match.second};
  }

  _CCCL_TEMPLATE(class _Range1,
                 class _Range2,
                 class _Pred  = ::cuda::std::ranges::equal_to,
                 class _Proj1 = identity,
                 class _Proj2 = identity)
  _CCCL_REQUIRES(forward_range<_Range1> _CCCL_AND forward_range<_Range2> _CCCL_AND
                   indirectly_comparable<iterator_t<_Range1>, iterator_t<_Range2>, _Pred, _Proj1, _Proj2>)
  [[nodiscard]] _CCCL_API constexpr borrowed_subrange_t<_Range1> _CCCL_STATIC_CALL_OPERATOR(
    _Range1&& __range1, _Range2&& __range2, _Pred __pred = {}, _Proj1 __proj1 = {}, _Proj2 __proj2 = {})
  {
    if constexpr (sized_range<_Range1> && sized_range<_Range2>)
    {
      // A needle longer than the haystack cannot match.
      if (::cuda::std::ranges::size(__range1) < ::cuda::std::ranges::size(__range2))
      {
        auto __end1 =
          ::cuda::std::ranges::next(::cuda::std::ranges::begin(__range1), ::cuda::std::ranges::end(__range1));
        return {__end1, __end1};
      }
    }
    const auto __match = ::cuda::std::__search_impl(
      ::cuda::std::ranges::begin(__range1),
      ::cuda::std::ranges::end(__range1),
      ::cuda::std::ranges::begin(__range2),
      ::cuda::std::ranges::end(__range2),
      __pred,
      __proj1,
      __proj2);
    return {__match.first, __match.second};
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
_CCCL_GLOBAL_CONSTANT auto search = __search::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ALGORITHM_RANGES_SEARCH_H
