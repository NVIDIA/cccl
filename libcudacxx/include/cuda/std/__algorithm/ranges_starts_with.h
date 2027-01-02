//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ALGORITHM_RANGES_STARTS_WITH_H
#define _CUDA_STD___ALGORITHM_RANGES_STARTS_WITH_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__functional/identity.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__functional/ranges_operations.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/indirectly_comparable.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CPO(__starts_with)
struct __fn
{
  _CCCL_TEMPLATE(class _Iter1,
                 class _Sent1,
                 class _Iter2,
                 class _Sent2,
                 class _Pred  = ::cuda::std::ranges::equal_to,
                 class _Proj1 = identity,
                 class _Proj2 = identity)
  _CCCL_REQUIRES(input_iterator<_Iter1> _CCCL_AND sentinel_for<_Sent1, _Iter1> _CCCL_AND input_iterator<_Iter2> _CCCL_AND
                   sentinel_for<_Sent2, _Iter2> _CCCL_AND indirectly_comparable<_Iter1, _Iter2, _Pred, _Proj1, _Proj2>)
  [[nodiscard]] _CCCL_API constexpr bool _CCCL_STATIC_CALL_OPERATOR(
    _Iter1 __first1,
    _Sent1 __last1,
    _Iter2 __first2,
    _Sent2 __last2,
    _Pred __pred   = {},
    _Proj1 __proj1 = {},
    _Proj2 __proj2 = {})
  {
    for (; __first2 != __last2; ++__first1, (void) ++__first2)
    {
      if (__first1 == __last1
          || !::cuda::std::invoke(
            __pred, ::cuda::std::invoke(__proj1, *__first1), ::cuda::std::invoke(__proj2, *__first2)))
      {
        return false;
      }
    }
    return true;
  }

  _CCCL_TEMPLATE(class _Range1,
                 class _Range2,
                 class _Pred  = ::cuda::std::ranges::equal_to,
                 class _Proj1 = identity,
                 class _Proj2 = identity)
  _CCCL_REQUIRES(input_range<_Range1> _CCCL_AND input_range<_Range2> _CCCL_AND
                   indirectly_comparable<iterator_t<_Range1>, iterator_t<_Range2>, _Pred, _Proj1, _Proj2>)
  [[nodiscard]] _CCCL_API constexpr bool _CCCL_STATIC_CALL_OPERATOR(
    _Range1&& __r1, _Range2&& __r2, _Pred __pred = {}, _Proj1 __proj1 = {}, _Proj2 __proj2 = {})
  {
    return __fn{}(
      ::cuda::std::ranges::begin(__r1),
      ::cuda::std::ranges::end(__r1),
      ::cuda::std::ranges::begin(__r2),
      ::cuda::std::ranges::end(__r2),
      ::cuda::std::move(__pred),
      ::cuda::std::move(__proj1),
      ::cuda::std::move(__proj2));
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Checks whether the first range starts with the second after applying both projections.
_CCCL_GLOBAL_CONSTANT auto starts_with = __starts_with::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ALGORITHM_RANGES_STARTS_WITH_H
