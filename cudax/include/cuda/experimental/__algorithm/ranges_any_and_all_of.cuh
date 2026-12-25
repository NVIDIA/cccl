//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDAX_ALGORITHM_RANGES_ANY_AND_ALL_OF_CUH
#define __CUDAX_ALGORITHM_RANGES_ANY_AND_ALL_OF_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__algorithm/ranges_all_of.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__functional/identity.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/projected.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::ranges
{
namespace __any_and_all_of
{
struct __fn
{
  _CCCL_TEMPLATE(class _Iter, class _Sent, class _Pred, class _Proj = ::cuda::std::identity)
  _CCCL_REQUIRES(::cuda::std::input_iterator<_Iter> _CCCL_AND ::cuda::std::sentinel_for<_Sent, _Iter>
                   _CCCL_AND ::cuda::std::indirect_unary_predicate<_Pred, ::cuda::std::projected<_Iter, _Proj>>)
  [[nodiscard]] _CCCL_API constexpr bool
  _CCCL_STATIC_CALL_OPERATOR(_Iter __first, _Sent __last, _Pred __pred, _Proj __proj = {})
  {
    if (__first == __last)
    {
      return false;
    }
    return ::cuda::std::ranges::all_of(
      ::cuda::std::move(__first), ::cuda::std::move(__last), ::cuda::std::move(__pred), ::cuda::std::move(__proj));
  }

  _CCCL_TEMPLATE(class _Range, class _Pred, class _Proj = ::cuda::std::identity)
  _CCCL_REQUIRES(
    ::cuda::std::ranges::input_range<_Range> _CCCL_AND ::cuda::std::
      indirect_unary_predicate<_Pred, ::cuda::std::projected<::cuda::std::ranges::iterator_t<_Range>, _Proj>>)
  [[nodiscard]] _CCCL_API constexpr bool _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Pred __pred, _Proj __proj = {})
  {
    return __fn{}(::cuda::std::ranges::begin(__range),
                  ::cuda::std::ranges::end(__range),
                  ::cuda::std::move(__pred),
                  ::cuda::std::move(__proj));
  }
};
} // namespace __any_and_all_of

inline namespace __cpo
{
//! @brief Whether a range is non-empty and every element, after projection, satisfies a predicate.
//!
//! Unlike @c cuda::std::ranges::all_of, an empty range gives @c false. It reads the range once, so it accepts input
//! ranges.
_CCCL_GLOBAL_CONSTANT auto any_and_all_of = __any_and_all_of::__fn{};
} // namespace __cpo
} // namespace cuda::experimental::ranges

#include <cuda/std/__cccl/epilogue.h>

#endif // __CUDAX_ALGORITHM_RANGES_ANY_AND_ALL_OF_CUH
