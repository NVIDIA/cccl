//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDAX_ALGORITHM_RANGES_ALL_EQUAL_TO_CUH
#define __CUDAX_ALGORITHM_RANGES_ALL_EQUAL_TO_CUH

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
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__functional/ranges_operations.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/projected.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::ranges
{
namespace __all_equal_to
{
//! Whether the predicate holds for an element @c x and the value, in that order.
//!
//! It holds pointers rather than references so that it is copy-assignable, as an algorithm may require.
template <class _Pred, class _Tp>
struct __equals_value
{
  _Pred* __pred_;
  const _Tp* __value_;

  template <class _Up>
  [[nodiscard]] _CCCL_API constexpr bool operator()(_Up&& __x) const
  {
    return static_cast<bool>(::cuda::std::invoke(*__pred_, ::cuda::std::forward<_Up>(__x), *__value_));
  }
};

struct __fn
{
  _CCCL_TEMPLATE(class _Iter,
                 class _Sent,
                 class _Tp,
                 class _Pred = ::cuda::std::ranges::equal_to,
                 class _Proj = ::cuda::std::identity)
  _CCCL_REQUIRES(
    ::cuda::std::input_iterator<_Iter> _CCCL_AND ::cuda::std::sentinel_for<_Sent, _Iter>
      _CCCL_AND ::cuda::std::indirect_binary_predicate<_Pred, ::cuda::std::projected<_Iter, _Proj>, const _Tp*>)
  [[nodiscard]] _CCCL_API constexpr bool
  _CCCL_STATIC_CALL_OPERATOR(_Iter __first, _Sent __last, const _Tp& __value, _Pred __pred = {}, _Proj __proj = {})
  {
    return ::cuda::std::ranges::all_of(
      ::cuda::std::move(__first),
      ::cuda::std::move(__last),
      __equals_value<_Pred, _Tp>{::cuda::std::addressof(__pred), ::cuda::std::addressof(__value)},
      ::cuda::std::move(__proj));
  }

  _CCCL_TEMPLATE(
    class _Range, class _Tp, class _Pred = ::cuda::std::ranges::equal_to, class _Proj = ::cuda::std::identity)
  _CCCL_REQUIRES(::cuda::std::ranges::input_range<_Range> _CCCL_AND ::cuda::std::indirect_binary_predicate<
                 _Pred,
                 ::cuda::std::projected<::cuda::std::ranges::iterator_t<_Range>, _Proj>,
                 const _Tp*>)
  [[nodiscard]] _CCCL_API constexpr bool
  _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, const _Tp& __value, _Pred __pred = {}, _Proj __proj = {})
  {
    return __fn{}(::cuda::std::ranges::begin(__range),
                  ::cuda::std::ranges::end(__range),
                  __value,
                  ::cuda::std::move(__pred),
                  ::cuda::std::move(__proj));
  }
};
} // namespace __all_equal_to

inline namespace __cpo
{
//! @brief Whether @c pred(proj(x), value) holds for every element @c x of a range; @c true for an empty range.
//!
//! It is to @c cuda::std::ranges::contains as @c cuda::std::ranges::all_of is to @c cuda::std::ranges::any_of:
//! @c contains asks whether some element equals @c value, and @c all_equal_to whether every element does. It reads the
//! range once, so it accepts input ranges.
_CCCL_GLOBAL_CONSTANT auto all_equal_to = __all_equal_to::__fn{};
} // namespace __cpo
} // namespace cuda::experimental::ranges

#include <cuda/std/__cccl/epilogue.h>

#endif // __CUDAX_ALGORITHM_RANGES_ALL_EQUAL_TO_CUH
