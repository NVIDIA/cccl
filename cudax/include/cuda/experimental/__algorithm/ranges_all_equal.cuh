//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDAX_ALGORITHM_RANGES_ALL_EQUAL_CUH
#define __CUDAX_ALGORITHM_RANGES_ALL_EQUAL_CUH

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
#include <cuda/std/__functional/reference_wrapper.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/projected.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__type_traits/remove_reference.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental::ranges
{
namespace __all_equal
{
// Pointers rather than references keep it copy-assignable, as an algorithm may require.
template <class _Pred, class _Front>
struct __equals_front
{
  _Pred* __pred_;
  _Front* __front_;

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Up>
  [[nodiscard]] _CCCL_API constexpr bool operator()(_Up&& __x) const
  {
    return static_cast<bool>(::cuda::std::invoke(*__pred_, ::cuda::std::forward<_Up>(__x), *__front_));
  }
};

struct __fn
{
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(
    class _Iter, class _Sent, class _Pred = ::cuda::std::ranges::equal_to, class _Proj = ::cuda::std::identity)
  _CCCL_REQUIRES(
    ::cuda::std::forward_iterator<_Iter> _CCCL_AND ::cuda::std::sentinel_for<_Sent, _Iter> _CCCL_AND ::cuda::std::
      indirect_binary_predicate<_Pred, ::cuda::std::projected<_Iter, _Proj>, ::cuda::std::projected<_Iter, _Proj>>)
  [[nodiscard]] _CCCL_API constexpr bool
  _CCCL_STATIC_CALL_OPERATOR(_Iter __first, _Sent __last, _Pred __pred = {}, _Proj __proj = {})
  {
    if (__first == __last)
    {
      return true;
    }
    // Both bindings extend the life of a prvalue to the end of the call, so the first element is neither copied nor
    // moved, and a move-only one works.
    auto&& __elem  = *__first;
    auto&& __front = ::cuda::std::invoke(__proj, ::cuda::std::forward<decltype(__elem)>(__elem));
    if (!static_cast<bool>(::cuda::std::invoke(__pred, __front, __front)))
    {
      return false;
    }
    ++__first;
    return ::cuda::std::ranges::all_of(
      ::cuda::std::move(__first),
      ::cuda::std::move(__last),
      __equals_front<_Pred, ::cuda::std::remove_reference_t<decltype(__front)>>{
        ::cuda::std::addressof(__pred), ::cuda::std::addressof(__front)},
      // __front may refer into the projection, so it must not be moved.
      ::cuda::std::ref(__proj));
  }

  _CCCL_TEMPLATE(class _Range, class _Pred = ::cuda::std::ranges::equal_to, class _Proj = ::cuda::std::identity)
  _CCCL_REQUIRES(::cuda::std::ranges::forward_range<_Range> _CCCL_AND ::cuda::std::indirect_binary_predicate<
                 _Pred,
                 ::cuda::std::projected<::cuda::std::ranges::iterator_t<_Range>, _Proj>,
                 ::cuda::std::projected<::cuda::std::ranges::iterator_t<_Range>, _Proj>>)
  [[nodiscard]] _CCCL_API constexpr bool
  _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Pred __pred = {}, _Proj __proj = {})
  {
    return __fn{}(::cuda::std::ranges::begin(__range),
                  ::cuda::std::ranges::end(__range),
                  ::cuda::std::move(__pred),
                  ::cuda::std::move(__proj));
  }
};
} // namespace __all_equal

inline namespace __cpo
{
//! @brief Whether every element of a range, after projection, compares equal to the first; @c true for an empty range.
//!
//! With @c p0 the projected first element, it is @c true if @c pred(p0, p0) holds and @c pred(x, p0) holds for every
//! later projected element @c x, the element first and @c p0 second, as in @c all_equal_to. Later elements are never
//! compared with each other, so with a @c pred that isn't transitive, such as a tolerance, the result depends on which
//! element comes first. The self-comparison makes a range holding a single NaN give @c false. Each element is
//! projected once. It needs a forward range. To check that a range is ordered, use @c cuda::std::is_sorted or
//! @c cuda::std::adjacent_find.
_CCCL_GLOBAL_CONSTANT auto all_equal = __all_equal::__fn{};
} // namespace __cpo
} // namespace cuda::experimental::ranges

#include <cuda/std/__cccl/epilogue.h>

#endif // __CUDAX_ALGORITHM_RANGES_ALL_EQUAL_CUH
