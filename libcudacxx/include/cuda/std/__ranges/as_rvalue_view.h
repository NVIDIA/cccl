// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//
#ifndef _CUDA_STD___RANGES_AS_RVALUE_VIEW_H
#define _CUDA_STD___RANGES_AS_RVALUE_VIEW_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/constructible.h>
#include <cuda/std/__concepts/same_as.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__iterator/move_iterator.h>
#include <cuda/std/__iterator/move_sentinel.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/enable_borrowed_range.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/enable_if.h> // IWYU pragma: keep
#include <cuda/std/__type_traits/is_nothrow_copy_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_default_constructible.h> // IWYU pragma: keep
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

// Wraps an iterator in move_iterator or a sentinel in move_sentinel, unless it is already wrapped. This matches the
// result of the CTAD used by [range.as.rvalue.view].
template <class _Iter>
struct __as_rvalue_iterator
{
  using type _CCCL_NODEBUG = move_iterator<_Iter>;
};

template <class _Iter>
struct __as_rvalue_iterator<move_iterator<_Iter>>
{
  using type _CCCL_NODEBUG = move_iterator<_Iter>;
};

template <class _Iter>
using __as_rvalue_iterator_t _CCCL_NODEBUG = typename __as_rvalue_iterator<_Iter>::type;

template <class _Sent>
struct __as_rvalue_sentinel
{
  using type _CCCL_NODEBUG = move_sentinel<_Sent>;
};

template <class _Sent>
struct __as_rvalue_sentinel<move_sentinel<_Sent>>
{
  using type _CCCL_NODEBUG = move_sentinel<_Sent>;
};

template <class _Sent>
using __as_rvalue_sentinel_t _CCCL_NODEBUG = typename __as_rvalue_sentinel<_Sent>::type;

#if _CCCL_HAS_CONCEPTS()
template <view _View>
  requires input_range<_View>
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View, enable_if_t<view<_View>, int> = 0, enable_if_t<input_range<_View>, int> = 0>
#endif // !_CCCL_HAS_CONCEPTS()
class as_rvalue_view : public view_interface<as_rvalue_view<_View>>
{
  _View __base_{};

public:
#if _CCCL_HAS_CONCEPTS()
  _CCCL_HIDE_FROM_ABI as_rvalue_view()
    requires default_initializable<_View>
  = default;
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(default_initializable<_View2>)
  _CCCL_API constexpr as_rvalue_view() noexcept(is_nothrow_default_constructible_v<_View2>)
      : view_interface<as_rvalue_view<_View>>{}
  {}
#endif // !_CCCL_HAS_CONCEPTS()

  _CCCL_API constexpr explicit as_rvalue_view(_View __base) noexcept(is_nothrow_move_constructible_v<_View>)
      : __base_{::cuda::std::move(__base)}
  {}

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(copy_constructible<_View2>)
  [[nodiscard]] _CCCL_API constexpr _View base() const& noexcept(is_nothrow_copy_constructible_v<_View2>)
  {
    return __base_;
  }

  [[nodiscard]] _CCCL_API constexpr _View base() && noexcept(is_nothrow_move_constructible_v<_View>)
  {
    return ::cuda::std::move(__base_);
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES((!__simple_view<_View2>) )
  [[nodiscard]] _CCCL_API constexpr auto begin()
  {
    return __as_rvalue_iterator_t<iterator_t<_View>>{::cuda::std::ranges::begin(__base_)};
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto begin() const
  {
    return __as_rvalue_iterator_t<iterator_t<const _View>>{::cuda::std::ranges::begin(__base_)};
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES((!__simple_view<_View2>) )
  [[nodiscard]] _CCCL_API constexpr auto end()
  {
    if constexpr (common_range<_View>)
    {
      return __as_rvalue_iterator_t<iterator_t<_View>>{::cuda::std::ranges::end(__base_)};
    }
    else
    {
      return __as_rvalue_sentinel_t<sentinel_t<_View>>{::cuda::std::ranges::end(__base_)};
    }
    _CCCL_UNREACHABLE();
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto end() const
  {
    if constexpr (common_range<const _View>)
    {
      return __as_rvalue_iterator_t<iterator_t<const _View>>{::cuda::std::ranges::end(__base_)};
    }
    else
    {
      return __as_rvalue_sentinel_t<sentinel_t<const _View>>{::cuda::std::ranges::end(__base_)};
    }
    _CCCL_UNREACHABLE();
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<_View2>)
  [[nodiscard]] _CCCL_API constexpr auto size()
  {
    return ::cuda::std::ranges::size(__base_);
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto size() const
  {
    return ::cuda::std::ranges::size(__base_);
  }
};

template <class _Range>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES as_rvalue_view(_Range&&) -> as_rvalue_view<::cuda::std::ranges::views::all_t<_Range>>;

template <class _View>
inline constexpr bool enable_borrowed_range<as_rvalue_view<_View>> = enable_borrowed_range<_View>;

// This view preserves the size of its underlying range.
template <class _View>
inline constexpr size_t __static_size_v<as_rvalue_view<_View>> = __static_size_v<_View>;

template <class _View>
inline constexpr size_t __static_size_v<const as_rvalue_view<_View>> =
  (range<const as_rvalue_view<_View>>) ? __static_size_v<const _View> : dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS

_CCCL_BEGIN_NAMESPACE_CPO(__as_rvalue)

// [range.as.rvalue.overview]/2.1, with LWG 4083: only input ranges whose elements are already rvalues pass through.
template <class _Range>
_CCCL_CONCEPT __use_all = _CCCL_REQUIRES_EXPR((_Range))(
  requires(viewable_range<_Range>),
  requires(input_range<_Range>),
  requires(same_as<range_rvalue_reference_t<_Range>, range_reference_t<_Range>>));

// [range.as.rvalue.overview]/2.2
template <class _Range>
_CCCL_CONCEPT __use_as_rvalue_view = _CCCL_REQUIRES_EXPR(
  (_Range))(requires(viewable_range<_Range>), requires(input_range<_Range>), requires(!__use_all<_Range>));

struct __fn : __range_adaptor_closure<__fn>
{
  _CCCL_TEMPLATE(class _Range)
  _CCCL_REQUIRES(__use_all<_Range>)
  [[nodiscard]] _CCCL_API constexpr all_t<_Range> _CCCL_STATIC_CALL_OPERATOR(_Range&& __range) noexcept(
    noexcept(::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range))))
  {
    return ::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range));
  }

  _CCCL_TEMPLATE(class _Range)
  _CCCL_REQUIRES(__use_as_rvalue_view<_Range>)
  [[nodiscard]] _CCCL_API constexpr as_rvalue_view<all_t<_Range>> _CCCL_STATIC_CALL_OPERATOR(_Range&& __range) noexcept(
    noexcept(as_rvalue_view<all_t<_Range>>(::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range)))))
  {
    return as_rvalue_view<all_t<_Range>>(::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range)));
  }
};

_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
_CCCL_GLOBAL_CONSTANT auto as_rvalue = __as_rvalue::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_AS_RVALUE_VIEW_H
