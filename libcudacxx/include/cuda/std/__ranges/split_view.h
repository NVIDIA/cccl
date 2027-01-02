//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_SPLIT_VIEW_H
#define _CUDA_STD___RANGES_SPLIT_VIEW_H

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
#include <cuda/std/__functional/ranges_operations.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__iterator/indirectly_comparable.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/non_propagating_cache.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/single_view.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/split_common.h>
#include <cuda/std/__ranges/subrange.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_copy_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_default_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/cstddef>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

#if _CCCL_HAS_CONCEPTS()
template <forward_range _View, forward_range _Pattern>
  requires view<_View> && view<_Pattern>
        && indirectly_comparable<iterator_t<_View>, iterator_t<_Pattern>, ranges::equal_to>
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View,
          class _Pattern,
          enable_if_t<forward_range<_View> && view<_View>, int>                                              = 0,
          enable_if_t<forward_range<_Pattern> && view<_Pattern>, int>                                        = 0,
          enable_if_t<indirectly_comparable<iterator_t<_View>, iterator_t<_Pattern>, ranges::equal_to>, int> = 0>
#endif // !_CCCL_HAS_CONCEPTS()
//! @brief Split a forward range into subranges separated by a delimiter.
class split_view : public view_interface<split_view<_View, _Pattern>>
{
  _View __base_{};
  _Pattern __pattern_{};
  using _Iter     = iterator_t<_View>;
  using _Subrange = subrange<_Iter>;
  __non_propagating_cache<_Subrange> __first_;

  [[nodiscard]] _CCCL_API constexpr _Subrange __find_next(_Iter __it)
  {
    const auto __last    = ::cuda::std::ranges::end(__base_);
    const auto __pat     = ::cuda::std::ranges::begin(__pattern_);
    const auto __pat_end = ::cuda::std::ranges::end(__pattern_);
    if (__pat == __pat_end)
    {
      if (__it != __last)
      {
        ++__it;
      }
      return {__it, __it};
    }
    for (; __it != __last; ++__it)
    {
      auto __cursor = __it;
      if (::cuda::std::ranges::__split_match(__cursor, __last, __pat, __pat_end))
      {
        return {__it, __cursor};
      }
    }
    return {__it, __it};
  }

public:
  struct __iterator
  {
    using iterator_concept  = forward_iterator_tag;
    using iterator_category = input_iterator_tag;
    using value_type        = _Subrange;
    using difference_type   = range_difference_t<_View>;

    split_view* __parent_ = nullptr;
    _Iter __current_{};
    _Subrange __next_{};
    bool __trailing_empty_ = false;

    _CCCL_HIDE_FROM_ABI __iterator() = default;
    _CCCL_API constexpr __iterator(split_view& __parent, _Iter __current, _Subrange __next)
        : __parent_(::cuda::std::addressof(__parent))
        , __current_(::cuda::std::move(__current))
        , __next_(::cuda::std::move(__next))
    {}

    [[nodiscard]] _CCCL_API constexpr _Iter base() const noexcept(is_nothrow_copy_constructible_v<_Iter>)
    {
      return __current_;
    }

    [[nodiscard]] _CCCL_API constexpr value_type operator*() const
    {
      return {__current_, __next_.begin()};
    }

    _CCCL_API constexpr __iterator& operator++()
    {
      const auto __last = ::cuda::std::ranges::end(__parent_->__base_);
      __current_        = __next_.begin();
      if (__current_ == __last)
      {
        __trailing_empty_ = false;
      }
      else
      {
        __current_        = __next_.end();
        __trailing_empty_ = __current_ == __last;
        __next_           = __trailing_empty_ ? _Subrange{__current_, __current_} : __parent_->__find_next(__current_);
      }
      return *this;
    }
    _CCCL_API constexpr __iterator operator++(int)
    {
      auto __old = *this;
      ++*this;
      return __old;
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ == __y.__current_ && __x.__trailing_empty_ == __y.__trailing_empty_;
    }
#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, const __iterator& __y)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017
  };

  struct __sentinel
  {
    sentinel_t<_View> __end_{};
    _CCCL_HIDE_FROM_ABI __sentinel() = default;
    _CCCL_API constexpr explicit __sentinel(split_view& __parent)
        : __end_(::cuda::std::ranges::end(__parent.__base_))
    {}
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, const __sentinel& __y)
    {
      return __x.__current_ == __y.__end_ && !__x.__trailing_empty_;
    }

#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __sentinel& __y, const __iterator& __x)
    {
      return __x == __y;
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, const __sentinel& __y)
    {
      return !(__x == __y);
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __sentinel& __y, const __iterator& __x)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017
  };
  _CCCL_TEMPLATE(class _View2 = _View, class _Pattern2 = _Pattern)
  _CCCL_REQUIRES(default_initializable<_View2> _CCCL_AND default_initializable<_Pattern2>)
  _CCCL_API constexpr split_view() noexcept(is_nothrow_default_constructible_v<_View2>
                                            && is_nothrow_default_constructible_v<_Pattern2>)
  {}

  _CCCL_API constexpr explicit split_view(_View __base, _Pattern __pattern) noexcept(
    is_nothrow_move_constructible_v<_View> && is_nothrow_move_constructible_v<_Pattern>)
      : __base_(::cuda::std::move(__base))
      , __pattern_(::cuda::std::move(__pattern))
  {}

  _CCCL_TEMPLATE(class _Range)
  _CCCL_REQUIRES(forward_range<_Range> _CCCL_AND constructible_from<_View, views::all_t<_Range>> _CCCL_AND
                   constructible_from<_Pattern, single_view<range_value_t<_Range>>>)
  _CCCL_API constexpr explicit split_view(_Range&& __range, range_value_t<_Range> __element)
      : __base_(::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range)))
      , __pattern_(::cuda::std::ranges::views::single(::cuda::std::move(__element)))
  {}

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(copy_constructible<_View2>)
  [[nodiscard]] _CCCL_API constexpr _View base() const& noexcept(is_nothrow_copy_constructible_v<_View>)
  {
    return __base_;
  }

  [[nodiscard]] _CCCL_API constexpr _View base() && noexcept(is_nothrow_move_constructible_v<_View>)
  {
    return ::cuda::std::move(__base_);
  }

  [[nodiscard]] _CCCL_API constexpr __iterator begin()
  {
    auto __it = ::cuda::std::ranges::begin(__base_);
    if (!__first_.__has_value())
    {
      __first_.__emplace(__find_next(__it));
    }
    return {*this, ::cuda::std::move(__it), *__first_};
  }

  [[nodiscard]] _CCCL_API constexpr auto end()
  {
    if constexpr (common_range<_View>)
    {
      return __iterator{*this, ::cuda::std::ranges::end(__base_), {}};
    }
    else
    {
      return __sentinel{*this};
    }
  }
};

template <class _Range, class _Pattern>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES split_view(_Range&&, _Pattern&&)
  -> split_view<views::all_t<_Range>, views::all_t<_Pattern>>;

template <class _Range>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES split_view(_Range&&, range_value_t<_Range>)
  -> split_view<views::all_t<_Range>, single_view<range_value_t<_Range>>>;

_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(split_view)

template <class _View, class _Pattern>
inline constexpr size_t __static_size_v<split_view<_View, _Pattern>> = __static_size_v<_View> == 0 ? 0 : dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS

_CCCL_BEGIN_NAMESPACE_CPO(__split)
struct __fn
{
  template <class _Range, class _Pattern>
  [[nodiscard]] _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Pattern&& __pattern)
    -> decltype(split_view{::cuda::std::forward<_Range>(__range), ::cuda::std::forward<_Pattern>(__pattern)})
  {
    return split_view{::cuda::std::forward<_Range>(__range), ::cuda::std::forward<_Pattern>(__pattern)};
  }

  _CCCL_TEMPLATE(class _Pattern)
  _CCCL_REQUIRES(constructible_from<decay_t<_Pattern>, _Pattern>)
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Pattern&& __pattern) noexcept(is_nothrow_constructible_v<decay_t<_Pattern>, _Pattern>)
  {
    return ::cuda::std::ranges::__pipeable_bind_back(__fn{}, ::cuda::std::forward<_Pattern>(__pattern));
  }
};
_CCCL_END_NAMESPACE_CPO
inline namespace __cpo
{
//! @brief Split on an element or a range of elements.
_CCCL_GLOBAL_CONSTANT auto split = __split::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_SPLIT_VIEW_H
