//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_LAZY_SPLIT_VIEW_H
#define _CUDA_STD___RANGES_LAZY_SPLIT_VIEW_H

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
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__concepts/derived_from.h>
#include <cuda/std/__functional/ranges_operations.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/default_sentinel.h>
#include <cuda/std/__iterator/indirectly_comparable.h>
#include <cuda/std/__iterator/iter_move.h>
#include <cuda/std/__iterator/iter_swap.h>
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
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_copy_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_default_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__type_traits/maybe_const.h>
#include <cuda/std/__type_traits/void_t.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/cstddef>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class _Pattern, class = void>
inline constexpr bool __tiny_range = false;

template <class _Pattern>
inline constexpr bool __tiny_range<_Pattern, void_t<integral_constant<size_t, _Pattern::size()>>> =
  sized_range<_Pattern> && (_Pattern::size() <= 1);

template <class _Base, bool _Outer, bool = forward_range<_Base>>
struct __lazy_split_category
{};

template <class _Base, bool _Outer>
struct __lazy_split_category<_Base, _Outer, true>
{
  using _Category = typename iterator_traits<iterator_t<_Base>>::iterator_category;
  using iterator_category =
    conditional_t<_Outer,
                  input_iterator_tag,
                  conditional_t<derived_from<_Category, forward_iterator_tag>, forward_iterator_tag, _Category>>;
};

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

#if _CCCL_HAS_CONCEPTS()
template <input_range _View, forward_range _Pattern>
  requires view<_View> && view<_Pattern>
        && indirectly_comparable<iterator_t<_View>, iterator_t<_Pattern>, ranges::equal_to>
        && (forward_range<_View> || __tiny_range<_Pattern>)
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View,
          class _Pattern,
          enable_if_t<input_range<_View> && view<_View>, int>                                                = 0,
          enable_if_t<forward_range<_Pattern> && view<_Pattern>, int>                                        = 0,
          enable_if_t<indirectly_comparable<iterator_t<_View>, iterator_t<_Pattern>, ranges::equal_to>, int> = 0,
          enable_if_t<forward_range<_View> || __tiny_range<_Pattern>, int>                                   = 0>
#endif // !_CCCL_HAS_CONCEPTS()
//! @brief Split a range lazily, allowing single-pass inputs with a statically empty or single-element delimiter.
class lazy_split_view : public view_interface<lazy_split_view<_View, _Pattern>>
{
  _View __base_{};
  _Pattern __pattern_{};
  static constexpr bool __simple = __simple_view<_View> && __simple_view<_Pattern>;
  using _Cache = conditional_t<forward_range<_View>, __empty_cache, __non_propagating_cache<iterator_t<_View>>>;
  _CCCL_NO_UNIQUE_ADDRESS _Cache __current_;

public:
  template <bool _Const>
  struct __inner;

  template <bool _Const>
  struct __outer : __lazy_split_category<__maybe_const<_Const, _View>, true>
  {
    using _Base            = __maybe_const<_Const, _View>;
    using _Parent          = __maybe_const<_Const, lazy_split_view>;
    using iterator_concept = conditional_t<forward_range<_Base>, forward_iterator_tag, input_iterator_tag>;
    using difference_type  = range_difference_t<_Base>;

    _Parent* __parent_ = nullptr;
    _CCCL_NO_UNIQUE_ADDRESS conditional_t<forward_range<_Base>, iterator_t<_Base>, __empty_cache> __current_{};
    // On single-pass input this also records a pending token, even if the inner iterator
    // has already reached the end of the shared input (LWG 4673).
    bool __trailing_empty_ = false;

    // Single-pass input is shared between the outer and inner iterators.
    [[nodiscard]] _CCCL_API constexpr iterator_t<_Base>& __cur() noexcept
    {
      if constexpr (forward_range<_Base>)
      {
        return __current_;
      }
      else
      {
        return *__parent_->__current_;
      }
    }
    [[nodiscard]] _CCCL_API constexpr const iterator_t<_Base>& __cur() const noexcept
    {
      if constexpr (forward_range<_Base>)
      {
        return __current_;
      }
      else
      {
        return *__parent_->__current_;
      }
    }
    [[nodiscard]] _CCCL_API constexpr bool __at_end() const
    {
      return __cur() == ::cuda::std::ranges::end(__parent_->__base_) && !__trailing_empty_;
    }

    struct value_type : view_interface<value_type>
    {
      __outer __it_;
      _CCCL_API constexpr explicit value_type(__outer __it)
          : __it_(::cuda::std::move(__it))
      {}
      [[nodiscard]] _CCCL_API constexpr __inner<_Const> begin() const
      {
        return __inner<_Const>{__it_};
      }
      [[nodiscard]] _CCCL_API constexpr default_sentinel_t end() const noexcept
      {
        return default_sentinel;
      }
    };

    _CCCL_HIDE_FROM_ABI __outer() = default;
    _CCCL_API constexpr explicit __outer(_Parent& __parent)
        : __parent_(::cuda::std::addressof(__parent))
        , __trailing_empty_(__cur() != ::cuda::std::ranges::end(__parent_->__base_))
    {}
    _CCCL_API constexpr __outer(_Parent& __parent, iterator_t<_Base> __current)
        : __parent_(::cuda::std::addressof(__parent))
        , __current_(::cuda::std::move(__current))
    {}

    _CCCL_TEMPLATE(bool _Other = _Const)
    _CCCL_REQUIRES(_Other _CCCL_AND convertible_to<iterator_t<_View>, iterator_t<_Base>>)
    _CCCL_API constexpr __outer(__outer<!_Other> __other)
        : __parent_(__other.__parent_)
        , __current_(::cuda::std::move(__other.__current_))
        , __trailing_empty_(__other.__trailing_empty_)
    {}

    [[nodiscard]] _CCCL_API constexpr value_type operator*() const
    {
      return value_type{*this};
    }

    _CCCL_API constexpr __outer& operator++()
    {
      const auto __last = ::cuda::std::ranges::end(__parent_->__base_);
      auto& __it        = __cur();
      if (__it == __last)
      {
        __trailing_empty_ = false;
        return *this;
      }

      const auto __pat     = ::cuda::std::ranges::begin(__parent_->__pattern_);
      const auto __pat_end = ::cuda::std::ranges::end(__parent_->__pattern_);
      if (__pat == __pat_end)
      {
        ++__it;
        if constexpr (!forward_range<_Base>)
        {
          __trailing_empty_ = __it != __last;
        }
      }
      else if constexpr (__tiny_range<_Pattern>)
      {
        while (__it != __last && !::cuda::std::ranges::equal_to{}(*__it, *__pat))
        {
          ++__it;
        }
        if (__it != __last)
        {
          ++__it;
          __trailing_empty_ = !forward_range<_Base> || __it == __last;
        }
        else
        {
          __trailing_empty_ = false;
        }
      }
      else
      {
        for (; __it != __last; ++__it)
        {
          auto __cursor = __it;
          if (::cuda::std::ranges::__split_match(__cursor, __last, __pat, __pat_end))
          {
            __it              = ::cuda::std::move(__cursor);
            __trailing_empty_ = __it == __last;
            break;
          }
        }
      }
      return *this;
    }
    _CCCL_API constexpr auto operator++(int)
    {
      if constexpr (forward_range<_Base>)
      {
        auto __old = *this;
        ++*this;
        return __old;
      }
      else
      {
        ++*this;
      }
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(forward_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __outer& __x, const __outer& __y)
    {
      return __x.__current_ == __y.__current_ && __x.__trailing_empty_ == __y.__trailing_empty_;
    }
#if _CCCL_STD_VER <= 2017
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(forward_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __outer& __x, const __outer& __y)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __outer& __x, default_sentinel_t)
    {
      return __x.__at_end();
    }

#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(default_sentinel_t __y, const __outer& __x)
    {
      return __x == __y;
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __outer& __x, default_sentinel_t __y)
    {
      return !(__x == __y);
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(default_sentinel_t __y, const __outer& __x)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017
  };

  template <bool _Const>
  struct __inner : __lazy_split_category<__maybe_const<_Const, _View>, false>
  {
    using _Base            = __maybe_const<_Const, _View>;
    using iterator_concept = typename __outer<_Const>::iterator_concept;
    using value_type       = range_value_t<_Base>;
    using difference_type  = range_difference_t<_Base>;

    __outer<_Const> __it_{};
    bool __incremented_ = false;

    [[nodiscard]] _CCCL_API constexpr bool __at_end() const
    {
      const auto __last = ::cuda::std::ranges::end(__it_.__parent_->__base_);
      if (__it_.__cur() == __last)
      {
        return true;
      }
      const auto __pat     = ::cuda::std::ranges::begin(__it_.__parent_->__pattern_);
      const auto __pat_end = ::cuda::std::ranges::end(__it_.__parent_->__pattern_);
      if (__pat == __pat_end)
      {
        return __incremented_;
      }
      if constexpr (__tiny_range<_Pattern>)
      {
        return ::cuda::std::ranges::equal_to{}(*__it_.__cur(), *__pat);
      }
      else
      {
        auto __cursor = __it_.__cur();
        return ::cuda::std::ranges::__split_match(__cursor, __last, __pat, __pat_end);
      }
    }

    _CCCL_HIDE_FROM_ABI __inner() = default;
    _CCCL_API constexpr explicit __inner(__outer<_Const> __it)
        : __it_(::cuda::std::move(__it))
    {}

    [[nodiscard]] _CCCL_API constexpr const iterator_t<_Base>& base() const& noexcept
    {
      return __it_.__cur();
    }

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(forward_range<_View2>)
    [[nodiscard]] _CCCL_API constexpr iterator_t<_Base>
    base() && noexcept(is_nothrow_move_constructible_v<iterator_t<_Base>>)
    {
      return ::cuda::std::move(__it_.__cur());
    }

    [[nodiscard]] _CCCL_API constexpr range_reference_t<_Base> operator*() const noexcept(noexcept(*__it_.__cur()))
    {
      return *__it_.__cur();
    }

    _CCCL_API constexpr __inner& operator++()
    {
      __incremented_ = true;
      if constexpr (!forward_range<_Base>)
      {
        if constexpr (_Pattern::size() == 0)
        {
          return *this;
        }
      }
      ++__it_.__cur();
      return *this;
    }
    _CCCL_API constexpr auto operator++(int)
    {
      if constexpr (forward_range<_Base>)
      {
        auto __old = *this;
        ++*this;
        return __old;
      }
      else
      {
        ++*this;
      }
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(forward_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __inner& __x, const __inner& __y)
    {
      return __x.__it_.__cur() == __y.__it_.__cur();
    }
#if _CCCL_STD_VER <= 2017
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(forward_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __inner& __x, const __inner& __y)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __inner& __x, default_sentinel_t)
    {
      return __x.__at_end();
    }

#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(default_sentinel_t __y, const __inner& __x)
    {
      return __x == __y;
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __inner& __x, default_sentinel_t __y)
    {
      return !(__x == __y);
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(default_sentinel_t __y, const __inner& __x)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017

    [[nodiscard]] _CCCL_API friend constexpr range_rvalue_reference_t<_Base>
    iter_move(const __inner& __it) noexcept(noexcept(::cuda::std::ranges::iter_move(__it.__it_.__cur())))
    {
      return ::cuda::std::ranges::iter_move(__it.__it_.__cur());
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(indirectly_swappable<iterator_t<_Base2>>)
    _CCCL_API friend constexpr void iter_swap(const __inner& __x, const __inner& __y) noexcept(
      noexcept(::cuda::std::ranges::iter_swap(__x.__it_.__cur(), __y.__it_.__cur())))
    {
      ::cuda::std::ranges::iter_swap(__x.__it_.__cur(), __y.__it_.__cur());
    }
  };
  _CCCL_TEMPLATE(class _View2 = _View, class _Pattern2 = _Pattern)
  _CCCL_REQUIRES(default_initializable<_View2> _CCCL_AND default_initializable<_Pattern2>)
  _CCCL_API constexpr lazy_split_view() noexcept(is_nothrow_default_constructible_v<_View2>
                                                 && is_nothrow_default_constructible_v<_Pattern2>)
  {}

  _CCCL_API constexpr explicit lazy_split_view(_View __base, _Pattern __pattern) noexcept(
    is_nothrow_move_constructible_v<_View> && is_nothrow_move_constructible_v<_Pattern>)
      : __base_(::cuda::std::move(__base))
      , __pattern_(::cuda::std::move(__pattern))
  {}

  _CCCL_TEMPLATE(class _Range)
  _CCCL_REQUIRES(input_range<_Range> _CCCL_AND constructible_from<_View, views::all_t<_Range>> _CCCL_AND
                   constructible_from<_Pattern, single_view<range_value_t<_Range>>>)
  _CCCL_API constexpr explicit lazy_split_view(_Range&& __range, range_value_t<_Range> __element)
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

  [[nodiscard]] _CCCL_API constexpr auto begin()
  {
    if constexpr (forward_range<_View>)
    {
      return __outer<__simple>{*this, ::cuda::std::ranges::begin(__base_)};
    }
    else
    {
      __current_.__reset();
      __current_.__emplace(::cuda::std::ranges::begin(__base_));
      return __outer<false>{*this};
    }
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(forward_range<_View2> _CCCL_AND forward_range<const _View2> _CCCL_AND forward_range<const _Pattern>)
  [[nodiscard]] _CCCL_API constexpr __outer<true> begin() const
  {
    return __outer<true>{*this, ::cuda::std::ranges::begin(__base_)};
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(forward_range<_View2> _CCCL_AND common_range<_View2>)
  [[nodiscard]] _CCCL_API constexpr __outer<__simple> end()
  {
    return __outer<__simple>{*this, ::cuda::std::ranges::end(__base_)};
  }

  [[nodiscard]] _CCCL_API constexpr auto end() const
  {
    if constexpr (forward_range<_View> && forward_range<const _View> && common_range<const _View>
                  && forward_range<const _Pattern>)
    {
      return __outer<true>{*this, ::cuda::std::ranges::end(__base_)};
    }
    else
    {
      return default_sentinel;
    }
  }
};

template <class _Range, class _Pattern>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES lazy_split_view(_Range&&, _Pattern&&)
  -> lazy_split_view<views::all_t<_Range>, views::all_t<_Pattern>>;

template <class _Range>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES lazy_split_view(_Range&&, range_value_t<_Range>)
  -> lazy_split_view<views::all_t<_Range>, single_view<range_value_t<_Range>>>;

_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(lazy_split_view)

template <class _View, class _Pattern>
inline constexpr size_t __static_size_v<lazy_split_view<_View, _Pattern>> =
  __static_size_v<_View> == 0 ? 0 : dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS

_CCCL_BEGIN_NAMESPACE_CPO(__lazy_split)
struct __fn
{
  template <class _Range, class _Pattern>
  [[nodiscard]] _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Pattern&& __pattern)
    -> decltype(lazy_split_view{::cuda::std::forward<_Range>(__range), ::cuda::std::forward<_Pattern>(__pattern)})
  {
    return lazy_split_view{::cuda::std::forward<_Range>(__range), ::cuda::std::forward<_Pattern>(__pattern)};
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
//! @brief Split on a delimiter while reading the input on demand.
_CCCL_GLOBAL_CONSTANT auto lazy_split = __lazy_split::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_LAZY_SPLIT_VIEW_H
