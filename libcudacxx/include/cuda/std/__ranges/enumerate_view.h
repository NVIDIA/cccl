// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//
#ifndef _CUDA_STD___RANGES_ENUMERATE_VIEW_H
#define _CUDA_STD___RANGES_ENUMERATE_VIEW_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#  include <cuda/std/__compare/ordering.h>
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/constructible.h>
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__iterator/iter_move.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/enable_borrowed_range.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__type_traits/maybe_const.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

// [range.enumerate.view]

template <class _Range>
_CCCL_CONCEPT __range_with_movable_references = _CCCL_REQUIRES_EXPR((_Range))(
  requires(input_range<_Range>),
  requires(move_constructible<range_reference_t<_Range>>),
  requires(move_constructible<range_rvalue_reference_t<_Range>>));

// LWG 4116: only a forward iterator can support `*it++`, so only it is a C++17 iterator.
template <class _Base, class = void>
struct __enumerate_view_iterator_category_base
{};

template <class _Base>
struct __enumerate_view_iterator_category_base<_Base, enable_if_t<forward_range<_Base>>>
{
  using iterator_category = input_iterator_tag;
};

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

#if _CCCL_HAS_CONCEPTS()
template <view _View>
  requires __range_with_movable_references<_View>
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View, enable_if_t<view<_View>, int> = 0, enable_if_t<__range_with_movable_references<_View>, int> = 0>
#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^
class enumerate_view : public view_interface<enumerate_view<_View>>
{
  _CCCL_NO_UNIQUE_ADDRESS _View __base_ = _View();

public:
  template <bool>
  class __sentinel;

  // [range.enumerate.iterator]
  template <bool _Const>
  class __iterator : public __enumerate_view_iterator_category_base<__maybe_const<_Const, _View>>
  {
    using _Base _CCCL_NODEBUG = __maybe_const<_Const, _View>;

    template <bool>
    friend class __iterator;

    friend class enumerate_view;

  public:
    using iterator_concept =
      conditional_t<random_access_range<_Base>,
                    random_access_iterator_tag,
                    conditional_t<bidirectional_range<_Base>,
                                  bidirectional_iterator_tag,
                                  conditional_t<forward_range<_Base>, forward_iterator_tag, input_iterator_tag>>>;
    using difference_type = range_difference_t<_Base>;
    using value_type      = tuple<difference_type, range_value_t<_Base>>;

  private:
    using __reference_type _CCCL_NODEBUG = tuple<difference_type, range_reference_t<_Base>>;

    difference_type __pos_ = 0;

    _CCCL_API constexpr explicit __iterator(iterator_t<_Base> __current, difference_type __pos)
        : __pos_(__pos)
        , __current_(::cuda::std::move(__current))
    {}

  public:
    // Non-member friend operators of __sentinel require access.
    // NOLINTNEXTLINE(cppcoreguidelines-non-private-member-variables-in-classes)
    iterator_t<_Base> __current_ = iterator_t<_Base>();

#if _CCCL_HAS_CONCEPTS()
    _CCCL_HIDE_FROM_ABI __iterator()
      requires default_initializable<iterator_t<_Base>>
    = default;
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(default_initializable<iterator_t<_Base2>>)
    _CCCL_API constexpr __iterator() noexcept(is_nothrow_default_constructible_v<iterator_t<_Base2>>) {}
#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^

    // Note: `__i` should always be `__iterator<false>`, but directly using
    // `__iterator<false>` is ill-formed when `_Const` is false
    // (see http://wg21.link/class.copy.ctor#5).
    _CCCL_TEMPLATE(bool _OtherConst = _Const)
    _CCCL_REQUIRES(_OtherConst _CCCL_AND convertible_to<iterator_t<_View>, iterator_t<_Base>>)
    _CCCL_API constexpr __iterator(__iterator<!_OtherConst> __i)
        : __pos_(__i.__pos_)
        , __current_(::cuda::std::move(__i.__current_))
    {}

    [[nodiscard]] _CCCL_API constexpr const iterator_t<_Base>& base() const& noexcept
    {
      return __current_;
    }

    [[nodiscard]] _CCCL_API constexpr iterator_t<_Base> base() &&
    {
      return ::cuda::std::move(__current_);
    }

    [[nodiscard]] _CCCL_API constexpr difference_type index() const noexcept
    {
      return __pos_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API constexpr auto operator*() const
    {
      return __reference_type(__pos_, *__current_);
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_API constexpr __iterator& operator++()
    {
      ++__current_;
      ++__pos_;
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES((!forward_range<_Base2>) )
    _CCCL_API constexpr void operator++(int)
    {
      ++*this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(forward_range<_Base2>)
    _CCCL_API constexpr __iterator operator++(int)
    {
      auto __tmp = *this;
      ++*this;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(bidirectional_range<_Base2>)
    _CCCL_API constexpr __iterator& operator--()
    {
      --__current_;
      --__pos_;
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(bidirectional_range<_Base2>)
    _CCCL_API constexpr __iterator operator--(int)
    {
      auto __tmp = *this;
      --*this;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    _CCCL_API constexpr __iterator& operator+=(difference_type __n)
    {
      __current_ += __n;
      __pos_ += __n;
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    _CCCL_API constexpr __iterator& operator-=(difference_type __n)
    {
      __current_ -= __n;
      __pos_ -= __n;
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API constexpr auto operator[](difference_type __n) const
    {
      return __reference_type(__pos_ + __n, __current_[__n]);
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, const __iterator& __y) noexcept
    {
      return __x.__pos_ == __y.__pos_;
    }
#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, const __iterator& __y) noexcept
    {
      return __x.__pos_ != __y.__pos_;
    }
#endif // _CCCL_STD_VER <= 2017

    [[nodiscard]] _CCCL_API friend constexpr bool operator<(const __iterator& __x, const __iterator& __y) noexcept
    {
      return __x.__pos_ < __y.__pos_;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator>(const __iterator& __x, const __iterator& __y) noexcept
    {
      return __x.__pos_ > __y.__pos_;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator<=(const __iterator& __x, const __iterator& __y) noexcept
    {
      return __x.__pos_ <= __y.__pos_;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator>=(const __iterator& __x, const __iterator& __y) noexcept
    {
      return __x.__pos_ >= __y.__pos_;
    }

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
    [[nodiscard]] _CCCL_API friend constexpr strong_ordering
    operator<=>(const __iterator& __x, const __iterator& __y) noexcept
    {
      return __x.__pos_ <=> __y.__pos_;
    }
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator+(const __iterator& __i, difference_type __n)
      _CCCL_TRAILING_REQUIRES(__iterator)(random_access_range<_Base2>)
    {
      auto __tmp = __i;
      __tmp += __n;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator+(difference_type __n, const __iterator& __i)
      _CCCL_TRAILING_REQUIRES(__iterator)(random_access_range<_Base2>)
    {
      return __i + __n;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(const __iterator& __i, difference_type __n)
      _CCCL_TRAILING_REQUIRES(__iterator)(random_access_range<_Base2>)
    {
      auto __tmp = __i;
      __tmp -= __n;
      return __tmp;
    }

    [[nodiscard]] _CCCL_API friend constexpr difference_type
    operator-(const __iterator& __x, const __iterator& __y) noexcept
    {
      return __x.__pos_ - __y.__pos_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API friend constexpr auto iter_move(const __iterator& __i) noexcept(
      noexcept(::cuda::std::ranges::iter_move(__i.__current_))
      && is_nothrow_move_constructible_v<range_rvalue_reference_t<_Base>>)
    {
      return tuple<difference_type, range_rvalue_reference_t<_Base>>(
        __i.__pos_, ::cuda::std::ranges::iter_move(__i.__current_));
    }
  };

  // [range.enumerate.sentinel]
  template <bool _Const>
  class __sentinel
  {
    using _Base _CCCL_NODEBUG = __maybe_const<_Const, _View>;

    sentinel_t<_Base> __end_ = sentinel_t<_Base>();

    template <bool>
    friend class __sentinel;

    friend class enumerate_view;

    _CCCL_API constexpr explicit __sentinel(sentinel_t<_Base> __end)
        : __end_(::cuda::std::move(__end))
    {}

  public:
    _CCCL_HIDE_FROM_ABI __sentinel() = default;

    // Note: `__i` should always be `__sentinel<false>`, but directly using
    // `__sentinel<false>` is ill-formed when `_Const` is false
    // (see http://wg21.link/class.copy.ctor#5).
    _CCCL_TEMPLATE(bool _OtherConst = _Const)
    _CCCL_REQUIRES(_OtherConst _CCCL_AND convertible_to<sentinel_t<_View>, sentinel_t<_Base>>)
    _CCCL_API constexpr __sentinel(__sentinel<!_OtherConst> __other)
        : __end_(::cuda::std::move(__other.__end_))
    {}

    [[nodiscard]] _CCCL_API constexpr sentinel_t<_Base> base() const
    {
      return __end_;
    }

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator==(const __iterator<_OtherConst>& __x, const __sentinel& __y)
      _CCCL_TRAILING_REQUIRES(bool)(sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __x.__current_ == __y.__end_;
    }
#if _CCCL_STD_VER <= 2017
    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator==(const __sentinel& __x, const __iterator<_OtherConst>& __y)
      _CCCL_TRAILING_REQUIRES(bool)(sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __y.__current_ == __x.__end_;
    }

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator!=(const __iterator<_OtherConst>& __x, const __sentinel& __y)
      _CCCL_TRAILING_REQUIRES(bool)(sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return !(__x.__current_ == __y.__end_);
    }

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator!=(const __sentinel& __x, const __iterator<_OtherConst>& __y)
      _CCCL_TRAILING_REQUIRES(bool)(sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return !(__y.__current_ == __x.__end_);
    }
#endif // _CCCL_STD_VER <= 2017

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(const __iterator<_OtherConst>& __x, const __sentinel& __y)
      _CCCL_TRAILING_REQUIRES(range_difference_t<__maybe_const<_OtherConst, _View>>)(
        sized_sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __x.__current_ - __y.__end_;
    }

    template <bool _OtherConst>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(const __sentinel& __x, const __iterator<_OtherConst>& __y)
      _CCCL_TRAILING_REQUIRES(range_difference_t<__maybe_const<_OtherConst, _View>>)(
        sized_sentinel_for<sentinel_t<_Base>, iterator_t<__maybe_const<_OtherConst, _View>>>)
    {
      return __x.__end_ - __y.__current_;
    }
  };

#if _CCCL_HAS_CONCEPTS()
  _CCCL_HIDE_FROM_ABI enumerate_view()
    requires default_initializable<_View>
  = default;
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(default_initializable<_View2>)
  _CCCL_API constexpr enumerate_view() noexcept(is_nothrow_default_constructible_v<_View2>) {}
#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^

  _CCCL_API constexpr explicit enumerate_view(_View __base)
      : view_interface<enumerate_view<_View>>()
      , __base_(::cuda::std::move(__base))
  {}

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES((!__simple_view<_View2>) )
  [[nodiscard]] _CCCL_API constexpr auto begin()
  {
    return __iterator<false>(::cuda::std::ranges::begin(__base_), 0);
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(__range_with_movable_references<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto begin() const
  {
    return __iterator<true>(::cuda::std::ranges::begin(__base_), 0);
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES((!__simple_view<_View2>) )
  [[nodiscard]] _CCCL_API constexpr auto end()
  {
    if constexpr (forward_range<_View> && common_range<_View> && sized_range<_View>)
    {
      return __iterator<false>(::cuda::std::ranges::end(__base_), ::cuda::std::ranges::distance(__base_));
    }
    else
    {
      return __sentinel<false>(::cuda::std::ranges::end(__base_));
    }
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(__range_with_movable_references<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto end() const
  {
    if constexpr (forward_range<const _View> && common_range<const _View> && sized_range<const _View>)
    {
      return __iterator<true>(::cuda::std::ranges::end(__base_), ::cuda::std::ranges::distance(__base_));
    }
    else
    {
      return __sentinel<true>(::cuda::std::ranges::end(__base_));
    }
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

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(copy_constructible<_View2>)
  [[nodiscard]] _CCCL_API constexpr _View base() const&
  {
    return __base_;
  }

  [[nodiscard]] _CCCL_API constexpr _View base() &&
  {
    return ::cuda::std::move(__base_);
  }
};

template <class _Range>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES enumerate_view(_Range&&) -> enumerate_view<::cuda::std::ranges::views::all_t<_Range>>;

_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(enumerate_view)

template <class _View>
inline constexpr bool enable_borrowed_range<enumerate_view<_View>> = enable_borrowed_range<_View>;

// This view preserves the size of its underlying range.
template <class _View>
inline constexpr size_t __static_size_v<enumerate_view<_View>> = __static_size_v<_View>;

template <class _View>
inline constexpr size_t __static_size_v<const enumerate_view<_View>> =
  (range<const enumerate_view<_View>>) ? __static_size_v<const _View> : dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS

// [range.enumerate.overview]

_CCCL_BEGIN_NAMESPACE_CPO(__enumerate)
struct __fn : __range_adaptor_closure<__fn>
{
  template <class _Range>
  [[nodiscard]] _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_Range&& __range) noexcept(
    noexcept(enumerate_view<all_t<_Range>>(::cuda::std::forward<_Range>(__range))))
    -> decltype(enumerate_view<all_t<_Range>>(::cuda::std::forward<_Range>(__range)))
  {
    return enumerate_view<all_t<_Range>>(::cuda::std::forward<_Range>(__range));
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
_CCCL_GLOBAL_CONSTANT auto enumerate = __enumerate::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_ENUMERATE_VIEW_H
