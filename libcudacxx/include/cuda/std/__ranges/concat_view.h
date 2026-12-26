//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_CONCAT_VIEW_H
#define _CUDA_STD___RANGES_CONCAT_VIEW_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#  include <cuda/std/__compare/three_way_comparable.h>
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#include <cuda/std/__concepts/common_reference_with.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__concepts/derived_from.h>
#include <cuda/std/__concepts/equality_comparable.h>
#include <cuda/std/__concepts/swappable.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__fwd/variant.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/default_sentinel.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__iterator/incrementable_traits.h>
#include <cuda/std/__iterator/iter_move.h>
#include <cuda/std/__iterator/iter_swap.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__tuple_dir/tuple_element.h>
#include <cuda/std/__type_traits/common_reference.h>
#include <cuda/std/__type_traits/common_type.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_nothrow_convertible.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/__type_traits/maybe_const.h>
#include <cuda/std/__type_traits/void_t.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/in_place.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/__variant/comparison.h>
#include <cuda/std/__variant/get.h>
#include <cuda/std/__variant/variant.h>
#include <cuda/std/__variant/visit.h>
#include <cuda/std/cstddef>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class _Iter>
using __concat_const_ref = decltype(*::cuda::std::declval<const _Iter&>());

template <class _Iter>
using __concat_const_rref = decltype(::cuda::std::ranges::iter_move(::cuda::std::declval<const _Iter&>()));

template <class _Pack, class = void>
struct __concat_traits
{
  static constexpr bool __valid = false;
};

template <class... _Ranges>
struct __concat_traits<tuple<_Ranges...>,
                       void_t<__concat_const_ref<iterator_t<_Ranges>>...,
                              __concat_const_rref<iterator_t<_Ranges>>...,
                              common_reference_t<range_reference_t<_Ranges>...>,
                              common_reference_t<range_rvalue_reference_t<_Ranges>...>,
                              common_type_t<range_value_t<_Ranges>...>>>
{
  using _Ref   = common_reference_t<range_reference_t<_Ranges>...>;
  using _RRef  = common_reference_t<range_rvalue_reference_t<_Ranges>...>;
  using _Value = common_type_t<range_value_t<_Ranges>...>;

  static constexpr bool __valid =
    (range<_Ranges> && ...) && common_reference_with<_Ref&&, _Value&> && common_reference_with<_Ref&&, _RRef&&>
    && common_reference_with<_RRef&&, const _Value&>
    && (convertible_to<__concat_const_ref<iterator_t<_Ranges>>, _Ref> && ...)
    && (convertible_to<__concat_const_rref<iterator_t<_Ranges>>, _RRef> && ...);

  // To step backwards at a boundary we need the previous end as an iterator.
  template <size_t... _Idx>
  [[nodiscard]] _CCCL_API static constexpr bool __common_prefix(index_sequence<_Idx...>) noexcept
  {
    return (common_range<tuple_element_t<_Idx, tuple<_Ranges...>>> && ...);
  }

  static constexpr bool __all_forward = (forward_range<_Ranges> && ...);
  static constexpr bool __all_random  = (random_access_range<_Ranges> && ...);
  static constexpr bool __bidi =
    (bidirectional_range<_Ranges> && ...) && __common_prefix(make_index_sequence<sizeof...(_Ranges) - 1>{});
  static constexpr bool __random = __all_random && __bidi;
  static constexpr bool __common_end =
    __all_forward && common_range<tuple_element_t<sizeof...(_Ranges) - 1, tuple<_Ranges...>>>;
  static constexpr bool __equality  = (equality_comparable<iterator_t<_Ranges>> && ...);
  static constexpr bool __swappable = swappable_with<_Ref, _Ref> && (indirectly_swappable<iterator_t<_Ranges>> && ...);
  static constexpr bool __nothrow_move =
    ((noexcept(::cuda::std::ranges::iter_move(::cuda::std::declval<const iterator_t<_Ranges>&>()))
      && is_nothrow_convertible_v<range_rvalue_reference_t<_Ranges>, _RRef>)
     && ...);

  template <class _First, class... _Rest>
  [[nodiscard]] _CCCL_API static constexpr bool __sized_end_impl(tuple<_First, _Rest...>*) noexcept
  {
    return (sized_sentinel_for<sentinel_t<_Ranges>, iterator_t<_Ranges>> && ...) && (sized_range<_Rest> && ...);
  }
  static constexpr bool __sized_end = __sized_end_impl(static_cast<tuple<_Ranges...>*>(nullptr));
};

template <class _Pack, bool = __concat_traits<_Pack>::__all_forward>
struct __concat_category
{};

template <class... _Ranges>
struct __concat_category<tuple<_Ranges...>, true>
{
  using _Traits = __concat_traits<tuple<_Ranges...>>;
  template <class _Tag>
  static constexpr bool __all_derived =
    (derived_from<typename iterator_traits<iterator_t<_Ranges>>::iterator_category, _Tag> && ...);

  using iterator_category = conditional_t<
    !is_reference_v<typename _Traits::_Ref>,
    input_iterator_tag,
    conditional_t<
      _Traits::__random && __all_derived<random_access_iterator_tag>,
      random_access_iterator_tag,
      conditional_t<_Traits::__bidi && __all_derived<bidirectional_iterator_tag>,
                    bidirectional_iterator_tag,
                    conditional_t<__all_derived<forward_iterator_tag>, forward_iterator_tag, input_iterator_tag>>>>;
};

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

#if _CCCL_HAS_CONCEPTS()
template <input_range... _Views>
  requires(view<_Views> && ...) && (sizeof...(_Views) > 0) && __concat_traits<tuple<_Views...>>::__valid
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class... _Views>
#endif // !_CCCL_HAS_CONCEPTS()
//! @brief Traverse a sequence of ranges as a single range.
class concat_view : public view_interface<concat_view<_Views...>>
{
#if !_CCCL_HAS_CONCEPTS()
  static_assert((view<_Views> && ...) && (input_range<_Views> && ...) && __concat_traits<tuple<_Views...>>::__valid,
                "concat_view requires compatible input views");
#endif // !_CCCL_HAS_CONCEPTS()
  tuple<_Views...> __views_;
  static constexpr size_t __last = sizeof...(_Views) - 1;
  static constexpr bool __simple = (__simple_view<_Views> && ...);

  template <class _Tuple, size_t... _Idx>
  [[nodiscard]] _CCCL_API static constexpr auto __size(_Tuple& __views, index_sequence<_Idx...>)
  {
    using _Size =
      make_unsigned_t<common_type_t<decltype(::cuda::std::ranges::size(::cuda::std::get<_Idx>(__views)))...>>;
    return (static_cast<_Size>(::cuda::std::ranges::size(::cuda::std::get<_Idx>(__views))) + ...);
  }

public:
  template <bool _Const>
  class __iterator : public __concat_category<tuple<__maybe_const<_Const, _Views>...>>
  {
    using _Parent      = __maybe_const<_Const, concat_view>;
    using _Traits      = __concat_traits<tuple<__maybe_const<_Const, _Views>...>>;
    using _Storage     = variant<iterator_t<__maybe_const<_Const, _Views>>...>;
    using _Ref         = typename _Traits::_Ref;
    using _RRef        = typename _Traits::_RRef;
    _Parent* __parent_ = nullptr;
    _Storage __it_;
    template <bool>
    friend class __iterator;
    friend class concat_view;

  public:
    using value_type      = typename _Traits::_Value;
    using difference_type = common_type_t<range_difference_t<__maybe_const<_Const, _Views>>...>;
    using iterator_concept =
      conditional_t<_Traits::__random,
                    random_access_iterator_tag,
                    conditional_t<_Traits::__bidi,
                                  bidirectional_iterator_tag,
                                  conditional_t<_Traits::__all_forward, forward_iterator_tag, input_iterator_tag>>>;

  private:
    template <size_t _Idx>
    [[nodiscard]] _CCCL_API constexpr auto& __view() const noexcept
    {
      return ::cuda::std::get<_Idx>(__parent_->__views_);
    }

    template <size_t _Idx = 0, class _Other>
    [[nodiscard]] _CCCL_API static constexpr _Storage __convert(_Other& __other)
    {
      if constexpr (_Idx < __last)
      {
        if (__other.index() != _Idx)
        {
          return __convert<_Idx + 1>(__other);
        }
      }
      return _Storage{in_place_index<_Idx>, ::cuda::std::get<_Idx>(::cuda::std::move(__other))};
    }

    template <size_t _Idx>
    _CCCL_API constexpr void __satisfy()
    {
      if constexpr (_Idx < __last)
      {
        if (::cuda::std::get<_Idx>(__it_) == ::cuda::std::ranges::end(__view<_Idx>()))
        {
          __it_ = _Storage{in_place_index<_Idx + 1>, ::cuda::std::ranges::begin(__view<_Idx + 1>())};
          __satisfy<_Idx + 1>();
        }
      }
    }

    template <size_t _Idx = 0>
    _CCCL_API constexpr void __increment()
    {
      if constexpr (_Idx < __last)
      {
        if (__it_.index() != _Idx)
        {
          return __increment<_Idx + 1>();
        }
      }
      ++::cuda::std::get<_Idx>(__it_);
      __satisfy<_Idx>();
    }

    template <size_t _Idx = __last>
    _CCCL_API constexpr void __decrement()
    {
      if constexpr (_Idx > 0)
      {
        if (__it_.index() != _Idx)
        {
          return __decrement<_Idx - 1>();
        }
        if (::cuda::std::get<_Idx>(__it_) == ::cuda::std::ranges::begin(__view<_Idx>()))
        {
          __it_ = _Storage{in_place_index<_Idx - 1>, ::cuda::std::ranges::end(__view<_Idx - 1>())};
          return __decrement<_Idx - 1>();
        }
      }
      --::cuda::std::get<_Idx>(__it_);
    }

    template <size_t _Idx, bool _Forward>
    _CCCL_API constexpr void __advance(difference_type __n)
    {
      if constexpr (_Forward && _Idx < __last)
      {
        if (__it_.index() != _Idx)
        {
          return __advance<_Idx + 1, true>(__n);
        }
        const difference_type __remaining = ::cuda::std::ranges::end(__view<_Idx>()) - ::cuda::std::get<_Idx>(__it_);
        if (__n >= __remaining)
        {
          __it_ = _Storage{in_place_index<_Idx + 1>, ::cuda::std::ranges::begin(__view<_Idx + 1>())};
          return __advance<_Idx + 1, true>(__n - __remaining);
        }
      }
      else if constexpr (!_Forward && _Idx > 0)
      {
        if (__it_.index() != _Idx)
        {
          return __advance<_Idx - 1, false>(__n);
        }
        const difference_type __offset = ::cuda::std::get<_Idx>(__it_) - ::cuda::std::ranges::begin(__view<_Idx>());
        if (__n < -__offset)
        {
          __it_ = _Storage{in_place_index<_Idx - 1>, ::cuda::std::ranges::end(__view<_Idx - 1>())};
          return __advance<_Idx - 1, false>(__n + __offset);
        }
      }
      auto& __it = ::cuda::std::get<_Idx>(__it_);
      __it += static_cast<iter_difference_t<variant_alternative_t<_Idx, _Storage>>>(__n);
    }

    // Sum only the parts between the two positions. The last sentinel may be unsized.
    template <size_t _Idx = 0>
    [[nodiscard]] _CCCL_API constexpr difference_type __distance_to(const __iterator& __other) const
    {
      if (__other.__it_.index() == _Idx)
      {
        const auto& __end = ::cuda::std::get<_Idx>(__other.__it_);
        return __it_.index() == _Idx
               ? __end - ::cuda::std::get<_Idx>(__it_)
               : __end - ::cuda::std::ranges::begin(__view<_Idx>());
      }
      if constexpr (_Idx < __last)
      {
        difference_type __count = 0;
        if (__it_.index() == _Idx)
        {
          __count = ::cuda::std::ranges::end(__view<_Idx>()) - ::cuda::std::get<_Idx>(__it_);
        }
        else if (__it_.index() < _Idx)
        {
          __count = ::cuda::std::ranges::distance(__view<_Idx>());
        }
        return __count + __distance_to<_Idx + 1>(__other);
      }
      return 0;
    }

    template <size_t _Idx = 0>
    [[nodiscard]] _CCCL_API constexpr difference_type __remaining() const
    {
      difference_type __count = 0;
      if (__it_.index() == _Idx)
      {
        __count = ::cuda::std::ranges::end(__view<_Idx>()) - ::cuda::std::get<_Idx>(__it_);
      }
      else if constexpr (_Idx > 0)
      {
        if (__it_.index() < _Idx)
        {
          __count = ::cuda::std::ranges::distance(__view<_Idx>());
        }
      }
      if constexpr (_Idx < __last)
      {
        __count += __remaining<_Idx + 1>();
      }
      return __count;
    }

    struct __deref
    {
      template <class _Iter>
      [[nodiscard]] _CCCL_API constexpr _Ref operator()(const _Iter& __it) const
      {
        return *__it;
      }
    };
    struct __move
    {
      template <class _Iter>
      [[nodiscard]] _CCCL_API constexpr _RRef operator()(const _Iter& __it) const
      {
        return ::cuda::std::ranges::iter_move(__it);
      }
    };
    struct __swap
    {
      const __iterator& __x_;
      const __iterator& __y_;
      template <class _Iter, class _Other>
      _CCCL_API constexpr void operator()(const _Iter& __it, const _Other& __other) const
      {
        if constexpr (is_same_v<_Iter, _Other>)
        {
          ::cuda::std::ranges::iter_swap(__it, __other);
        }
        else
        {
          ::cuda::std::ranges::swap(*__x_, *__y_);
        }
      }
    };

    template <size_t _Idx, class _Iter>
    _CCCL_API constexpr explicit __iterator(_Parent* __parent, in_place_index_t<_Idx>, _Iter&& __it)
        : __parent_(__parent)
        , __it_(in_place_index<_Idx>, ::cuda::std::forward<_Iter>(__it))
    {}

  public:
    _CCCL_HIDE_FROM_ABI __iterator() = default;

    _CCCL_TEMPLATE(bool _Other = _Const)
    _CCCL_REQUIRES(_Other _CCCL_AND(convertible_to<iterator_t<_Views>, iterator_t<__maybe_const<_Other, _Views>>>&&...))
    _CCCL_API constexpr __iterator(__iterator<!_Other> __other)
        : __parent_(__other.__parent_)
        , __it_(__convert(__other.__it_))
    {}

    [[nodiscard]] _CCCL_API constexpr _Ref operator*() const
    {
      return ::cuda::std::visit(__deref{}, __it_);
    }
    _CCCL_API constexpr __iterator& operator++()
    {
      __increment();
      return *this;
    }
    _CCCL_API constexpr auto operator++(int)
    {
      if constexpr (_Traits::__all_forward)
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
    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__bidi)
    _CCCL_API constexpr __iterator& operator--()
    {
      __decrement();
      return *this;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__bidi)
    _CCCL_API constexpr __iterator operator--(int)
    {
      auto __old = *this;
      --*this;
      return __old;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__random)
    _CCCL_API constexpr __iterator& operator+=(difference_type __n)
    {
      if (__n > 0)
      {
        __advance<0, true>(__n);
      }
      else if (__n < 0)
      {
        __advance<__last, false>(__n);
      }
      return *this;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__random)
    _CCCL_API constexpr __iterator& operator-=(difference_type __n)
    {
      return *this += -__n;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__random)
    [[nodiscard]] _CCCL_API constexpr _Ref operator[](difference_type __n) const
    {
      return *(*this + __n);
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__equality)
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, const __iterator& __y)
    {
      return __x.__it_ == __y.__it_;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __it, default_sentinel_t)
    {
      return __it.__it_.index() == __last
          && ::cuda::std::get<__last>(__it.__it_) == ::cuda::std::ranges::end(__it.template __view<__last>());
    }

#if _CCCL_STD_VER <= 2017
    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__equality)
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, const __iterator& __y)
    {
      return !(__x == __y);
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(default_sentinel_t __s, const __iterator& __it)
    {
      return __it == __s;
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(default_sentinel_t __s, const __iterator& __it)
    {
      return !(__it == __s);
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __it, default_sentinel_t __s)
    {
      return !(__it == __s);
    }
#endif // _CCCL_STD_VER <= 2017
    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__all_random)
    [[nodiscard]] _CCCL_API friend constexpr bool operator<(const __iterator& __x, const __iterator& __y)
    {
      return __x.__it_ < __y.__it_;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__all_random)
    [[nodiscard]] _CCCL_API friend constexpr bool operator>(const __iterator& __x, const __iterator& __y)
    {
      return __x.__it_ > __y.__it_;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__all_random)
    [[nodiscard]] _CCCL_API friend constexpr bool operator<=(const __iterator& __x, const __iterator& __y)
    {
      return __x.__it_ <= __y.__it_;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__all_random)
    [[nodiscard]] _CCCL_API friend constexpr bool operator>=(const __iterator& __x, const __iterator& __y)
    {
      return __x.__it_ >= __y.__it_;
    }

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
    [[nodiscard]] _CCCL_API friend constexpr auto operator<=>(const __iterator& __x, const __iterator& __y)
      requires(_Traits::__all_random && (three_way_comparable<iterator_t<__maybe_const<_Const, _Views>>> && ...))
    {
      return __x.__it_ <=> __y.__it_;
    }
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__random)
    [[nodiscard]] _CCCL_API friend constexpr __iterator operator+(__iterator __it, difference_type __n)
    {
      __it += __n;
      return __it;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__random)
    [[nodiscard]] _CCCL_API friend constexpr __iterator operator+(difference_type __n, __iterator __it)
    {
      __it += __n;
      return __it;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__random)
    [[nodiscard]] _CCCL_API friend constexpr __iterator operator-(__iterator __it, difference_type __n)
    {
      __it -= __n;
      return __it;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__random)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(const __iterator& __x, const __iterator& __y)
    {
      return __x.__it_.index() < __y.__it_.index() ? -__x.__distance_to(__y) : __y.__distance_to(__x);
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__sized_end)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(const __iterator& __it, default_sentinel_t)
    {
      return -__it.__remaining();
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__sized_end)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(default_sentinel_t, const __iterator& __it)
    {
      return __it.__remaining();
    }

    [[nodiscard]] _CCCL_API friend constexpr _RRef iter_move(const __iterator& __it) noexcept(_Traits::__nothrow_move)
    {
      return ::cuda::std::visit(__move{}, __it.__it_);
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__swappable)
    _CCCL_API friend constexpr void iter_swap(const __iterator& __x, const __iterator& __y) noexcept(
      noexcept(::cuda::std::ranges::swap(*__x, *__y))
      && (__noexcept_swappable<const iterator_t<__maybe_const<_Const, _Views>>> && ...))
    {
      ::cuda::std::visit(__swap{__x, __y}, __x.__it_, __y.__it_);
    }
  };

  _CCCL_HIDE_FROM_ABI concat_view() = default;
  _CCCL_API constexpr explicit concat_view(_Views... __views)
      : __views_(::cuda::std::move(__views)...)
  {}

  _CCCL_TEMPLATE(bool _Simple = __simple)
  _CCCL_REQUIRES((!_Simple))
  [[nodiscard]] _CCCL_API constexpr __iterator<false> begin()
  {
    __iterator<false> __it{this, in_place_index<0>, ::cuda::std::ranges::begin(::cuda::std::get<0>(__views_))};
    __it.template __satisfy<0>();
    return __it;
  }

  _CCCL_TEMPLATE(bool _Simple = __simple)
  _CCCL_REQUIRES((!_Simple))
  [[nodiscard]] _CCCL_API constexpr auto end()
  {
    if constexpr (__concat_traits<tuple<_Views...>>::__common_end)
    {
      return __iterator<false>{
        this, in_place_index<__last>, ::cuda::std::ranges::end(::cuda::std::get<__last>(__views_))};
    }
    else
    {
      return default_sentinel;
    }
  }

  _CCCL_TEMPLATE(bool _Sized = (sized_range<_Views> && ...))
  _CCCL_REQUIRES(_Sized)
  [[nodiscard]] _CCCL_API constexpr auto size()
  {
    return __size(__views_, index_sequence_for<_Views...>{});
  }

  _CCCL_TEMPLATE(class _Check = __concat_traits<tuple<const _Views...>>)
  _CCCL_REQUIRES(_Check::__valid)
  [[nodiscard]] _CCCL_API constexpr __iterator<true> begin() const
  {
    __iterator<true> __it{this, in_place_index<0>, ::cuda::std::ranges::begin(::cuda::std::get<0>(__views_))};
    __it.template __satisfy<0>();
    return __it;
  }

  _CCCL_TEMPLATE(class _Check = __concat_traits<tuple<const _Views...>>)
  _CCCL_REQUIRES(_Check::__valid)
  [[nodiscard]] _CCCL_API constexpr auto end() const
  {
    if constexpr (__concat_traits<tuple<const _Views...>>::__common_end)
    {
      return __iterator<true>{
        this, in_place_index<__last>, ::cuda::std::ranges::end(::cuda::std::get<__last>(__views_))};
    }
    else
    {
      return default_sentinel;
    }
  }

  _CCCL_TEMPLATE(bool _Sized = (sized_range<const _Views> && ...))
  _CCCL_REQUIRES(_Sized)
  [[nodiscard]] _CCCL_API constexpr auto size() const
  {
    return __size(__views_, index_sequence_for<_Views...>{});
  }
};

template <class... _Ranges>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES concat_view(_Ranges&&...) -> concat_view<views::all_t<_Ranges>...>;
_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(concat_view)

template <class... _Views>
inline constexpr size_t __static_size_v<concat_view<_Views...>> =
  ((__static_size_v<_Views> == dynamic_extent) || ...) ? dynamic_extent : (__static_size_v<_Views> + ...);

template <class... _Views>
inline constexpr size_t __static_size_v<const concat_view<_Views...>> =
  (!range<const concat_view<_Views...>> || ((__static_size_v<const _Views> == dynamic_extent) || ...))
    ? dynamic_extent
    : (__static_size_v<const _Views> + ...);

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS
_CCCL_BEGIN_NAMESPACE_CPO(__concat)
struct __fn
{
  _CCCL_TEMPLATE(class _Range)
  _CCCL_REQUIRES(input_range<_Range> _CCCL_AND viewable_range<_Range>)
  [[nodiscard]] _CCCL_API constexpr all_t<_Range> _CCCL_STATIC_CALL_OPERATOR(_Range&& __range) noexcept(
    noexcept(::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range))))
  {
    return ::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range));
  }

  _CCCL_TEMPLATE(class... _Ranges)
  _CCCL_REQUIRES((sizeof...(_Ranges) > 1) _CCCL_AND(input_range<all_t<_Ranges>>&&...)
                   _CCCL_AND __concat_traits<tuple<all_t<_Ranges>...>>::__valid)
  [[nodiscard]] _CCCL_API constexpr concat_view<all_t<_Ranges>...> _CCCL_STATIC_CALL_OPERATOR(_Ranges&&... __ranges)
  {
    return concat_view<all_t<_Ranges>...>{::cuda::std::forward<_Ranges>(__ranges)...};
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Concatenate one or more input ranges in order.
_CCCL_GLOBAL_CONSTANT auto concat = __concat::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_CONCAT_VIEW_H
