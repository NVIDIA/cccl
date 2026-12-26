//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_CARTESIAN_PRODUCT_VIEW_H
#define _CUDA_STD___RANGES_CARTESIAN_PRODUCT_VIEW_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__concepts/equality_comparable.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/default_sentinel.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__iterator/incrementable_traits.h>
#include <cuda/std/__iterator/iter_move.h>
#include <cuda/std/__iterator/iter_swap.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/empty.h>
#include <cuda/std/__ranges/single_view.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__tuple_dir/tuple_element.h>
#include <cuda/std/__type_traits/common_type.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/__type_traits/maybe_const.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/cstddef>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class _Range>
_CCCL_CONCEPT __cartesian_common_arg = common_range<_Range> || (sized_range<_Range> && random_access_range<_Range>);

template <class _Range>
[[nodiscard]] _CCCL_API constexpr iterator_t<_Range> __cartesian_end(_Range& __range)
{
  if constexpr (common_range<_Range>)
  {
    return ::cuda::std::ranges::end(__range);
  }
  else
  {
    return ::cuda::std::ranges::begin(__range) + ::cuda::std::ranges::distance(__range);
  }
}

template <class _First, class... _Rest>
struct __cartesian_traits
{
  static constexpr bool __forward = forward_range<_First>;
  static constexpr bool __bidi =
    bidirectional_range<_First> && ((bidirectional_range<_Rest> && __cartesian_common_arg<_Rest>) && ...);
  static constexpr bool __all_random = (random_access_range<_First> && ... && random_access_range<_Rest>);
  static constexpr bool __random     = __all_random && (sized_range<_Rest> && ...);
  static constexpr bool __equality   = equality_comparable<iterator_t<_First>>;
  static constexpr bool __sized_tail =
    ((sized_range<_Rest> && sized_sentinel_for<iterator_t<_Rest>, iterator_t<_Rest>>) && ...);
  static constexpr bool __sized     = __sized_tail && sized_sentinel_for<iterator_t<_First>, iterator_t<_First>>;
  static constexpr bool __sized_end = __sized_tail && sized_sentinel_for<sentinel_t<_First>, iterator_t<_First>>;
  static constexpr bool __swappable =
    (indirectly_swappable<iterator_t<_First>> && ... && indirectly_swappable<iterator_t<_Rest>>);
};

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

#if _CCCL_HAS_CONCEPTS()
template <input_range _First, forward_range... _Views>
  requires(view<_First> && ... && view<_Views>)
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _First, class... _Views>
#endif // !_CCCL_HAS_CONCEPTS()
//! @brief Iterate over tuples formed by selecting one element from each input range.
class cartesian_product_view : public view_interface<cartesian_product_view<_First, _Views...>>
{
#if !_CCCL_HAS_CONCEPTS()
  static_assert((view<_First> && ... && view<_Views>), "cartesian_product_view requires views");
  static_assert((input_range<_First> && ... && forward_range<_Views>),
                "all but the first range must be forward ranges");
#endif // !_CCCL_HAS_CONCEPTS()
  tuple<_First, _Views...> __bases_;
  static constexpr bool __simple      = (__simple_view<_First> && ... && __simple_view<_Views>);
  static constexpr bool __const_range = (range<const _First> && ... && range<const _Views>);
  using _Indices                      = index_sequence_for<_First, _Views...>;
  using _TailIndices                  = index_sequence_for<_Views...>;
  template <bool _Const>
  using _Current = tuple<iterator_t<__maybe_const<_Const, _First>>, iterator_t<__maybe_const<_Const, _Views>>...>;

  template <class _Tuple, size_t... _Idx>
  [[nodiscard]] _CCCL_API static constexpr auto __size(_Tuple& __bases, index_sequence<_Idx...>)
  {
    using _Size =
      make_unsigned_t<common_type_t<size_t, decltype(::cuda::std::ranges::size(::cuda::std::get<_Idx>(__bases)))...>>;
    return (static_cast<_Size>(::cuda::std::ranges::size(::cuda::std::get<_Idx>(__bases))) * ...);
  }

  template <bool _Const, class _Tuple, size_t... _Idx>
  [[nodiscard]] _CCCL_API static constexpr _Current<_Const> __begin(_Tuple& __bases, index_sequence<_Idx...>)
  {
    return _Current<_Const>{::cuda::std::ranges::begin(::cuda::std::get<_Idx>(__bases))...};
  }

  template <bool _Const, class _Tuple, size_t... _Idx>
  [[nodiscard]] _CCCL_API static constexpr _Current<_Const> __end(_Tuple& __bases, index_sequence<_Idx...>)
  {
    // An empty inner dimension makes begin the canonical end of the product.
    const bool __empty = (::cuda::std::ranges::empty(::cuda::std::get<_Idx + 1>(__bases)) || ...);
    auto& __first      = ::cuda::std::get<0>(__bases);
    return _Current<_Const>{
      __empty ? ::cuda::std::ranges::begin(__first) : ::cuda::std::ranges::__cartesian_end(__first),
      ::cuda::std::ranges::begin(::cuda::std::get<_Idx + 1>(__bases))...};
  }

public:
  template <bool _Const>
  class __iterator
  {
    using _Parent = __maybe_const<_Const, cartesian_product_view>;
    using _Head   = __maybe_const<_Const, _First>;
    using _Traits = __cartesian_traits<_Head, __maybe_const<_Const, _Views>...>;
    using _RRef   = tuple<range_rvalue_reference_t<_Head>, range_rvalue_reference_t<__maybe_const<_Const, _Views>>...>;
    _Parent* __parent_ = nullptr;
    _Current<_Const> __current_;
    template <bool>
    friend class __iterator;
    friend class cartesian_product_view;

  public:
    using iterator_category = input_iterator_tag;
    using iterator_concept =
      conditional_t<_Traits::__random,
                    random_access_iterator_tag,
                    conditional_t<_Traits::__bidi,
                                  bidirectional_iterator_tag,
                                  conditional_t<_Traits::__forward, forward_iterator_tag, input_iterator_tag>>>;
    using value_type = tuple<range_value_t<_Head>, range_value_t<__maybe_const<_Const, _Views>>...>;
    using reference  = tuple<range_reference_t<_Head>, range_reference_t<__maybe_const<_Const, _Views>>...>;
    using difference_type =
      common_type_t<ptrdiff_t, range_difference_t<_Head>, range_difference_t<__maybe_const<_Const, _Views>>...>;

  private:
    _CCCL_API constexpr __iterator(_Parent& __parent, _Current<_Const> __current)
        : __parent_(::cuda::std::addressof(__parent))
        , __current_(::cuda::std::move(__current))
    {}

    template <size_t _Idx>
    [[nodiscard]] _CCCL_API constexpr auto& __base() const noexcept
    {
      return ::cuda::std::get<_Idx>(__parent_->__bases_);
    }

    template <size_t _Idx = sizeof...(_Views)>
    _CCCL_API constexpr void __next()
    {
      auto& __it = ::cuda::std::get<_Idx>(__current_);
      ++__it;
      if constexpr (_Idx > 0)
      {
        if (__it == ::cuda::std::ranges::end(__base<_Idx>()))
        {
          __it = ::cuda::std::ranges::begin(__base<_Idx>());
          __next<_Idx - 1>();
        }
      }
    }

    template <size_t _Idx = sizeof...(_Views)>
    _CCCL_API constexpr void __prev()
    {
      auto& __it = ::cuda::std::get<_Idx>(__current_);
      if constexpr (_Idx > 0)
      {
        if (__it == ::cuda::std::ranges::begin(__base<_Idx>()))
        {
          __it = ::cuda::std::ranges::__cartesian_end(__base<_Idx>());
          __prev<_Idx - 1>();
        }
      }
      --__it;
    }

    // Split the offset before adding it to the current position to avoid overflow.
    // A negative remainder borrows one step from the preceding range.
    template <size_t _Idx = sizeof...(_Views)>
    _CCCL_API constexpr void __advance(difference_type __n)
    {
      auto& __it  = ::cuda::std::get<_Idx>(__current_);
      using _Diff = iter_difference_t<tuple_element_t<_Idx, _Current<_Const>>>;
      if constexpr (_Idx == 0)
      {
        __it += static_cast<_Diff>(__n);
      }
      else
      {
        const auto __begin     = ::cuda::std::ranges::begin(__base<_Idx>());
        using _Unsigned        = make_unsigned_t<difference_type>;
        const auto __width     = static_cast<_Unsigned>(::cuda::std::ranges::size(__base<_Idx>()));
        constexpr auto __limit = numeric_limits<difference_type>::max();
        if (__width > static_cast<_Unsigned>(__limit))
        {
          // Measure from inside a wide row so every position has a signed offset.
          // A representable step can cross at most one such row boundary.
          const auto __pivot          = __begin + static_cast<_Diff>(__limit);
          const difference_type __pos = __it - __pivot;
          constexpr auto __first      = -__limit;
          const auto __last           = static_cast<difference_type>(__width - static_cast<_Unsigned>(__limit) - 1);
          if (__n > 0 && __pos > __last - __n)
          {
            __it = __begin + static_cast<_Diff>(__pos - (__last - __n) - 1);
            __advance<_Idx - 1>(1);
          }
          else if (__n < 0 && __pos < __first - __n)
          {
            const auto __wrapped = __last + (__pos - (__first - __n) + 1);
            __it                 = __pivot + static_cast<_Diff>(__wrapped);
            __advance<_Idx - 1>(-1);
          }
          else
          {
            __it = __pivot + static_cast<_Diff>(__pos + __n);
          }
          return;
        }
        const auto __size              = static_cast<difference_type>(__width);
        const difference_type __offset = __it - __begin;
        difference_type __carry        = __n / __size;
        difference_type __remainder    = __n % __size;
        if (__remainder < -__offset)
        {
          __remainder += __size;
          --__carry;
        }
        else if (__remainder >= __size - __offset)
        {
          __remainder -= __size;
          ++__carry;
        }
        __it = __begin + static_cast<_Diff>(__offset + __remainder);
        __advance<_Idx - 1>(__carry);
      }
    }

    template <bool _Sentinel, size_t _Idx = sizeof...(_Views)>
    [[nodiscard]] _CCCL_API constexpr difference_type __distance_from(const __iterator& __other) const
    {
      const auto& __it = ::cuda::std::get<_Idx>(__current_);
      if constexpr (_Idx == 0)
      {
        if constexpr (_Sentinel)
        {
          return __it - ::cuda::std::ranges::end(__base<0>());
        }
        else
        {
          return __it - ::cuda::std::get<0>(__other.__current_);
        }
      }
      else
      {
        using _Unsigned    = make_unsigned_t<difference_type>;
        const auto __width = static_cast<_Unsigned>(::cuda::std::ranges::size(__base<_Idx>()));
        if (__width == 0)
        {
          return 0;
        }
        const auto __offset   = _Sentinel ? __it - ::cuda::std::ranges::begin(__base<_Idx>())
                                          : __it - ::cuda::std::get<_Idx>(__other.__current_);
        const auto __distance = __distance_from<_Sentinel, _Idx - 1>(__other);
        // Borrow a row before multiplying when the offset cancels part of the
        // distance. The width itself may exceed the signed difference limit.
        if (__distance > 0 && __offset < 0)
        {
          const auto __rows = static_cast<_Unsigned>(__distance - 1) * __width;
          const auto __tail = __width - 1 - static_cast<_Unsigned>(-(__offset + 1));
          return static_cast<difference_type>(__rows + __tail);
        }
        if (__distance < 0 && __offset >= 0)
        {
          // Compute the magnitude minus one so even the minimum signed value fits.
          const auto __rows = static_cast<_Unsigned>(-(__distance + 1)) * __width;
          const auto __tail = __width - 1 - static_cast<_Unsigned>(__offset);
          return -1 - static_cast<difference_type>(__rows + __tail);
        }
        return __distance == 0 ? __offset : __distance * static_cast<difference_type>(__width) + __offset;
      }
    }

    template <size_t... _Idx>
    [[nodiscard]] _CCCL_API constexpr bool __at_end(index_sequence<_Idx...>) const
    {
      return ((::cuda::std::get<_Idx>(__current_) == ::cuda::std::ranges::end(__base<_Idx>())) || ...);
    }

    template <size_t... _Idx>
    [[nodiscard]] _CCCL_API constexpr reference __deref(index_sequence<_Idx...>) const
    {
      return reference{*::cuda::std::get<_Idx>(__current_)...};
    }

    template <size_t... _Idx>
    [[nodiscard]] _CCCL_API constexpr _RRef __move(index_sequence<_Idx...>) const
      noexcept(((noexcept(::cuda::std::ranges::iter_move(::cuda::std::get<_Idx>(__current_)))
                 && is_nothrow_move_constructible_v<tuple_element_t<_Idx, _RRef>>)
                && ...))
    {
      return _RRef{::cuda::std::ranges::iter_move(::cuda::std::get<_Idx>(__current_))...};
    }

    template <size_t... _Idx>
    _CCCL_API constexpr void __swap(const __iterator& __other, index_sequence<_Idx...>) const
      noexcept((noexcept(::cuda::std::ranges::iter_swap(::cuda::std::get<_Idx>(__current_),
                                                        ::cuda::std::get<_Idx>(__other.__current_)))
                && ...))
    {
      (::cuda::std::ranges::iter_swap(::cuda::std::get<_Idx>(__current_), ::cuda::std::get<_Idx>(__other.__current_)),
       ...);
    }

  public:
    _CCCL_HIDE_FROM_ABI __iterator() = default;
    _CCCL_TEMPLATE(bool _Other = _Const)
    _CCCL_REQUIRES(_Other _CCCL_AND(convertible_to<iterator_t<_First>, iterator_t<__maybe_const<_Other, _First>>>&&...&&
                                      convertible_to<iterator_t<_Views>, iterator_t<__maybe_const<_Other, _Views>>>))
    _CCCL_API constexpr __iterator(__iterator<!_Other> __other)
        : __parent_(__other.__parent_)
        , __current_(::cuda::std::move(__other.__current_))
    {}

    [[nodiscard]] _CCCL_API constexpr reference operator*() const
    {
      return __deref(_Indices{});
    }

    _CCCL_API constexpr __iterator& operator++()
    {
      __next();
      return *this;
    }

    _CCCL_API constexpr auto operator++(int)
    {
      if constexpr (_Traits::__forward)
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
      __prev();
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
      if (__n != 0)
      {
        __advance(__n);
      }
      return *this;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__random)
    _CCCL_API constexpr __iterator& operator-=(difference_type __n)
    {
      if (__n == numeric_limits<difference_type>::min())
      {
        *this += numeric_limits<difference_type>::max();
        return ++*this;
      }
      return *this += -__n;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__random)
    [[nodiscard]] _CCCL_API constexpr reference operator[](difference_type __n) const
    {
      return *(*this + __n);
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__equality)
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ == __y.__current_;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __it, default_sentinel_t)
    {
      return __it.__at_end(_Indices{});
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
      return __x.__current_ < __y.__current_;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__all_random)
    [[nodiscard]] _CCCL_API friend constexpr bool operator>(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ > __y.__current_;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__all_random)
    [[nodiscard]] _CCCL_API friend constexpr bool operator<=(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ <= __y.__current_;
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__all_random)
    [[nodiscard]] _CCCL_API friend constexpr bool operator>=(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ >= __y.__current_;
    }

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
    [[nodiscard]] _CCCL_API friend constexpr auto operator<=>(const __iterator& __x, const __iterator& __y)
      requires _Traits::__all_random
    {
      return __x.__current_ <=> __y.__current_;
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
    _CCCL_REQUIRES(_Check::__sized)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(const __iterator& __x, const __iterator& __y)
    {
      return __x.template __distance_from<false>(__y);
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__sized_end)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(const __iterator& __it, default_sentinel_t)
    {
      return __it.template __distance_from<true>(__it);
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__sized_end)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(default_sentinel_t, const __iterator& __it)
    {
      return -__it.template __distance_from<true>(__it);
    }

    [[nodiscard]] _CCCL_API friend constexpr _RRef
    iter_move(const __iterator& __it) noexcept(noexcept(__it.__move(_Indices{})))
    {
      return __it.__move(_Indices{});
    }

    _CCCL_TEMPLATE(class _Check = _Traits)
    _CCCL_REQUIRES(_Check::__swappable)
    _CCCL_API friend constexpr void
    iter_swap(const __iterator& __x, const __iterator& __y) noexcept(noexcept(__x.__swap(__y, _Indices{})))
    {
      __x.__swap(__y, _Indices{});
    }
  };

  _CCCL_HIDE_FROM_ABI cartesian_product_view() = default;
  _CCCL_API constexpr explicit cartesian_product_view(_First __first, _Views... __views)
      : __bases_(::cuda::std::move(__first), ::cuda::std::move(__views)...)
  {}

  _CCCL_TEMPLATE(bool _Enabled = !__simple)
  _CCCL_REQUIRES(_Enabled)
  [[nodiscard]] _CCCL_API constexpr __iterator<false> begin()
  {
    return {*this, __begin<false>(__bases_, _Indices{})};
  }

  _CCCL_TEMPLATE(bool _Enabled = !__simple && __cartesian_common_arg<_First>)
  _CCCL_REQUIRES(_Enabled)
  [[nodiscard]] _CCCL_API constexpr __iterator<false> end()
  {
    return {*this, __end<false>(__bases_, _TailIndices{})};
  }

  _CCCL_TEMPLATE(bool _Sized = (sized_range<_First> && ... && sized_range<_Views>) )
  _CCCL_REQUIRES(_Sized)
  [[nodiscard]] _CCCL_API constexpr auto size()
  {
    return __size(__bases_, _Indices{});
  }

  _CCCL_TEMPLATE(bool _Enabled = __const_range)
  _CCCL_REQUIRES(_Enabled)
  [[nodiscard]] _CCCL_API constexpr __iterator<true> begin() const
  {
    return {*this, __begin<true>(__bases_, _Indices{})};
  }

  _CCCL_TEMPLATE(bool _Enabled = __const_range && __cartesian_common_arg<const _First>)
  _CCCL_REQUIRES(_Enabled)
  [[nodiscard]] _CCCL_API constexpr __iterator<true> end() const
  {
    return {*this, __end<true>(__bases_, _TailIndices{})};
  }

  _CCCL_TEMPLATE(bool _Sized = (sized_range<const _First> && ... && sized_range<const _Views>) )
  _CCCL_REQUIRES(_Sized)
  [[nodiscard]] _CCCL_API constexpr auto size() const
  {
    return __size(__bases_, _Indices{});
  }

  _CCCL_TEMPLATE(bool _Enabled = !(__const_range && __cartesian_common_arg<const _First>) )
  _CCCL_REQUIRES(_Enabled)
  [[nodiscard]] _CCCL_API constexpr default_sentinel_t end() const noexcept
  {
    return default_sentinel;
  }
};

template <class _First, class... _Ranges>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES cartesian_product_view(_First&&, _Ranges&&...)
  -> cartesian_product_view<views::all_t<_First>, views::all_t<_Ranges>...>;

_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(cartesian_product_view)

template <class... _Views>
[[nodiscard]] _CCCL_API constexpr size_t __cartesian_static_size() noexcept
{
  if constexpr (((__static_size_v<_Views> == 0) || ...))
  {
    return 0;
  }
  else if constexpr (((__static_size_v<_Views> != dynamic_extent) && ...))
  {
    constexpr size_t __sizes[] = {__static_size_v<_Views>...};
    size_t __product           = 1;
    for (const auto __size : __sizes)
    {
      if (__size > dynamic_extent / __product)
      {
        return dynamic_extent;
      }
      __product *= __size;
    }
    return __product;
  }
  else
  {
    return dynamic_extent;
  }
}

template <class _First, class... _Views>
inline constexpr size_t __static_size_v<cartesian_product_view<_First, _Views...>> =
  ::cuda::std::ranges::__cartesian_static_size<_First, _Views...>();

template <class _First, class... _Views>
inline constexpr size_t __static_size_v<const cartesian_product_view<_First, _Views...>> =
  range<const cartesian_product_view<_First, _Views...>>
    ? ::cuda::std::ranges::__cartesian_static_size<const _First, const _Views...>()
    : dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS
_CCCL_BEGIN_NAMESPACE_CPO(__cartesian_product)
struct __fn
{
  [[nodiscard]] _CCCL_API constexpr single_view<tuple<>> _CCCL_STATIC_CALL_OPERATOR() noexcept
  {
    return ::cuda::std::ranges::views::single(tuple<>{});
  }

  _CCCL_TEMPLATE(class _First, class... _Ranges)
  _CCCL_REQUIRES(input_range<_First> _CCCL_AND(forward_range<_Ranges>&&...)
                   _CCCL_AND viewable_range<_First> _CCCL_AND(viewable_range<_Ranges>&&...))
  [[nodiscard]] _CCCL_API constexpr cartesian_product_view<all_t<_First>, all_t<_Ranges>...>
  _CCCL_STATIC_CALL_OPERATOR(_First&& __first, _Ranges&&... __ranges)
  {
    return cartesian_product_view<all_t<_First>, all_t<_Ranges>...>{
      ::cuda::std::forward<_First>(__first), ::cuda::std::forward<_Ranges>(__ranges)...};
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Enumerate combinations with the last input varying fastest.
_CCCL_GLOBAL_CONSTANT auto cartesian_product = __cartesian_product::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_CARTESIAN_PRODUCT_VIEW_H
