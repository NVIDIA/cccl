//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_CHUNK_VIEW_H
#define _CUDA_STD___RANGES_CHUNK_VIEW_H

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
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/constructible.h>
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__iterator/advance.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/default_sentinel.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__iterator/iter_move.h>
#include <cuda/std/__iterator/iter_swap.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/enable_borrowed_range.h>
#include <cuda/std/__ranges/non_propagating_cache.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/subrange.h>
#include <cuda/std/__ranges/take_view.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_copy_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/__type_traits/maybe_const.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/cstddef>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class _Diff>
[[nodiscard]] _CCCL_API constexpr _Diff __chunk_div_ceil(_Diff __len, _Diff __n) noexcept
{
  return __len / __n + (__len % __n != 0);
}

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

#if _CCCL_HAS_CONCEPTS()
template <view _View>
  requires input_range<_View>
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View, enable_if_t<view<_View> && input_range<_View>, int> = 0>
#endif // !_CCCL_HAS_CONCEPTS()
//! @brief A range of non-overlapping chunks that may end in a shorter chunk.
class chunk_view : public view_interface<chunk_view<_View>>
{
  using _Diff = range_difference_t<_View>;
  _View __base_;
  _Diff __n_;

  // On a single-pass base the outer and inner iterators share one cursor.
  struct __input_state
  {
    __non_propagating_cache<iterator_t<_View>> __current_;
    _Diff __remaining_ = 0;
  };
  _CCCL_NO_UNIQUE_ADDRESS conditional_t<forward_range<_View>, __empty_cache, __input_state> __state_;

  [[nodiscard]] _CCCL_API constexpr _Diff __inner_size()
  {
    const auto __left = ::cuda::std::ranges::end(__base_) - *__state_.__current_;
    return __state_.__remaining_ < __left ? __state_.__remaining_ : __left;
  }

public:
  struct __inner
  {
    using iterator_concept = input_iterator_tag;
    using difference_type  = _Diff;
    using value_type       = range_value_t<_View>;

    chunk_view* __parent_;
    _CCCL_API explicit constexpr __inner(chunk_view& __parent) noexcept
        : __parent_(::cuda::std::addressof(__parent))
    {}
    _CCCL_HIDE_FROM_ABI __inner(__inner&&)            = default;
    _CCCL_HIDE_FROM_ABI __inner& operator=(__inner&&) = default;

    [[nodiscard]] _CCCL_API constexpr const iterator_t<_View>& base() const& noexcept
    {
      return *__parent_->__state_.__current_;
    }

    [[nodiscard]] _CCCL_API constexpr range_reference_t<_View> operator*() const
    {
      _CCCL_ASSERT(__parent_->__state_.__remaining_ != 0, "Cannot dereference the end of a chunk");
      return **__parent_->__state_.__current_;
    }

    _CCCL_API constexpr __inner& operator++()
    {
      auto& __state = __parent_->__state_;
      _CCCL_ASSERT(__state.__remaining_ != 0, "Cannot advance past a chunk");
      ++*__state.__current_;
      __state.__remaining_ =
        *__state.__current_ == ::cuda::std::ranges::end(__parent_->__base_) ? 0 : __state.__remaining_ - 1;
      return *this;
    }
    _CCCL_API constexpr void operator++(int)
    {
      ++*this;
    }

    [[nodiscard]] _CCCL_API constexpr bool __done() const noexcept
    {
      return __parent_->__state_.__remaining_ == 0;
    }
    [[nodiscard]] _CCCL_API constexpr difference_type __distance() const
    {
      return __parent_->__inner_size();
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __inner& __it, default_sentinel_t) noexcept
    {
      return __it.__done();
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

    [[nodiscard]] _CCCL_API constexpr iterator_t<_View>& __cur() const noexcept
    {
      return *__parent_->__state_.__current_;
    }

    [[nodiscard]] _CCCL_API friend constexpr range_rvalue_reference_t<_View>
    iter_move(const __inner& __it) noexcept(noexcept(::cuda::std::ranges::iter_move(__it.__cur())))
    {
      return ::cuda::std::ranges::iter_move(__it.__cur());
    }

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(indirectly_swappable<iterator_t<_View2>>)
    _CCCL_API friend constexpr void iter_swap(const __inner& __x, const __inner& __y) noexcept(
      noexcept(::cuda::std::ranges::iter_swap(__x.__cur(), __y.__cur())))
    {
      ::cuda::std::ranges::iter_swap(__x.__cur(), __y.__cur());
    }
    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(default_sentinel_t, const __inner& __it)
    {
      return __it.__distance();
    }

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(const __inner& __it, default_sentinel_t __s)
    {
      return -(__s - __it);
    }
  };

  struct __outer
  {
    using iterator_concept = input_iterator_tag;
    using difference_type  = _Diff;

    struct value_type : view_interface<value_type>
    {
      chunk_view* __parent_;
      _CCCL_API explicit constexpr value_type(chunk_view& __parent) noexcept
          : __parent_(::cuda::std::addressof(__parent))
      {}
      [[nodiscard]] _CCCL_API constexpr __inner begin() const noexcept
      {
        return __inner{*__parent_};
      }
      [[nodiscard]] _CCCL_API constexpr default_sentinel_t end() const noexcept
      {
        return default_sentinel;
      }
      _CCCL_TEMPLATE(class _View2 = _View)
      _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
      [[nodiscard]] _CCCL_API constexpr make_unsigned_t<_Diff> size() const
      {
        return static_cast<make_unsigned_t<_Diff>>(__parent_->__inner_size());
      }
    };

    chunk_view* __parent_;
    _CCCL_API explicit constexpr __outer(chunk_view& __parent) noexcept
        : __parent_(::cuda::std::addressof(__parent))
    {}
    _CCCL_HIDE_FROM_ABI __outer(__outer&&)            = default;
    _CCCL_HIDE_FROM_ABI __outer& operator=(__outer&&) = default;

    [[nodiscard]] _CCCL_API constexpr value_type operator*() const
    {
      _CCCL_ASSERT(!__done(), "Cannot dereference the end of a chunk view");
      return value_type{*__parent_};
    }
    _CCCL_API constexpr __outer& operator++()
    {
      _CCCL_ASSERT(!__done(), "Cannot advance past a chunk view");
      auto& __state = __parent_->__state_;
      (void) ::cuda::std::ranges::advance(
        *__state.__current_, __state.__remaining_, ::cuda::std::ranges::end(__parent_->__base_));
      __state.__remaining_ = __parent_->__n_;
      return *this;
    }
    _CCCL_API constexpr void operator++(int)
    {
      ++*this;
    }

    [[nodiscard]] _CCCL_API constexpr bool __done() const
    {
      return *__parent_->__state_.__current_ == ::cuda::std::ranges::end(__parent_->__base_)
          && __parent_->__state_.__remaining_ != 0;
    }

    [[nodiscard]] _CCCL_API constexpr difference_type __distance() const
    {
      const auto __left      = ::cuda::std::ranges::end(__parent_->__base_) - *__parent_->__state_.__current_;
      const auto __remaining = __parent_->__state_.__remaining_;
      if (__left < __remaining)
      {
        return __left == 0 ? 0 : 1;
      }
      return ::cuda::std::ranges::__chunk_div_ceil<_Diff>(__left - __remaining, __parent_->__n_) + 1;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __outer& __it, default_sentinel_t)
    {
      return __it.__done();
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

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(default_sentinel_t, const __outer& __it)
    {
      return __it.__distance();
    }

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(const __outer& __it, default_sentinel_t __s)
    {
      return -(__s - __it);
    }
  };

  // Forward iterators carry their own end and width so they can outlive the view.
  template <bool _Const>
  struct __iterator
  {
    using _Base             = __maybe_const<_Const, _View>;
    using _Subrange         = subrange<iterator_t<_Base>, sentinel_t<_Base>>;
    using iterator_category = input_iterator_tag;
    using iterator_concept =
      conditional_t<random_access_range<_Base>,
                    random_access_iterator_tag,
                    conditional_t<bidirectional_range<_Base>, bidirectional_iterator_tag, forward_iterator_tag>>;
    using difference_type = range_difference_t<_Base>;

    iterator_t<_Base> __current_{};
    sentinel_t<_Base> __end_{};
    difference_type __n_       = 0;
    difference_type __missing_ = 0;

    using value_type = decltype(::cuda::std::ranges::views::take(_Subrange{__current_, __end_}, __n_));

    _CCCL_HIDE_FROM_ABI __iterator() = default;
    _CCCL_API constexpr __iterator(
      iterator_t<_Base> __current, sentinel_t<_Base> __end, difference_type __n, difference_type __missing = 0)
        : __current_(::cuda::std::move(__current))
        , __end_(::cuda::std::move(__end))
        , __n_(__n)
        , __missing_(__missing)
    {}

    _CCCL_TEMPLATE(bool _Other = _Const)
    _CCCL_REQUIRES(_Other _CCCL_AND convertible_to<iterator_t<_View>, iterator_t<_Base>> _CCCL_AND
                     convertible_to<sentinel_t<_View>, sentinel_t<_Base>>)
    _CCCL_API constexpr __iterator(__iterator<!_Other> __other)
        : __current_(::cuda::std::move(__other.__current_))
        , __end_(::cuda::std::move(__other.__end_))
        , __n_(__other.__n_)
        , __missing_(__other.__missing_)
    {}

    [[nodiscard]] _CCCL_API constexpr iterator_t<_Base> base() const
      noexcept(is_nothrow_copy_constructible_v<iterator_t<_Base>>)
    {
      return __current_;
    }

    [[nodiscard]] _CCCL_API constexpr value_type operator*() const
    {
      _CCCL_ASSERT(__current_ != __end_, "Cannot dereference the end of a chunk view");
      return ::cuda::std::ranges::views::take(_Subrange{__current_, __end_}, __n_);
    }
    _CCCL_API constexpr __iterator& operator++()
    {
      _CCCL_ASSERT(__current_ != __end_, "Cannot advance past a chunk view");
      __missing_ = ::cuda::std::ranges::advance(__current_, __n_, __end_);
      return *this;
    }
    _CCCL_API constexpr __iterator operator++(int)
    {
      auto __old = *this;
      ++*this;
      return __old;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(bidirectional_range<_Base2>)
    _CCCL_API constexpr __iterator& operator--()
    {
      ::cuda::std::ranges::advance(__current_, __missing_ - __n_);
      __missing_ = 0;
      return *this;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(bidirectional_range<_Base2>)
    _CCCL_API constexpr __iterator operator--(int)
    {
      auto __old = *this;
      --*this;
      return __old;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    _CCCL_API constexpr __iterator& operator+=(difference_type __n)
    {
      if (__n > 0)
      {
        ::cuda::std::ranges::advance(__current_, (__n - 1) * __n_);
        __missing_ = ::cuda::std::ranges::advance(__current_, __n_, __end_);
      }
      else if (__n < 0)
      {
        ::cuda::std::ranges::advance(__current_, (__n + 1) * __n_ + (__missing_ - __n_));
        __missing_ = 0;
      }
      return *this;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    _CCCL_API constexpr __iterator& operator-=(difference_type __n)
    {
      return *this += -__n;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API constexpr value_type operator[](difference_type __n) const
    {
      return *(*this + __n);
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ == __y.__current_;
    }
#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, const __iterator& __y)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr bool operator<(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ < __y.__current_;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr bool operator>(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ > __y.__current_;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr bool operator<=(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ <= __y.__current_;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr bool operator>=(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ >= __y.__current_;
    }

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
    [[nodiscard]] _CCCL_API friend constexpr auto operator<=>(const __iterator& __x, const __iterator& __y)
      requires(random_access_range<_Base> && three_way_comparable<iterator_t<_Base>>)
    {
      return __x.__current_ <=> __y.__current_;
    }
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr __iterator operator+(__iterator __it, difference_type __n)
    {
      __it += __n;
      return __it;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr __iterator operator+(difference_type __n, __iterator __it)
    {
      __it += __n;
      return __it;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API friend constexpr __iterator operator-(__iterator __it, difference_type __n)
    {
      __it -= __n;
      return __it;
    }

    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(sized_sentinel_for<iterator_t<_Base2>, iterator_t<_Base2>>)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(const __iterator& __x, const __iterator& __y)
    {
      const auto __delta = __x.__current_ - __y.__current_;
      // Avoid overflow when padding a partial chunk near the maximum difference.
      return __delta / __x.__n_ + (__delta % __x.__n_ == 0 ? 0 : (__delta > 0 ? 1 : -1));
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __it, default_sentinel_t)
    {
      return __it.__current_ == __it.__end_;
    }

#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(default_sentinel_t __y, const __iterator& __x)
    {
      return __x == __y;
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, default_sentinel_t __y)
    {
      return !(__x == __y);
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(default_sentinel_t __y, const __iterator& __x)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017
    _CCCL_TEMPLATE(class _View2 = _Base)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(default_sentinel_t, const __iterator& __it)
    {
      return ::cuda::std::ranges::__chunk_div_ceil(__it.__end_ - __it.__current_, __it.__n_);
    }

    _CCCL_TEMPLATE(class _View2 = _Base)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr difference_type operator-(const __iterator& __it, default_sentinel_t __s)
    {
      return -(__s - __it);
    }
  };

  _CCCL_API constexpr explicit chunk_view(_View __base, _Diff __n) noexcept(is_nothrow_move_constructible_v<_View>)
      : __base_(::cuda::std::move(__base))
      , __n_(__n)
  {
    _CCCL_ASSERT(__n > 0, "The chunk width must be positive");
  }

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

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES((!forward_range<_View2> || !__simple_view<_View2>) )
  [[nodiscard]] _CCCL_API constexpr auto begin()
  {
    if constexpr (forward_range<_View>)
    {
      return __iterator<false>{::cuda::std::ranges::begin(__base_), ::cuda::std::ranges::end(__base_), __n_};
    }
    else
    {
      __state_.__current_.__reset();
      __state_.__current_.__emplace(::cuda::std::ranges::begin(__base_));
      __state_.__remaining_ = __n_;
      return __outer{*this};
    }
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(forward_range<_View2> _CCCL_AND forward_range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto begin() const
  {
    return __iterator<true>{::cuda::std::ranges::begin(__base_), ::cuda::std::ranges::end(__base_), __n_};
  }

private:
  template <bool _Const, class _Base>
  [[nodiscard]] _CCCL_API static constexpr auto __end(_Base& __base, range_difference_t<_Base> __n)
  {
    if constexpr (common_range<_Base> && (sized_range<_Base> || !bidirectional_range<_Base>) )
    {
      range_difference_t<_Base> __missing = 0;
      if constexpr (sized_range<_Base>)
      {
        __missing = (__n - ::cuda::std::ranges::distance(__base) % __n) % __n;
      }
      const auto __last = ::cuda::std::ranges::end(__base);
      return __iterator<_Const>{__last, __last, __n, __missing};
    }
    else
    {
      return default_sentinel;
    }
  }

public:
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(forward_range<_View2> _CCCL_AND(!__simple_view<_View2>))
  [[nodiscard]] _CCCL_API constexpr auto end()
  {
    return __end<false>(__base_, __n_);
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES((!forward_range<_View2> || forward_range<const _View2>) )
  [[nodiscard]] _CCCL_API constexpr auto end() const noexcept(!forward_range<_View>)
  {
    if constexpr (forward_range<_View>)
    {
      return __end<true>(__base_, __n_);
    }
    else
    {
      return default_sentinel;
    }
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<_View2>)
  [[nodiscard]] _CCCL_API constexpr auto size()
  {
    const auto __len = ::cuda::std::ranges::distance(__base_);
    using _Size      = make_unsigned_t<range_difference_t<_View>>;
    return static_cast<_Size>(
      ::cuda::std::ranges::__chunk_div_ceil(__len, static_cast<range_difference_t<_View>>(__n_)));
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto size() const
  {
    const auto __len = ::cuda::std::ranges::distance(__base_);
    using _Size      = make_unsigned_t<range_difference_t<const _View>>;
    return static_cast<_Size>(
      ::cuda::std::ranges::__chunk_div_ceil(__len, static_cast<range_difference_t<const _View>>(__n_)));
  }
};

template <class _Range>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES chunk_view(_Range&&, range_difference_t<_Range>) -> chunk_view<views::all_t<_Range>>;
_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(chunk_view)

template <class _View>
inline constexpr bool enable_borrowed_range<chunk_view<_View>> = forward_range<_View> && enable_borrowed_range<_View>;

template <class _View>
inline constexpr size_t __static_size_v<chunk_view<_View>> = (__static_size_v<_View> == 0) ? 0 : dynamic_extent;

template <class _View>
inline constexpr size_t __static_size_v<const chunk_view<_View>> =
  (range<const chunk_view<_View>> && __static_size_v<const _View> == 0) ? 0 : dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS
_CCCL_BEGIN_NAMESPACE_CPO(__chunk)
struct __fn
{
  _CCCL_TEMPLATE(class _Range, class _Count)
  _CCCL_REQUIRES(
    input_range<_Range> _CCCL_AND viewable_range<_Range> _CCCL_AND convertible_to<_Count, range_difference_t<_Range>>)
  [[nodiscard]] _CCCL_API constexpr chunk_view<all_t<_Range>>
  _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Count&& __count)
  {
    return chunk_view<all_t<_Range>>{::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range)),
                                     static_cast<range_difference_t<_Range>>(::cuda::std::forward<_Count>(__count))};
  }

  _CCCL_TEMPLATE(class _Count)
  _CCCL_REQUIRES(constructible_from<decay_t<_Count>, _Count>)
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Count&& __count) noexcept(is_nothrow_constructible_v<decay_t<_Count>, _Count>)
  {
    return ::cuda::std::ranges::__pipeable_bind_back(__fn{}, ::cuda::std::forward<_Count>(__count));
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Group consecutive elements, keeping the final partial group.
_CCCL_GLOBAL_CONSTANT auto chunk = __chunk::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_CHUNK_VIEW_H
