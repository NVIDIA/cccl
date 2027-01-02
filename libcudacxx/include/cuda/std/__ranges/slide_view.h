//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_SLIDE_VIEW_H
#define _CUDA_STD___RANGES_SLIDE_VIEW_H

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
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__iterator/next.h>
#include <cuda/std/__iterator/prev.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/counted.h>
#include <cuda/std/__ranges/enable_borrowed_range.h>
#include <cuda/std/__ranges/non_propagating_cache.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/size.h>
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

template <class _Range>
_CCCL_CONCEPT __slide_no_cache = random_access_range<_Range> && sized_range<_Range>;

template <class _Range>
_CCCL_CONCEPT __slide_cache_last = !__slide_no_cache<_Range> && bidirectional_range<_Range> && common_range<_Range>;

template <class _Range>
_CCCL_CONCEPT __slide_cache_first = !__slide_no_cache<_Range> && !__slide_cache_last<_Range>;

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

#if _CCCL_HAS_CONCEPTS()
template <forward_range _View>
  requires view<_View>
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View, enable_if_t<view<_View> && forward_range<_View>, int> = 0>
#endif // !_CCCL_HAS_CONCEPTS()
//! @brief A range of overlapping windows of a fixed width.
class slide_view : public view_interface<slide_view<_View>>
{
  using _Diff = range_difference_t<_View>;
  _View __base_;
  _Diff __n_;
  static constexpr bool __simple = __simple_view<_View> && __slide_no_cache<const _View>;
  using _Cache = conditional_t<__slide_no_cache<_View>, __empty_cache, __non_propagating_cache<iterator_t<_View>>>;
  _CCCL_NO_UNIQUE_ADDRESS _Cache __cache_;

public:
  template <bool _Const>
  struct __iterator
  {
    using _Base                         = __maybe_const<_Const, _View>;
    static constexpr bool __cache_first = __slide_cache_first<_Base>;
    using iterator_category             = input_iterator_tag;
    using iterator_concept =
      conditional_t<random_access_range<_Base>,
                    random_access_iterator_tag,
                    conditional_t<bidirectional_range<_Base>, bidirectional_iterator_tag, forward_iterator_tag>>;
    using difference_type = range_difference_t<_Base>;

    iterator_t<_Base> __current_{};
    _CCCL_NO_UNIQUE_ADDRESS conditional_t<__cache_first, iterator_t<_Base>, __empty_cache> __last_{};
    difference_type __n_ = 0;
    using value_type     = decltype(::cuda::std::ranges::views::counted(__current_, __n_));

    _CCCL_HIDE_FROM_ABI __iterator() = default;
    _CCCL_API constexpr __iterator(iterator_t<_Base> __current, difference_type __n)
        : __current_(::cuda::std::move(__current))
        , __n_(__n)
    {}
    _CCCL_API constexpr __iterator(iterator_t<_Base> __current, iterator_t<_Base> __last, difference_type __n)
        : __current_(::cuda::std::move(__current))
        , __last_(::cuda::std::move(__last))
        , __n_(__n)
    {}

    _CCCL_TEMPLATE(bool _Other = _Const)
    _CCCL_REQUIRES(_Other _CCCL_AND convertible_to<iterator_t<_View>, iterator_t<_Base>>)
    _CCCL_API constexpr __iterator(__iterator<!_Other> __other)
        : __current_(::cuda::std::move(__other.__current_))
        , __n_(__other.__n_)
    {}

    // With a forward base, a window ends when its last element reaches the sentinel.
    [[nodiscard]] _CCCL_API constexpr const iterator_t<_Base>& __position() const noexcept
    {
      if constexpr (__cache_first)
      {
        return __last_;
      }
      else
      {
        return __current_;
      }
    }

    [[nodiscard]] _CCCL_API constexpr value_type operator*() const
    {
      return ::cuda::std::ranges::views::counted(__current_, __n_);
    }

    _CCCL_API constexpr __iterator& operator++()
    {
      ++__current_;
      if constexpr (__cache_first)
      {
        ++__last_;
      }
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
      --__current_;
      if constexpr (__cache_first)
      {
        --__last_;
      }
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
      __current_ += __n;
      if constexpr (__cache_first)
      {
        __last_ += __n;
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
      return __x.__position() == __y.__position();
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
      return __x.__position() - __y.__position();
    }
  };

  struct __sentinel
  {
    sentinel_t<_View> __end_{};
    _CCCL_HIDE_FROM_ABI __sentinel() = default;
    _CCCL_API constexpr explicit __sentinel(sentinel_t<_View> __end)
        : __end_(::cuda::std::move(__end))
    {}
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator<false>& __it, const __sentinel& __s)
    {
      return __it.__last_ == __s.__end_;
    }

#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __sentinel& __y, const __iterator<false>& __x)
    {
      return __x == __y;
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator<false>& __x, const __sentinel& __y)
    {
      return !(__x == __y);
    }
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __sentinel& __y, const __iterator<false>& __x)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr _Diff operator-(const __iterator<false>& __it, const __sentinel& __s)
    {
      return __it.__last_ - __s.__end_;
    }
    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr _Diff operator-(const __sentinel& __s, const __iterator<false>& __it)
    {
      return __s.__end_ - __it.__last_;
    }
  };

  _CCCL_API constexpr explicit slide_view(_View __base, _Diff __n) noexcept(is_nothrow_move_constructible_v<_View>)
      : __base_(::cuda::std::move(__base))
      , __n_(__n)
  {
    _CCCL_ASSERT(__n > 0, "The slide width must be positive");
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

  _CCCL_TEMPLATE(bool _Simple = __simple)
  _CCCL_REQUIRES((!_Simple))
  [[nodiscard]] _CCCL_API constexpr auto begin()
  {
    auto __first = ::cuda::std::ranges::begin(__base_);
    if constexpr (__slide_cache_first<_View>)
    {
      if (!__cache_.__has_value())
      {
        __cache_.__emplace(::cuda::std::ranges::next(__first, __n_ - 1, ::cuda::std::ranges::end(__base_)));
      }
      return __iterator<false>{::cuda::std::move(__first), *__cache_, __n_};
    }
    else
    {
      return __iterator<false>{::cuda::std::move(__first), __n_};
    }
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(__slide_no_cache<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto begin() const
  {
    return __iterator<true>{::cuda::std::ranges::begin(__base_), __n_};
  }

  _CCCL_TEMPLATE(bool _Simple = __simple)
  _CCCL_REQUIRES((!_Simple))
  [[nodiscard]] _CCCL_API constexpr auto end()
  {
    if constexpr (__slide_no_cache<_View>)
    {
      return begin() + static_cast<_Diff>(size());
    }
    else if constexpr (__slide_cache_last<_View>)
    {
      if (!__cache_.__has_value())
      {
        __cache_.__emplace(
          ::cuda::std::ranges::prev(::cuda::std::ranges::end(__base_), __n_ - 1, ::cuda::std::ranges::begin(__base_)));
      }
      return __iterator<false>{*__cache_, __n_};
    }
    else if constexpr (common_range<_View>)
    {
      const auto __last = ::cuda::std::ranges::end(__base_);
      return __iterator<false>{__last, __last, __n_};
    }
    else
    {
      return __sentinel{::cuda::std::ranges::end(__base_)};
    }
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(__slide_no_cache<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto end() const
  {
    return begin() + static_cast<range_difference_t<const _View>>(size());
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<_View2>)
  [[nodiscard]] _CCCL_API constexpr auto size()
  {
    const auto __len = ::cuda::std::ranges::distance(__base_);
    using _Size      = make_unsigned_t<range_difference_t<_View>>;
    return static_cast<_Size>(__len < __n_ ? 0 : __len - __n_ + 1);
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto size() const
  {
    const auto __len = ::cuda::std::ranges::distance(__base_);
    using _Size      = make_unsigned_t<range_difference_t<const _View>>;
    return static_cast<_Size>(__len < __n_ ? 0 : __len - __n_ + 1);
  }
};

template <class _Range>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES slide_view(_Range&&, range_difference_t<_Range>) -> slide_view<views::all_t<_Range>>;
_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(slide_view)

template <class _View>
inline constexpr bool enable_borrowed_range<slide_view<_View>> = enable_borrowed_range<_View>;

template <class _View>
inline constexpr size_t __static_size_v<slide_view<_View>> = (__static_size_v<_View> == 0) ? 0 : dynamic_extent;

template <class _View>
inline constexpr size_t __static_size_v<const slide_view<_View>> =
  (range<const slide_view<_View>> && __static_size_v<const _View> == 0) ? 0 : dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS
_CCCL_BEGIN_NAMESPACE_CPO(__slide)
struct __fn
{
  _CCCL_TEMPLATE(class _Range, class _Count)
  _CCCL_REQUIRES(
    forward_range<_Range> _CCCL_AND viewable_range<_Range> _CCCL_AND convertible_to<_Count, range_difference_t<_Range>>)
  [[nodiscard]] _CCCL_API constexpr slide_view<all_t<_Range>>
  _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Count&& __count)
  {
    return slide_view<all_t<_Range>>{::cuda::std::ranges::views::all(::cuda::std::forward<_Range>(__range)),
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
//! @brief Enumerate all overlapping windows of the specified width.
_CCCL_GLOBAL_CONSTANT auto slide = __slide::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_SLIDE_VIEW_H
