//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_CACHE_LATEST_VIEW_H
#define _CUDA_STD___RANGES_CACHE_LATEST_VIEW_H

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
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/iter_move.h>
#include <cuda/std/__iterator/iter_swap.h>
#include <cuda/std/__iterator/iterator_tag.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/non_propagating_cache.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/add_pointer.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h> // IWYU pragma: keep
#include <cuda/std/__type_traits/is_comparable.h>
#include <cuda/std/__type_traits/is_nothrow_copy_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_default_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/cstddef>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

//! @brief An input view that caches the result of dereferencing the current iterator until it advances.
#if _CCCL_HAS_CONCEPTS()
template <input_range _View>
  requires view<_View>
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View, class = enable_if_t<input_range<_View>>, class = enable_if_t<view<_View>>>
#endif // !_CCCL_HAS_CONCEPTS()
class cache_latest_view : public view_interface<cache_latest_view<_View>>
{
  using _Iter _CCCL_NODEBUG      = iterator_t<_View>;
  using _Sent _CCCL_NODEBUG      = sentinel_t<_View>;
  using _Reference _CCCL_NODEBUG = range_reference_t<_View>;
  using _Cache _CCCL_NODEBUG     = conditional_t<is_reference_v<_Reference>, add_pointer_t<_Reference>, _Reference>;

  _CCCL_NO_UNIQUE_ADDRESS _View __base_;
  __non_propagating_cache<_Cache> __cache_;

public:
  // Expose the nested types for compilers that reject decltype(view.begin()) on private types.
  class __iterator
  {
    friend class cache_latest_view;

    cache_latest_view* __parent_;
    _Iter __current_;

    _CCCL_API constexpr explicit __iterator(cache_latest_view& __parent) noexcept(
      noexcept(::cuda::std::ranges::begin(__parent.__base_)))
        : __parent_(::cuda::std::addressof(__parent))
        , __current_(::cuda::std::ranges::begin(__parent.__base_))
    {}

  public:
    using iterator_concept = input_iterator_tag;
    using difference_type  = range_difference_t<_View>;
    using value_type       = range_value_t<_View>;

    _CCCL_HIDE_FROM_ABI __iterator(__iterator&&)            = default;
    _CCCL_HIDE_FROM_ABI __iterator& operator=(__iterator&&) = default;

    [[nodiscard]] _CCCL_API constexpr const _Iter& base() const& noexcept
    {
      return __current_;
    }

    [[nodiscard]] _CCCL_API constexpr _Iter base() && noexcept(is_nothrow_move_constructible_v<_Iter>)
    {
      return ::cuda::std::move(__current_);
    }

    [[nodiscard]] _CCCL_API constexpr _Reference& operator*() const
    {
      auto& __cache = __parent_->__cache_;
      if constexpr (is_reference_v<_Reference>)
      {
        if (!__cache.__has_value())
        {
          // Name the result to take its address even when the iterator returns an rvalue reference.
          auto&& __value = *__current_;
          __cache.__emplace(::cuda::std::addressof(__value));
        }
        return **__cache;
      }
      else
      {
        if (!__cache.__has_value())
        {
          // Construct the value directly in the cache, including for immovable prvalues.
          __cache.__emplace_from([this]() -> _Reference {
            return *__current_;
          });
        }
        return *__cache;
      }
    }

    _CCCL_API constexpr __iterator& operator++() noexcept(noexcept(++__current_))
    {
      __parent_->__cache_.__reset();
      ++__current_;
      return *this;
    }

    _CCCL_API constexpr void operator++(int) noexcept(noexcept(++__current_))
    {
      ++*this;
    }

    // Iterator customizations act on the underlying iterator, independently of the cached result.
    [[nodiscard]] _CCCL_API friend constexpr range_rvalue_reference_t<_View>
    iter_move(const __iterator& __it) noexcept(noexcept(::cuda::std::ranges::iter_move(__it.__current_)))
    {
      return ::cuda::std::ranges::iter_move(__it.__current_);
    }

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(indirectly_swappable<iterator_t<_View2>>)
    _CCCL_API friend constexpr void iter_swap(const __iterator& __x, const __iterator& __y) noexcept(
      noexcept(::cuda::std::ranges::iter_swap(__x.__current_, __y.__current_)))
    {
      ::cuda::std::ranges::iter_swap(__x.__current_, __y.__current_);
    }
  };

  class __sentinel
  {
    friend class cache_latest_view;

    _Sent __end_ = _Sent();

    _CCCL_API constexpr explicit __sentinel(cache_latest_view& __parent) noexcept(
      noexcept(::cuda::std::ranges::end(__parent.__base_)))
        : __end_(::cuda::std::ranges::end(__parent.__base_))
    {}

  public:
    _CCCL_HIDE_FROM_ABI __sentinel() = default;

    [[nodiscard]] _CCCL_API constexpr _Sent base() const noexcept(is_nothrow_copy_constructible_v<_Sent>)
    {
      return __end_;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, const __sentinel& __y) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Sent>)
    {
      return __x.base() == __y.__end_;
    }

#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __sentinel& __x, const __iterator& __y) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Sent>)
    {
      return __y == __x;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, const __sentinel& __y) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Sent>)
    {
      return !(__x == __y);
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __sentinel& __x, const __iterator& __y) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Sent>)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr range_difference_t<_View>
    operator-(const __iterator& __x, const __sentinel& __y)
    {
      return __x.base() - __y.__end_;
    }

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(sized_sentinel_for<sentinel_t<_View2>, iterator_t<_View2>>)
    [[nodiscard]] _CCCL_API friend constexpr range_difference_t<_View>
    operator-(const __sentinel& __x, const __iterator& __y)
    {
      return __x.__end_ - __y.base();
    }
  };

  //! @brief Value-initializes the underlying view with an empty cache.
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(default_initializable<_View2>)
  _CCCL_API constexpr cache_latest_view() noexcept(is_nothrow_default_constructible_v<_View2>)
      : __base_()
  {}

  //! @brief Constructs a view over @c __base with an empty cache.
  _CCCL_API constexpr explicit cache_latest_view(_View __base) noexcept(is_nothrow_move_constructible_v<_View>)
      : __base_(::cuda::std::move(__base))
  {}

  //! @brief Returns a copy of the underlying view.
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(copy_constructible<_View2>)
  [[nodiscard]] _CCCL_API constexpr _View base() const& noexcept(is_nothrow_copy_constructible_v<_View2>)
  {
    return __base_;
  }

  //! @brief Moves out the underlying view.
  [[nodiscard]] _CCCL_API constexpr _View base() && noexcept(is_nothrow_move_constructible_v<_View>)
  {
    return ::cuda::std::move(__base_);
  }

  //! @brief Returns an input iterator to the first element.
  [[nodiscard]] _CCCL_API constexpr __iterator begin() noexcept(noexcept(__iterator(*this)))
  {
    return __iterator(*this);
  }

  //! @brief Returns a sentinel for the end of the underlying view.
  [[nodiscard]] _CCCL_API constexpr __sentinel end() noexcept(noexcept(__sentinel(*this)))
  {
    return __sentinel(*this);
  }

  //! @brief Returns the size of the underlying view, when available.
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<_View2>)
  [[nodiscard]] _CCCL_API constexpr range_size_t<_View2> size() noexcept(noexcept(::cuda::std::ranges::size(__base_)))
  {
    return ::cuda::std::ranges::size(__base_);
  }

  //! @brief Returns the size of the const underlying view, when available.
  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr range_size_t<const _View2> size() const
    noexcept(noexcept(::cuda::std::ranges::size(__base_)))
  {
    return ::cuda::std::ranges::size(__base_);
  }
};

template <class _Range>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES cache_latest_view(_Range&&) -> cache_latest_view<ranges::views::all_t<_Range>>;

_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(cache_latest_view)

template <class _View>
inline constexpr size_t __static_size_v<cache_latest_view<_View>> = __static_size_v<_View>;

// A const cache_latest_view has no begin() or end(), even when size() is available.
template <class _View>
inline constexpr size_t __static_size_v<const cache_latest_view<_View>> = dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS

_CCCL_BEGIN_NAMESPACE_CPO(__cache_latest)

// Applying cache_latest to a cache_latest_view selects the copy deduction candidate.
template <class _View>
inline constexpr bool __is_cache_latest_view = false;

template <class _View>
inline constexpr bool __is_cache_latest_view<cache_latest_view<_View>> = true;

struct __fn : __range_adaptor_closure<__fn>
{
  template <class _Range,
            class _View   = all_t<_Range>,
            class _Result = conditional_t<__is_cache_latest_view<_View>, _View, cache_latest_view<_View>>>
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Range&& __range) noexcept(noexcept(_Result(::cuda::std::forward<_Range>(__range))))
    -> decltype(_Result(::cuda::std::forward<_Range>(__range)))
  {
    return _Result(::cuda::std::forward<_Range>(__range));
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Caches the last dereferenced element of an input range.
_CCCL_GLOBAL_CONSTANT auto cache_latest = __cache_latest::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_CACHE_LATEST_VIEW_H
