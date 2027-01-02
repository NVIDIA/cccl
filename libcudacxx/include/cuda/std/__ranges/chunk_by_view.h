//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_CHUNK_BY_VIEW_H
#define _CUDA_STD___RANGES_CHUNK_BY_VIEW_H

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
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/default_sentinel.h>
#include <cuda/std/__iterator/iterator_tag.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/movable_box.h>
#include <cuda/std/__ranges/non_propagating_cache.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/size.h>
#include <cuda/std/__ranges/subrange.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/enable_if.h> // IWYU pragma: keep
#include <cuda/std/__type_traits/is_comparable.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_copy_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_default_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__type_traits/is_object.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/in_place.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/cstddef>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

//! @brief A view that starts a new subrange whenever a predicate rejects a pair of adjacent elements.
#if _CCCL_HAS_CONCEPTS()
template <forward_range _View, indirect_binary_predicate<iterator_t<_View>, iterator_t<_View>> _Pred>
  requires view<_View> && is_object_v<_Pred>
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View,
          class _Pred,
          enable_if_t<forward_range<_View>, int>                                                   = 0,
          enable_if_t<view<_View>, int>                                                            = 0,
          enable_if_t<indirect_binary_predicate<_Pred, iterator_t<_View>, iterator_t<_View>>, int> = 0,
          enable_if_t<is_object_v<_Pred>, int>                                                     = 0>
#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^
class chunk_by_view : public view_interface<chunk_by_view<_View, _Pred>>
{
  using _Iter _CCCL_NODEBUG = iterator_t<_View>;

  _CCCL_NO_UNIQUE_ADDRESS _View __base_;
  _CCCL_NO_UNIQUE_ADDRESS __movable_box<_Pred> __pred_;
  // Cache the end of the first chunk for amortized constant-time begin().
  __non_propagating_cache<_Iter> __cached_next_;

  [[nodiscard]] _CCCL_API constexpr _Iter __find_next(_Iter __current)
  {
    const auto __last = ::cuda::std::ranges::end(__base_);
    if (__current == __last)
    {
      return __current;
    }

    auto __next = __current;
    while (++__next != __last)
    {
      if (!::cuda::std::invoke(*__pred_, *__current, *__next))
      {
        break;
      }
      __current = __next;
    }
    return __next;
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(bidirectional_range<_View2>)
  [[nodiscard]] _CCCL_API constexpr _Iter __find_prev(_Iter __current)
  {
    const auto __first = ::cuda::std::ranges::begin(__base_);
    _CCCL_ASSERT(__current != __first, "Cannot decrement the begin iterator of a chunk_by_view");

    // Walk backwards but keep the predicate arguments in their original order.
    --__current;
    auto __prev = __current;
    while (__current != __first)
    {
      --__prev;
      if (!::cuda::std::invoke(*__pred_, *__prev, *__current))
      {
        break;
      }
      __current = __prev;
    }
    return __current;
  }

public:
  // Like filter_view, expose the iterator type for compilers that reject decltype(view.end()) otherwise.
  class __iterator
  {
    friend class chunk_by_view;

    chunk_by_view* __parent_ = nullptr;
    _Iter __current_{};
    _Iter __next_{};

    _CCCL_API constexpr __iterator(chunk_by_view& __parent, _Iter __current, _Iter __next) noexcept(
      is_nothrow_move_constructible_v<_Iter>)
        : __parent_(::cuda::std::addressof(__parent))
        , __current_(::cuda::std::move(__current))
        , __next_(::cuda::std::move(__next))
    {}

  public:
    using value_type        = subrange<_Iter>;
    using difference_type   = range_difference_t<_View>;
    using iterator_category = input_iterator_tag;
    using iterator_concept =
      conditional_t<bidirectional_range<_View>, bidirectional_iterator_tag, forward_iterator_tag>;

    _CCCL_HIDE_FROM_ABI constexpr __iterator() = default;

    [[nodiscard]] _CCCL_API constexpr value_type operator*() const
    {
      _CCCL_ASSERT(__current_ != __next_, "Cannot dereference the end iterator of a chunk_by_view");
      return {__current_, __next_};
    }

    _CCCL_API constexpr __iterator& operator++()
    {
      _CCCL_ASSERT(__current_ != __next_, "Cannot increment the end iterator of a chunk_by_view");
      __current_ = __next_;
      __next_    = __parent_->__find_next(__current_);
      return *this;
    }

    _CCCL_API constexpr __iterator operator++(int)
    {
      auto __tmp = *this;
      ++*this;
      return __tmp;
    }

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(bidirectional_range<_View2>)
    _CCCL_API constexpr __iterator& operator--()
    {
      __next_    = __current_;
      __current_ = __parent_->__find_prev(__next_);
      return *this;
    }

    _CCCL_TEMPLATE(class _View2 = _View)
    _CCCL_REQUIRES(bidirectional_range<_View2>)
    _CCCL_API constexpr __iterator operator--(int)
    {
      auto __tmp = *this;
      --*this;
      return __tmp;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, const __iterator& __y) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Iter>)
    {
      return __x.__current_ == __y.__current_;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, default_sentinel_t) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Iter>)
    {
      return __x.__current_ == __x.__next_;
    }

#if _CCCL_STD_VER <= 2017
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(default_sentinel_t __x, const __iterator& __y) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Iter>)
    {
      return __y == __x;
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, const __iterator& __y) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Iter>)
    {
      return !(__x == __y);
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, default_sentinel_t __y) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Iter>)
    {
      return !(__x == __y);
    }

    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(default_sentinel_t __x, const __iterator& __y) noexcept(
      __is_cpp17_nothrow_equality_comparable_v<_Iter, _Iter>)
    {
      return !(__x == __y);
    }
#endif // _CCCL_STD_VER <= 2017
  };

  //! @brief Value-initializes the underlying view and predicate.
  _CCCL_TEMPLATE(class _View2 = _View, class _Pred2 = _Pred)
  _CCCL_REQUIRES(default_initializable<_View2> _CCCL_AND default_initializable<_Pred2>)
  _CCCL_API constexpr chunk_by_view() noexcept(is_nothrow_default_constructible_v<_View2>
                                               && is_nothrow_default_constructible_v<_Pred2>)
      : __base_()
      , __pred_()
  {}

  //! @brief Constructs a view over @c __base using @c __pred to group adjacent elements.
  _CCCL_API constexpr explicit chunk_by_view(_View __base, _Pred __pred) noexcept(
    is_nothrow_move_constructible_v<_View> && is_nothrow_constructible_v<__movable_box<_Pred>, in_place_t, _Pred&&>)
      : __base_(::cuda::std::move(__base))
      , __pred_(in_place_t{}, ::cuda::std::move(__pred))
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

  //! @brief Returns the predicate used to group adjacent elements.
  [[nodiscard]] _CCCL_API constexpr const _Pred& pred() const noexcept
  {
    return *__pred_;
  }

  //! @brief Returns an iterator to the first chunk.
  [[nodiscard]] _CCCL_API constexpr __iterator begin()
  {
    _CCCL_ASSERT(__pred_.__has_value(), "chunk_by_view requires a valid predicate before calling begin()");
    auto __first = ::cuda::std::ranges::begin(__base_);
    if (!__cached_next_.__has_value())
    {
      __cached_next_.__emplace(__find_next(__first));
    }
    return {*this, ::cuda::std::move(__first), *__cached_next_};
  }

  //! @brief Returns the past-the-end iterator for a common range, or the default sentinel otherwise.
  [[nodiscard]] _CCCL_API constexpr conditional_t<common_range<_View>, __iterator, default_sentinel_t> end()
  {
    if constexpr (common_range<_View>)
    {
      const auto __last = ::cuda::std::ranges::end(__base_);
      return {*this, __last, __last};
    }
    else
    {
      return default_sentinel;
    }
  }
};

template <class _Range, class _Pred>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES chunk_by_view(_Range&&, _Pred) -> chunk_by_view<ranges::views::all_t<_Range>, _Pred>;

_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(chunk_by_view)

// Empty and single-element ranges have no adjacent pairs to test.
template <class _View, class _Pred>
inline constexpr size_t __static_size_v<chunk_by_view<_View, _Pred>> =
  __static_size_v<_View> <= 1 ? __static_size_v<_View> : dynamic_extent;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS

_CCCL_BEGIN_NAMESPACE_CPO(__chunk_by)
struct __fn
{
  template <class _Range, class _Pred, class _Result = ::cuda::std::ranges::chunk_by_view<all_t<_Range>, decay_t<_Pred>>>
  [[nodiscard]] _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Pred&& __pred) noexcept(
    noexcept(_Result{::cuda::std::forward<_Range>(__range), ::cuda::std::forward<_Pred>(__pred)}))
    -> decltype(_Result{::cuda::std::forward<_Range>(__range), ::cuda::std::forward<_Pred>(__pred)})
  {
    return _Result{::cuda::std::forward<_Range>(__range), ::cuda::std::forward<_Pred>(__pred)};
  }

  // Deduce the closure type in the function body, where __fn is complete.
  _CCCL_TEMPLATE(class _Pred)
  _CCCL_REQUIRES(constructible_from<decay_t<_Pred>, _Pred>)
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Pred&& __pred) noexcept(is_nothrow_constructible_v<decay_t<_Pred>, _Pred>)
  {
    return ::cuda::std::ranges::__pipeable_bind_back(__fn{}, ::cuda::std::forward<_Pred>(__pred));
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Groups consecutive elements while the predicate holds for each adjacent pair.
_CCCL_GLOBAL_CONSTANT auto chunk_by = __chunk_by::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_CHUNK_BY_VIEW_H
