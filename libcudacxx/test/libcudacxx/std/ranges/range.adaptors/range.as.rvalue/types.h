//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef TEST_STD_RANGES_RANGE_ADAPTORS_RANGE_AS_RVALUE_TYPES_H
#define TEST_STD_RANGES_RANGE_ADAPTORS_RANGE_AS_RVALUE_TYPES_H

#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

struct SimpleView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  TEST_FUNC constexpr explicit SimpleView(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end() const
  {
    return end_;
  }
};
static_assert(cuda::std::ranges::view<SimpleView>);
static_assert(cuda::std::ranges::common_range<SimpleView>);
static_assert(cuda::std::ranges::contiguous_range<SimpleView>);

struct NonSimpleView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  TEST_FUNC constexpr explicit NonSimpleView(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  TEST_FUNC constexpr int* begin()
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end()
  {
    return end_;
  }
  TEST_FUNC constexpr const int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr const int* end() const
  {
    return end_;
  }
};
static_assert(cuda::std::ranges::view<NonSimpleView>);
static_assert(cuda::std::ranges::range<const NonSimpleView>);

struct NonConstView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  TEST_FUNC constexpr explicit NonConstView(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  TEST_FUNC constexpr int* begin()
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end()
  {
    return end_;
  }
};
static_assert(cuda::std::ranges::view<NonConstView>);
static_assert(!cuda::std::ranges::range<const NonConstView>);

// Common when non-const, but not when const.
struct NonConstCommonView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  TEST_FUNC constexpr explicit NonConstCommonView(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  TEST_FUNC constexpr int* begin()
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end()
  {
    return end_;
  }
  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr sentinel_wrapper<int*> end() const
  {
    return sentinel_wrapper<int*>(end_);
  }
};
static_assert(cuda::std::ranges::view<NonConstCommonView>);
static_assert(cuda::std::ranges::common_range<NonConstCommonView>);
static_assert(!cuda::std::ranges::common_range<const NonConstCommonView>);

// Records whether the const or the non-const begin()/end() was called.
struct CVCallView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  bool* const_called_;
  TEST_FUNC constexpr explicit CVCallView(int* b, int* e, bool* const_called)
      : begin_(b)
      , end_(e)
      , const_called_(const_called)
  {}
  TEST_FUNC constexpr int* begin()
  {
    *const_called_ = false;
    return begin_;
  }
  TEST_FUNC constexpr int* end()
  {
    *const_called_ = false;
    return end_;
  }
  TEST_FUNC constexpr int* begin() const
  {
    *const_called_ = true;
    return begin_;
  }
  TEST_FUNC constexpr int* end() const
  {
    *const_called_ = true;
    return end_;
  }
};
static_assert(cuda::std::ranges::view<CVCallView>);

// The sized and unsized views end in sentinel_wrapper, so that ranges::size cannot fall back to end - begin.
struct ConstSizedView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  bool* size_called_;
  TEST_FUNC constexpr explicit ConstSizedView(int* b, int* e, bool* size_called)
      : begin_(b)
      , end_(e)
      , size_called_(size_called)
  {}
  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr sentinel_wrapper<int*> end() const
  {
    return sentinel_wrapper<int*>(end_);
  }
  TEST_FUNC constexpr cuda::std::size_t size() const
  {
    *size_called_ = true;
    return 3;
  }
};
static_assert(cuda::std::ranges::view<ConstSizedView>);
static_assert(cuda::std::ranges::sized_range<const ConstSizedView>);

struct NonConstSizedView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  bool* size_called_;
  TEST_FUNC constexpr explicit NonConstSizedView(int* b, int* e, bool* size_called)
      : begin_(b)
      , end_(e)
      , size_called_(size_called)
  {}
  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr sentinel_wrapper<int*> end() const
  {
    return sentinel_wrapper<int*>(end_);
  }
  TEST_FUNC constexpr int size()
  {
    *size_called_ = true;
    return 5;
  }
};
static_assert(cuda::std::ranges::view<NonConstSizedView>);
static_assert(cuda::std::ranges::sized_range<NonConstSizedView>);
static_assert(!cuda::std::ranges::sized_range<const NonConstSizedView>);

struct UnsizedView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  TEST_FUNC constexpr explicit UnsizedView(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr sentinel_wrapper<int*> end() const
  {
    return sentinel_wrapper<int*>(end_);
  }
};
static_assert(cuda::std::ranges::view<UnsizedView>);
static_assert(!cuda::std::ranges::sized_range<UnsizedView>);

struct MoveOnlyView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  TEST_FUNC constexpr explicit MoveOnlyView(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  constexpr MoveOnlyView(MoveOnlyView&&)            = default;
  constexpr MoveOnlyView& operator=(MoveOnlyView&&) = default;
  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr sentinel_wrapper<int*> end() const
  {
    return sentinel_wrapper<int*>(end_);
  }
};
static_assert(cuda::std::ranges::view<MoveOnlyView>);
static_assert(!cuda::std::copyable<MoveOnlyView>);
static_assert(!cuda::std::default_initializable<MoveOnlyView>);

struct DefaultConstructibleView : cuda::std::ranges::view_base
{
  int* begin_                = nullptr;
  int* end_                  = nullptr;
  int i_                     = 23;
  DefaultConstructibleView() = default;
  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end() const
  {
    return end_;
  }
};
static_assert(cuda::std::ranges::view<DefaultConstructibleView>);
static_assert(cuda::std::default_initializable<DefaultConstructibleView>);
static_assert(cuda::std::is_nothrow_default_constructible_v<DefaultConstructibleView>);

struct NotDefaultConstructibleView : cuda::std::ranges::view_base
{
  int i_ = 23;
  // Intentionally implicit, so that as_rvalue_view<NotDefaultConstructibleView> can be constructed from an int.
  TEST_FUNC constexpr NotDefaultConstructibleView(int i)
      : i_(i)
  {}
  TEST_FUNC constexpr int* begin() const
  {
    return nullptr;
  }
  TEST_FUNC constexpr int* end() const
  {
    return nullptr;
  }
};
static_assert(cuda::std::ranges::view<NotDefaultConstructibleView>);
static_assert(!cuda::std::default_initializable<NotDefaultConstructibleView>);

struct ThrowingDefaultView : cuda::std::ranges::view_base
{
  TEST_FUNC ThrowingDefaultView() noexcept(false);
  TEST_FUNC int* begin() const;
  TEST_FUNC int* end() const;
};
static_assert(cuda::std::ranges::view<ThrowingDefaultView>);
static_assert(cuda::std::default_initializable<ThrowingDefaultView>);
static_assert(!cuda::std::is_nothrow_default_constructible_v<ThrowingDefaultView>);

template <class Iter, bool IsNoexceptCopy, bool IsNoexceptMove>
struct MaybeThrowingView : cuda::std::ranges::view_base
{
  TEST_FUNC MaybeThrowingView(const MaybeThrowingView&) noexcept(IsNoexceptCopy);
  TEST_FUNC MaybeThrowingView(MaybeThrowingView&&) noexcept(IsNoexceptMove);
  TEST_FUNC MaybeThrowingView& operator=(const MaybeThrowingView&) noexcept(IsNoexceptCopy);
  TEST_FUNC MaybeThrowingView& operator=(MaybeThrowingView&&) noexcept(IsNoexceptMove);
  TEST_FUNC Iter begin() const;
  TEST_FUNC Iter end() const;
};

template <class Iter>
using ThrowingCopyView = MaybeThrowingView<Iter, false, true>;
static_assert(cuda::std::ranges::view<ThrowingCopyView<int*>>);
static_assert(!cuda::std::is_nothrow_copy_constructible_v<ThrowingCopyView<int*>>);
static_assert(cuda::std::is_nothrow_move_constructible_v<ThrowingCopyView<int*>>);

template <class Iter>
using ThrowingMoveView = MaybeThrowingView<Iter, true, false>;
static_assert(cuda::std::ranges::view<ThrowingMoveView<int*>>);
static_assert(cuda::std::is_nothrow_copy_constructible_v<ThrowingMoveView<int*>>);
static_assert(!cuda::std::is_nothrow_move_constructible_v<ThrowingMoveView<int*>>);

// A view whose iterators already yield rvalues.
struct MoveIterView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  TEST_FUNC constexpr explicit MoveIterView(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  TEST_FUNC constexpr cuda::std::move_iterator<int*> begin() const
  {
    return cuda::std::move_iterator<int*>(begin_);
  }
  TEST_FUNC constexpr cuda::std::move_iterator<int*> end() const
  {
    return cuda::std::move_iterator<int*>(end_);
  }
};
static_assert(cuda::std::ranges::view<MoveIterView>);
static_assert(cuda::std::ranges::common_range<MoveIterView>);

struct MoveSentinelView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;
  TEST_FUNC constexpr explicit MoveSentinelView(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  TEST_FUNC constexpr cuda::std::move_iterator<int*> begin() const
  {
    return cuda::std::move_iterator<int*>(begin_);
  }
  TEST_FUNC constexpr cuda::std::move_sentinel<sentinel_wrapper<int*>> end() const
  {
    return cuda::std::move_sentinel<sentinel_wrapper<int*>>(sentinel_wrapper<int*>(end_));
  }
};
static_assert(cuda::std::ranges::view<MoveSentinelView>);
static_assert(!cuda::std::ranges::common_range<MoveSentinelView>);

// A range that is not a view and whose iterators already yield rvalues.
struct MoveIterRange
{
  TEST_FUNC constexpr cuda::std::move_iterator<int*> begin() const
  {
    return cuda::std::move_iterator<int*>{};
  }
  TEST_FUNC constexpr cuda::std::move_iterator<int*> end() const
  {
    return cuda::std::move_iterator<int*>{};
  }
};
static_assert(cuda::std::ranges::range<MoveIterRange>);
static_assert(!cuda::std::ranges::view<MoveIterRange>);

// An input iterator whose operator* returns T&&.
template <class T>
class rvalue_iterator
{
  T* it_ = nullptr;

public:
  using value_type       = T;
  using difference_type  = cuda::std::ptrdiff_t;
  using iterator_concept = cuda::std::input_iterator_tag;

  rvalue_iterator() = default;
  TEST_FUNC constexpr explicit rvalue_iterator(T* it)
      : it_(it)
  {}

  TEST_FUNC constexpr T&& operator*() const
  {
    return cuda::std::move(*it_);
  }

  TEST_FUNC constexpr rvalue_iterator& operator++()
  {
    ++it_;
    return *this;
  }

  TEST_FUNC constexpr void operator++(int)
  {
    ++it_;
  }

  TEST_FUNC friend constexpr bool operator==(const rvalue_iterator& x, const rvalue_iterator& y)
  {
    return x.it_ == y.it_;
  }
#if TEST_STD_VER <= 2017
  TEST_FUNC friend constexpr bool operator!=(const rvalue_iterator& x, const rvalue_iterator& y)
  {
    return x.it_ != y.it_;
  }
#endif // TEST_STD_VER <= 2017
};
static_assert(cuda::std::input_iterator<rvalue_iterator<int>>);
static_assert(cuda::std::sentinel_for<rvalue_iterator<int>, rvalue_iterator<int>>);
static_assert(cuda::std::same_as<cuda::std::iter_reference_t<rvalue_iterator<int>>, int&&>);
static_assert(cuda::std::same_as<cuda::std::iter_rvalue_reference_t<rvalue_iterator<int>>, int&&>);

// LWG 4083: an iterator that is not an input iterator, whose reference and rvalue reference are both int.
struct NonInputIter
{
  using difference_type = int;
  TEST_FUNC int operator*(); // non-const and no value_type, so not indirectly_readable
  TEST_FUNC NonInputIter& operator++();
  TEST_FUNC void operator++(int);
};
using NonInputSubrange = cuda::std::ranges::subrange<NonInputIter, cuda::std::unreachable_sentinel_t>;
static_assert(cuda::std::input_or_output_iterator<NonInputIter>);
static_assert(!cuda::std::input_iterator<NonInputIter>);
static_assert(cuda::std::ranges::view<NonInputSubrange>);
static_assert(cuda::std::same_as<cuda::std::ranges::range_reference_t<NonInputSubrange>,
                                 cuda::std::ranges::range_rvalue_reference_t<NonInputSubrange>>);

#endif // TEST_STD_RANGES_RANGE_ADAPTORS_RANGE_AS_RVALUE_TYPES_H
