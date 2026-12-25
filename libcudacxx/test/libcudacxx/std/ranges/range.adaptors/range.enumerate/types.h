//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

#ifndef TEST_STD_RANGES_RANGE_ADAPTORS_RANGE_ENUMERATE_TYPES_H
#define TEST_STD_RANGES_RANGE_ADAPTORS_RANGE_ENUMERATE_TYPES_H

#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/ranges>
#include <cuda/std/tuple>

#include "test_iterators.h"
#include "test_macros.h"

// Types

template <typename T, typename DifferenceT = cuda::std::ptrdiff_t>
using ValueType = cuda::std::tuple<DifferenceT, T>;

struct RangeView : cuda::std::ranges::view_base
{
  using Iterator = cpp20_input_iterator<int*>;
  using Sentinel = sentinel_wrapper<Iterator>;

  template <class It,
            cuda::std::enable_if_t<cuda::std::contiguous_iterator<It>, int>                   = 0,
            cuda::std::enable_if_t<cuda::std::same_as<cuda::std::iter_value_t<It>, int>, int> = 0>
  TEST_FUNC constexpr explicit RangeView(It b, It e)
      : begin_(cuda::std::to_address(b))
      , end_(cuda::std::to_address(e))
  {}
  TEST_FUNC constexpr RangeView(RangeView const& other)
      : begin_(other.begin_)
      , end_(other.end_)
      , wasCopyInitialized(true)
  {}
  TEST_FUNC constexpr RangeView(RangeView&& other)
      : begin_(other.begin_)
      , end_(other.end_)
      , wasMoveInitialized(true)
  {}
  RangeView& operator=(RangeView const&) = default;
  RangeView& operator=(RangeView&&)      = default;

  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end() const
  {
    return end_;
  }

  int* begin_;
  int* end_;

  bool wasCopyInitialized = false;
  bool wasMoveInitialized = false;
};

static_assert(cuda::std::ranges::__range_with_movable_references<RangeView>);
static_assert(cuda::std::ranges::view<RangeView>);

struct MinimalDefaultConstructedView : cuda::std::ranges::view_base
{
  MinimalDefaultConstructedView() = default;

  TEST_FUNC forward_iterator<int*> begin() const;
  TEST_FUNC sentinel_wrapper<forward_iterator<int*>> end() const;
};

static_assert(cuda::std::ranges::view<MinimalDefaultConstructedView>);

template <class Iterator, class Sentinel = Iterator>
struct MinimalView : cuda::std::ranges::view_base
{
  TEST_FUNC constexpr explicit MinimalView(Iterator it, Sentinel sent)
      : it_(base(cuda::std::move(it)))
      , sent_(base(cuda::std::move(sent)))
  {}

  MinimalView(const MinimalView&)            = default;
  MinimalView& operator=(const MinimalView&) = default;

  MinimalView(MinimalView&&)            = default;
  MinimalView& operator=(MinimalView&&) = default;

  TEST_FUNC constexpr Iterator begin() const
  {
    return Iterator(it_);
  }
  TEST_FUNC constexpr Sentinel end() const
  {
    return Sentinel(sent_);
  }

private:
  decltype(base(cuda::std::declval<Iterator>())) it_;
  decltype(base(cuda::std::declval<Sentinel>())) sent_;
};

static_assert(cuda::std::ranges::view<MinimalView<random_access_iterator<int*>>>);
static_assert(
  cuda::std::ranges::view<MinimalView<cpp17_input_iterator<int*>, sentinel_wrapper<cpp17_input_iterator<int*>>>>);

struct NotInvocable
{};

static_assert(!cuda::std::invocable<NotInvocable>);

struct NotAView
{};

static_assert(!cuda::std::ranges::view<NotAView>);

struct NotAViewRange
{
  using Iterator = cpp20_input_iterator<int*>;
  using Sentinel = sentinel_wrapper<Iterator>;

  NotAViewRange() = default;
  TEST_FUNC constexpr explicit NotAViewRange(int* b, int* e)
      : begin_(b)
      , end_(e)
  {}
  constexpr NotAViewRange(NotAViewRange const& other) = default;
  constexpr NotAViewRange(NotAViewRange&& other)      = default;
  NotAViewRange& operator=(NotAViewRange const&)      = default;
  NotAViewRange& operator=(NotAViewRange&&)           = default;

  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end() const
  {
    return end_;
  }

  // Initialized so that default construction is valid in a C++17 constant expression.
  int* begin_ = nullptr;
  int* end_   = nullptr;
};

static_assert(cuda::std::ranges::range<NotAViewRange>);
static_assert(!cuda::std::ranges::view<NotAViewRange>);

template <bool IsNoexcept>
class MaybeNoexceptIterMoveInputIterator
{
  int* it_;

public:
  using iterator_category = cuda::std::input_iterator_tag;
  using value_type        = int;
  using difference_type   = typename cuda::std::iterator_traits<int*>::difference_type;
  using pointer           = int*;
  using reference         = int&;

  MaybeNoexceptIterMoveInputIterator() = default;
  TEST_FUNC explicit constexpr MaybeNoexceptIterMoveInputIterator(int* it)
      : it_(it)
  {}

  TEST_FUNC friend constexpr decltype(auto) iter_move(const MaybeNoexceptIterMoveInputIterator& it) noexcept(IsNoexcept)
  {
    return cuda::std::ranges::iter_move(it.it_);
  }

  TEST_FUNC friend constexpr int* base(const MaybeNoexceptIterMoveInputIterator& i)
  {
    return i.it_;
  }

  TEST_FUNC constexpr reference operator*() const
  {
    return *it_;
  }
  TEST_FUNC constexpr MaybeNoexceptIterMoveInputIterator& operator++()
  {
    ++it_;
    return *this;
  }
  TEST_FUNC constexpr MaybeNoexceptIterMoveInputIterator operator++(int)
  {
    MaybeNoexceptIterMoveInputIterator tmp(*this);
    ++(*this);
    return tmp;
  }
};

template <class Iterator, class Sentinel = Iterator>
struct MinimalRange
{
  TEST_FUNC constexpr explicit MinimalRange(Iterator it, Sentinel sent)
      : it_(base(cuda::std::move(it)))
      , sent_(base(cuda::std::move(sent)))
  {}

  MinimalRange(const MinimalRange&)            = default;
  MinimalRange& operator=(const MinimalRange&) = default;

  MinimalRange(MinimalRange&&)            = default;
  MinimalRange& operator=(MinimalRange&&) = default;

  TEST_FUNC constexpr Iterator begin() const
  {
    return Iterator(it_);
  }
  TEST_FUNC constexpr Sentinel end() const
  {
    return Sentinel(sent_);
  }

private:
  decltype(base(cuda::std::declval<Iterator>())) it_;
  decltype(base(cuda::std::declval<Sentinel>())) sent_;
};

static_assert(cuda::std::ranges::range<MinimalRange<random_access_iterator<int*>>>);
static_assert(
  cuda::std::ranges::range<MinimalRange<random_access_iterator<int*>, sentinel_wrapper<random_access_iterator<int*>>>>);

#endif // TEST_STD_RANGES_RANGE_ADAPTORS_RANGE_ENUMERATE_TYPES_H
