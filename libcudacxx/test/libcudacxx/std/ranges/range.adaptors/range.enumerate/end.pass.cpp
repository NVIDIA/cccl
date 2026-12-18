//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// <ranges>

// class enumerate_view

// constexpr auto end() requires (!simple-view<V>);
// constexpr auto end() const requires range-with-movable-references<const V>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"
#include "types.h"

// begin() and end() return different iterator types when const, so this view is not a simple-view.
struct NonSimpleSizedCommonView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;

  TEST_FUNC constexpr NonSimpleSizedCommonView(int* b, int* e)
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
static_assert(!cuda::std::ranges::__simple_view<NonSimpleSizedCommonView>);

TEST_FUNC constexpr bool test()
{
  int buff[] = {1, 2, 3, 4, 5, 6, 7, 8};

  // Check the return type of .end()
  {
    RangeView range(buff, buff + 1);

    cuda::std::ranges::enumerate_view view(range);
    using Iterator = cuda::std::ranges::iterator_t<decltype(view)>;
    static_assert(cuda::std::same_as<Iterator, decltype(view.end())>);
    using Sentinel = cuda::std::ranges::sentinel_t<decltype(view)>;
    static_assert(cuda::std::same_as<Sentinel, decltype(view.end())>);
  }

  // Check the return type of .end() const
  {
    RangeView range(buff, buff + 1);

    const cuda::std::ranges::enumerate_view view(range);
    using Iterator = cuda::std::ranges::iterator_t<decltype(view)>;
    static_assert(cuda::std::same_as<Iterator, decltype(view.end())>);
    using Sentinel = cuda::std::ranges::sentinel_t<decltype(view)>;
    static_assert(cuda::std::same_as<Sentinel, decltype(view.end())>);
  }

  // end() over an empty range
  {
    RangeView range(buff, buff);

    cuda::std::ranges::enumerate_view view(range);

    auto it = view.end();
    assert(base(it.base()) == buff);
    assert(it == view.end());

    auto constIt = cuda::std::as_const(view).end();
    assert(base(constIt.base()) == buff);
    assert(constIt == cuda::std::as_const(view).end());
  }

  // end() const over an empty range
  {
    RangeView range(buff, buff);

    const cuda::std::ranges::enumerate_view view(range);

    auto it = view.end();
    assert(base(it.base()) == buff);
    assert(it == view.end());

    auto constIt = cuda::std::as_const(view).end();
    assert(base(constIt.base()) == buff);
    assert(constIt == cuda::std::as_const(view).end());
  }

  // end() over an 1-element range
  {
    RangeView range(buff, buff + 1);

    cuda::std::ranges::enumerate_view view(range);

    auto it = view.end();
    assert(base(it.base()) == buff + 1);

    auto constIt = cuda::std::as_const(view).end();
    assert(base(constIt.base()) == buff + 1);
  }

  // end() over an N-element range
  {
    RangeView range(buff, buff + 8);

    cuda::std::ranges::enumerate_view view(range);

    auto it = view.end();
    assert(base(it.base()) == buff + 8);

    auto constIt = cuda::std::as_const(view).end();
    assert(base(constIt.base()) == buff + 8);
  }

  // A forward, common, sized base makes end() an iterator whose index is the size.
  {
    cuda::std::ranges::enumerate_view view(NonSimpleSizedCommonView(buff, buff + 8));
    using Iterator      = cuda::std::ranges::iterator_t<decltype(view)>;
    using ConstIterator = cuda::std::ranges::iterator_t<const decltype(view)>;
    static_assert(!cuda::std::same_as<Iterator, ConstIterator>);
    static_assert(cuda::std::same_as<Iterator, decltype(view.end())>);
    static_assert(cuda::std::same_as<ConstIterator, decltype(cuda::std::as_const(view).end())>);

    auto it = view.end();
    assert(it.base() == buff + 8);
    assert(it.index() == 8);

    auto constIt = cuda::std::as_const(view).end();
    assert(constIt.base() == buff + 8);
    assert(constIt.index() == 8);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
