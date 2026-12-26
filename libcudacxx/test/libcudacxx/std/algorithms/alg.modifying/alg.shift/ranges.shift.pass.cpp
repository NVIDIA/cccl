//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <algorithm>

#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "MoveOnly.h"
#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;

static_assert(__cccl_lib_shift >= 202202L);

template <class Shift>
TEST_FUNC constexpr void test_constraints()
{
  static_assert(cuda::std::is_invocable_v<Shift, int*, int*, int>);
  static_assert(!cuda::std::is_invocable_v<Shift, const int*, const int*, int>);
  static_assert(!cuda::std::is_invocable_v<Shift, int*, long*, int>);
  using Input = cpp17_input_iterator<int*>;
  static_assert(!cuda::std::is_invocable_v<Shift, Input, sentinel_wrapper<Input>, int>);
  static_assert(!cuda::std::is_invocable_v<Shift, ranges::subrange<Input, sentinel_wrapper<Input>>, int>);
  static_assert(!cuda::std::is_invocable_v<Shift, const int (&)[3], int>);
  static_assert(cuda::std::is_same_v<cuda::std::invoke_result_t<Shift, int (&)[3], int>, ranges::subrange<int*>>);
}

template <class T, class Iter, class Sent = Iter>
TEST_FUNC constexpr void test_shifts()
{
  for (int size = 0; size <= 7; ++size)
  {
    for (int n = 0; n <= size + 1; ++n)
    {
      int offset = n < size ? n : size;
      for (int use_range = 0; use_range < 2; ++use_range)
      {
        T left[]  = {1, 2, 3, 4, 5, 6, 7};
        T right[] = {1, 2, 3, 4, 5, 6, 7};
        Iter lb(left);
        Sent le{Iter(left + size)};
        Iter rb(right);
        Sent re{Iter(right + size)};
        auto l =
          use_range ? ranges::shift_left(ranges::subrange<Iter, Sent>{lb, le}, n) : ranges::shift_left(lb, le, n);
        auto r =
          use_range ? ranges::shift_right(ranges::subrange<Iter, Sent>{rb, re}, n) : ranges::shift_right(rb, re, n);
        static_assert(cuda::std::is_same_v<decltype(l), ranges::subrange<Iter>>);
        static_assert(cuda::std::is_same_v<decltype(r), ranges::subrange<Iter>>);
        assert(l.begin() == lb && l.end() == Iter(left + (size - offset)));
        assert(r.begin() == Iter(right + offset) && r.end() == Iter(right + size));
        for (int i = 0; i < size - offset; ++i)
        {
          assert(left[i] == T(i + n + 1));
          assert(right[i + n] == T(i + 1));
        }
        // An excessive shift changes nothing, and no shift may touch the suffix outside the range.
        for (int i = n >= size ? 0 : size; i < 7; ++i)
        {
          assert(left[i] == T(i + 1) && right[i] == T(i + 1));
        }
      }
    }
  }
}

// Count moves and swaps through the ranges customization points, not through the element type.
struct tracked_iterator
{
  using iterator_concept  = cuda::std::forward_iterator_tag;
  using iterator_category = cuda::std::input_iterator_tag;
  using value_type        = int;
  using difference_type   = int;
  using pointer           = int*;
  using reference         = int&;

  int* ptr        = nullptr;
  int* operations = nullptr;

  TEST_FUNC constexpr int& operator*() const
  {
    return *ptr;
  }
  TEST_FUNC constexpr tracked_iterator& operator++()
  {
    ++ptr;
    return *this;
  }
  TEST_FUNC constexpr tracked_iterator operator++(int)
  {
    auto old = *this;
    ++*this;
    return old;
  }
  TEST_FUNC friend constexpr bool operator==(tracked_iterator a, tracked_iterator b)
  {
    return a.ptr == b.ptr;
  }
  TEST_FUNC friend constexpr bool operator!=(tracked_iterator a, tracked_iterator b)
  {
    return !(a == b);
  }
  TEST_FUNC friend constexpr int&& iter_move(tracked_iterator a)
  {
    ++*a.operations;
    return cuda::std::move(*a);
  }
  TEST_FUNC friend constexpr void iter_swap(tracked_iterator a, tracked_iterator b)
  {
    ++*a.operations;
    cuda::std::swap(*a, *b);
  }
};

TEST_FUNC constexpr bool test()
{
  test_constraints<decltype(ranges::shift_left)>();
  test_constraints<decltype(ranges::shift_right)>();
  test_shifts<MoveOnly, forward_iterator<MoveOnly*>, sentinel_wrapper<forward_iterator<MoveOnly*>>>();
  test_shifts<MoveOnly, bidirectional_iterator<MoveOnly*>, sentinel_wrapper<bidirectional_iterator<MoveOnly*>>>();
  test_shifts<int, random_access_iterator<int*>, sized_sentinel<random_access_iterator<int*>>>();
  test_shifts<int, int*>();

  [[maybe_unused]] auto l = ranges::shift_left(cuda::std::array<int, 3>{}, 1);
  [[maybe_unused]] auto r = ranges::shift_right(cuda::std::array<int, 3>{}, 1);
  static_assert(cuda::std::is_same_v<decltype(l), ranges::dangling>);
  static_assert(cuda::std::is_same_v<decltype(r), ranges::dangling>);

  {
    int a[]    = {1, 2, 3, 4, 5};
    int moves  = 0;
    auto first = adl::Iterator::TrackMoves(a, moves);
    auto last  = adl::Iterator::TrackMoves(a + 5, moves);
    ranges::shift_left(first, last, 2);
    assert(moves == 3 && a[0] == 3 && a[2] == 5);
    ranges::shift_right(first, last, 2);
    assert(moves == 6 && a[2] == 3 && a[4] == 5);
  }
  for (int n = 0; n <= 6; ++n)
  {
    int a[]        = {1, 2, 3, 4, 5};
    int operations = 0;
    ranges::shift_right(tracked_iterator{a, &operations}, tracked_iterator{a + 5, &operations}, n);
    assert(operations == (n > 0 && n < 5 ? 5 - n : 0));
  }
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  // Volatile accesses must not be replaced with a bulk memory copy.
  volatile int a[] = {1, 2, 3};
  ranges::shift_left(a, 1);
  assert(a[0] == 2 && a[1] == 3);
  ranges::shift_right(a, 1);
  assert(a[1] == 2 && a[2] == 3);
  return 0;
}
