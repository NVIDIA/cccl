//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// The underlying drop and take adaptors use non-tile variables.

// cuda::std::views::slice

#include <cuda/std/array>
#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/ranges>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

struct ExplicitIndex
{
  TEST_FUNC explicit operator cuda::std::ptrdiff_t() const;
};

struct Index
{
  int value;
  int* conversions;

  friend int operator-(Index, Index) = delete;

  TEST_FUNC constexpr operator cuda::std::ptrdiff_t() &&
  {
    ++*conversions;
    return value;
  }
};

struct CopyOnly
{
  int value;

  TEST_FUNC constexpr explicit CopyOnly(int n)
      : value(n)
  {}
  CopyOnly(const CopyOnly&) = default;
  CopyOnly(CopyOnly&&)      = delete;

  TEST_FUNC constexpr operator int() const
  {
    return value;
  }
};

using Slice = decltype(views::slice);
using Array = int[5];
static_assert(__cccl_lib_ranges_slice == 202611L);
static_assert(cuda::std::same_as<Slice, decltype(ranges::views::slice)>);
static_assert(!cuda::std::is_invocable_v<Slice, int, int, int>);
static_assert(!cuda::std::is_invocable_v<Slice, Array&&, int, int>);
static_assert(!cuda::std::is_invocable_v<Slice, Array&, ExplicitIndex, int>);
static_assert(!cuda::std::is_invocable_v<Slice, Array&, int, ExplicitIndex>);
static_assert(!cuda::std::is_invocable_v<decltype(views::slice(ExplicitIndex{}, 1)), Array&>);
static_assert(!cuda::std::is_invocable_v<decltype(views::slice(1, ExplicitIndex{})), Array&>);
static_assert(!cuda::std::is_invocable_v<Slice, CopyOnly, int>);
static_assert(!cuda::std::is_invocable_v<Slice, int, CopyOnly>);
static_assert(cuda::std::is_nothrow_invocable_v<Slice, CopyOnly&, CopyOnly&>);
static_assert(cuda::std::is_nothrow_invocable_v<Slice, ranges::empty_view<int>, int, int>);
static_assert(!cuda::std::is_nothrow_invocable_v<Slice, ranges::empty_view<int>, Index, int>);
static_assert(!cuda::std::is_nothrow_invocable_v<Slice, ranges::empty_view<int>, int, Index>);

TEST_FUNC constexpr bool test()
{
  int values[] = {0, 1, 2, 3, 4};
  {
    auto result    = views::slice(values, 1u, 4);
    using Expected = ranges::take_view<ranges::drop_view<ranges::ref_view<Array>>>;
    static_assert(cuda::std::same_as<decltype(result), Expected>);
    static_assert(ranges::borrowed_range<decltype(result)>);
    assert(result.begin() == values + 1);
    assert(result.end() == values + 4);
    assert(result.size() == 3);
    assert(result.base().size() == 4);

    assert(views::slice(values, 0, 5).size() == 5);
    assert(views::slice(values, 2, 2).empty());
    assert(views::slice(values, 5, 8).empty());
    assert(views::slice(values, 8, 9).empty());
    assert(views::slice(views::empty<int>, 1, 2).empty());
  }

  {
    auto result = cuda::std::span<int, 5>{values} | views::slice(3, 12);
    static_assert(cuda::std::same_as<decltype(result), cuda::std::span<int>>);
    assert(result.data() == values + 3);
    assert(result.size() == 2);
    result[0] = 42;
    assert(values[3] == 42);
  }

  {
    auto pipeline = views::drop(1) | views::slice(1, 4) | views::take(2);
    auto result   = pipeline(cuda::std::array<int, 4>{4, 5, 6, 7});
    assert(result.size() == 2);
    assert(result[0] == 6);
    assert(result[1] == 7);
  }

  {
    // Bound indices are stored by value until the range supplies its difference type.
    CopyOnly first{1};
    CopyOnly last{4};
    auto slice  = views::slice(first, last);
    first.value = 2;
    last.value  = 3;
    assert(slice(values).size() == 3);
    assert((values | slice).begin() == values + 1);
  }

  {
    int starts = 0;
    int stops  = 0;
    auto slice = views::slice(Index{1, &starts}, Index{3, &stops});
    static_assert(!cuda::std::is_invocable_v<decltype(slice)&, Array&>);
    assert(starts == 0 && stops == 0);
    auto result = values | cuda::std::move(slice);
    assert(starts == 1 && stops == 1);
    assert(result.begin() == values + 1);
    assert(result.end() == values + 3);
  }

  {
    using Iter = cpp17_input_iterator<int*>;
    using Sent = sentinel_wrapper<Iter>;
    ranges::subrange input{Iter{values}, Sent{Iter{values + 3}}};
    auto result = input | views::slice(1, 8);
    static_assert(ranges::input_range<decltype(result)> && !ranges::forward_range<decltype(result)>);
    static_assert(!ranges::sized_range<decltype(result)>);
    auto it = result.begin();
    assert(*it == 1);
    ++it;
    assert(*it == 2);
    ++it;
    assert(it == result.end());
  }
  return true;
}

// An unbounded iota uses drop_view's cache, which needs constexpr construction in C++20.
TEST_FUNC TEST_CONSTEXPR_CXX20 bool test_unbounded()
{
  auto result  = views::iota(0) | views::slice(50, 60);
  int expected = 50;
  for (int i : result)
  {
    assert(i == expected);
    ++expected;
  }
  assert(expected == 60);
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  test_unbounded();
#if TEST_STD_VER >= 2020
  static_assert(test_unbounded());
#endif
  return 0;
}
