//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

using Iter  = cpp20_input_iterator<int*>;
using Input = ranges::subrange<Iter, sentinel_wrapper<Iter>>;
using Lazy  = decltype(views::lazy_split);
static_assert(cuda::std::is_invocable_v<Lazy, Input, int>);
static_assert(!cuda::std::is_invocable_v<Lazy, Input, int (&)[2]>);
static_assert(!cuda::std::is_invocable_v<Lazy, Input, ranges::subrange<int*>>);
static_assert(!cuda::std::is_invocable_v<Lazy, Input, Input>);

// LWG 4673: the inner iterator advances the shared input independently of the outer iterator.
TEST_FUNC constexpr bool test_first_token()
{
  int values[] = {1, 2};
  auto v       = views::lazy_split(Input{Iter{values}, sentinel_wrapper<Iter>{Iter{values + 2}}}, 0);
  auto outer   = v.begin();
  auto inner   = (*outer).begin();
  ++inner;
  assert(++inner == cuda::std::default_sentinel);
  assert(outer != v.end());
  assert(++outer == v.end());

  auto empty = views::lazy_split(Input{Iter{values}, sentinel_wrapper<Iter>{Iter{values}}}, 0);
  assert(empty.begin() == empty.end());
  return true;
}

TEST_FUNC constexpr bool test_skipped_token()
{
  int values[] = {1, 0, 2};
  auto v       = views::lazy_split(Input{Iter{values}, sentinel_wrapper<Iter>{Iter{values + 3}}}, 0);
  auto outer   = v.begin();
  assert(++outer != v.end());
  assert(++outer == v.end());
  return true;
}

TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 0, 0, 3, 0};
  auto v       = views::lazy_split(Input{Iter{values}, sentinel_wrapper<Iter>{Iter{values + 6}}}, 0);
  using View   = decltype(v);
  static_assert(ranges::input_range<View>);
  static_assert(!ranges::forward_range<View>);
  static_assert(!ranges::range<const View>);
  static_assert(!ranges::common_range<View>);
  static_assert(ranges::input_range<ranges::range_value_t<View>>);
  static_assert(!ranges::forward_range<ranges::range_value_t<View>>);
  auto outer = v.begin();
  auto inner = (*outer).begin();
  assert(*inner == 1);
  ++inner;
  assert(*inner == 2);
  // Skip the rest of the first token without exhausting its inner range.
  outer++;
  auto blank = *outer;
  assert(blank.begin() == blank.end());
  ++outer;
  auto token = *outer;
  auto last  = token.begin();
  assert(*last == 3);
  last++;
  assert(last == token.end());
  ++outer;
  assert(outer != v.end());
  assert((*outer).begin() == cuda::std::default_sentinel);
  assert(++outer == v.end());

  auto each = views::lazy_split(Input{Iter{values}, sentinel_wrapper<Iter>{Iter{values + 6}}}, views::empty<int>);
  int n     = 0;
  for (auto part : each)
  {
    auto i = part.begin();
    assert(*i == values[n]);
    assert(++i == part.end());
    ++n;
  }
  assert(n == 6);
  return true;
}

// A copyable, single-pass iterator whose destruction releases a resource.
struct tracked_input
{
  using value_type       = int;
  using difference_type  = int;
  using iterator_concept = cuda::std::input_iterator_tag;

  int* live;

  TEST_FUNC explicit tracked_input(int& count)
      : live(&count)
  {
    ++*live;
  }
  TEST_FUNC tracked_input(const tracked_input& other)
      : tracked_input(*other.live)
  {}
  TEST_FUNC tracked_input& operator=(const tracked_input&) = default;
  TEST_FUNC ~tracked_input()
  {
    --*live;
  }

  TEST_FUNC int operator*() const
  {
    return 1;
  }
  TEST_FUNC tracked_input& operator++()
  {
    return *this;
  }
  TEST_FUNC void operator++(int) {}
};

TEST_FUNC void test_repeated_begin()
{
  int live = 0;
  {
    auto base = ranges::subrange{tracked_input(live), cuda::std::unreachable_sentinel};
    auto view = views::lazy_split(base, 0);
    static_assert(!ranges::forward_range<decltype(view)>);
    (void) view.begin();
    const auto after_first = live;
    (void) view.begin();
    assert(live == after_first);
  }
  assert(live == 0);
}

int main(int, char**)
{
  test_repeated_begin();
  test_first_token();
  test_skipped_token();
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test_first_token());
  static_assert(test_skipped_token());
  static_assert(test());
#endif
  return 0;
}
