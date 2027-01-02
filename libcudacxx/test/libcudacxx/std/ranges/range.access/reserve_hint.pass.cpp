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
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
using hint       = decltype(ranges::reserve_hint);

struct unsized
{
  TEST_FUNC constexpr forward_iterator<int*> begin() const
  {
    return forward_iterator<int*>(nullptr);
  }
  TEST_FUNC constexpr forward_iterator<int*> end() const
  {
    return forward_iterator<int*>(nullptr);
  }
};

struct approximate : unsized
{
  int count = 5;
  TEST_FUNC constexpr int& reserve_hint() & noexcept
  {
    return count;
  }
  TEST_FUNC friend constexpr int reserve_hint(approximate&)
  {
    return 12;
  }
};

struct exact : approximate
{
  TEST_FUNC constexpr unsigned size() const
  {
    return 0;
  }
};

struct adl_only : unsized
{
  TEST_FUNC constexpr bool reserve_hint() const
  {
    return false;
  }
  TEST_FUNC friend constexpr long reserve_hint(const adl_only&) noexcept
  {
    return 7;
  }
};

struct invalid : unsized
{
  TEST_FUNC friend constexpr double reserve_hint(invalid&)
  {
    return 1.5;
  }
};

struct non_range
{
  TEST_FUNC constexpr short reserve_hint() &
  {
    return 4;
  }
};

static_assert(!cuda::std::is_invocable_v<hint, unsized>);
static_assert(!cuda::std::is_invocable_v<hint, invalid>);
static_assert(!cuda::std::is_invocable_v<hint, int>);
static_assert(!cuda::std::is_invocable_v<hint, int[]>);
static_assert(!ranges::approximately_sized_range<non_range>);
static_assert(!ranges::approximately_sized_range<const approximate>);
static_assert(ranges::approximately_sized_range<approximate>);
static_assert(!ranges::sized_range<approximate>);
static_assert(ranges::approximately_sized_range<const adl_only>);
static_assert(ranges::sized_range<exact>);
static_assert(ranges::approximately_sized_range<exact>);
static_assert(cuda::std::is_nothrow_invocable_v<hint, approximate>);
static_assert(cuda::std::is_nothrow_invocable_v<hint, adl_only>);
static_assert(!cuda::std::is_nothrow_invocable_v<hint, exact>);
static_assert(cuda::std::is_same_v<cuda::std::invoke_result_t<hint, approximate>, int>);
static_assert(cuda::std::is_same_v<cuda::std::invoke_result_t<hint, exact>, unsigned>);
static_assert(cuda::std::is_same_v<cuda::std::invoke_result_t<hint, adl_only>, long>);

#if TEST_STD_VER >= 2020
template <ranges::approximately_sized_range Range>
TEST_FUNC constexpr int rank_range(Range&)
{
  return 1;
}
template <ranges::sized_range Range>
TEST_FUNC constexpr int rank_range(Range&)
{
  return 2;
}
#endif // TEST_STD_VER >= 2020

TEST_FUNC constexpr bool test()
{
  int values[3] = {};
  assert(ranges::reserve_hint(values) == 3);
  assert(ranges::reserve_hint(cuda::std::move(values)) == 3);
  assert(ranges::reserve_hint(non_range{}) == 4);
  assert(ranges::reserve_hint(approximate{}) == 5);
  assert(ranges::reserve_hint(exact{}) == 0);
  assert(ranges::reserve_hint(adl_only{}) == 7);
#if TEST_STD_VER >= 2020
  // sized_range must subsume approximately_sized_range.
  assert(rank_range(values) == 2);
#endif // TEST_STD_VER >= 2020
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
