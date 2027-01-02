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
#include <cuda/std/functional>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;

struct hinted : ranges::view_base
{
  using iter = bidirectional_iterator<int*>;
  TEST_FUNC constexpr iter begin() const
  {
    return iter(nullptr);
  }
  TEST_FUNC constexpr sentinel_wrapper<iter> end() const
  {
    return sentinel_wrapper<iter>(begin());
  }
  TEST_FUNC constexpr int reserve_hint()
  {
    return 5;
  }
  TEST_FUNC constexpr int reserve_hint() const
  {
    return 7;
  }
};

struct mutable_hint : ranges::view_base
{
  using iter = forward_iterator<int*>;
  TEST_FUNC constexpr iter begin() const
  {
    return iter(nullptr);
  }
  TEST_FUNC constexpr iter end() const
  {
    return iter(nullptr);
  }
  TEST_FUNC constexpr int reserve_hint()
  {
    return 8;
  }
};

struct wider_const_hint : ranges::view_base
{
  using narrow = forward_iterator<ranges::iterator_t<ranges::iota_view<short>>>;
  using wide   = forward_iterator<ranges::iterator_t<ranges::iota_view<int>>>;
  TEST_FUNC constexpr narrow begin()
  {
    return {};
  }
  TEST_FUNC constexpr narrow end()
  {
    return {};
  }
  TEST_FUNC constexpr wide begin() const
  {
    return {};
  }
  TEST_FUNC constexpr wide end() const
  {
    return {};
  }
  TEST_FUNC constexpr int reserve_hint()
  {
    return 2;
  }
  TEST_FUNC constexpr long long reserve_hint() const
  {
    return 2147483648LL;
  }
};

static_assert(!ranges::sized_range<const wider_const_hint>);
static_assert(sizeof(ranges::range_difference_t<wider_const_hint>)
              < sizeof(ranges::range_difference_t<const wider_const_hint>));
static_assert(!ranges::sized_range<hinted>);
static_assert(ranges::approximately_sized_range<ranges::transform_view<hinted, cuda::std::identity>>);
static_assert(ranges::approximately_sized_range<ranges::drop_view<mutable_hint>>);
static_assert(!ranges::approximately_sized_range<const ranges::drop_view<mutable_hint>>);
static_assert(ranges::approximately_sized_range<const ranges::take_view<mutable_hint>>);
static_assert(!ranges::approximately_sized_range<const ranges::owning_view<mutable_hint>>);

template <class View>
TEST_FUNC constexpr void test_forwarding(View view)
{
  assert(view.reserve_hint() == 5);
  assert(cuda::std::as_const(view).reserve_hint() == 7);
  assert(ranges::reserve_hint(view) == 5);
  assert(ranges::reserve_hint(cuda::std::as_const(view)) == 7);
}

TEST_FUNC constexpr bool test()
{
  hinted base;
  const ranges::ref_view<hinted> ref{base};
  assert(ref.reserve_hint() == 5);
  test_forwarding(ranges::owning_view<hinted>{hinted{}});
  test_forwarding(ranges::transform_view<hinted, cuda::std::identity>{base, cuda::std::identity{}});
  test_forwarding(ranges::common_view<hinted>{base});
  test_forwarding(ranges::reverse_view<hinted>{base});

  ranges::take_view<hinted> take{base, 6};
  static_assert(cuda::std::is_unsigned_v<decltype(take.reserve_hint())>);
  assert(take.reserve_hint() == 5);
  assert(cuda::std::as_const(take).reserve_hint() == 6);

  ranges::take_view<wider_const_hint> wide{wider_const_hint{}, 4};
  assert(wide.reserve_hint() == 2);
  assert(cuda::std::as_const(wide).reserve_hint() == 4);

  ranges::drop_view<hinted> drop{base, 6};
  static_assert(cuda::std::is_unsigned_v<decltype(drop.reserve_hint())>);
  assert(drop.reserve_hint() == 0);
  assert(cuda::std::as_const(drop).reserve_hint() == 1);

  ranges::take_view<mutable_hint> fallback{mutable_hint{}, 10};
  assert(fallback.reserve_hint() == 8);
  assert(cuda::std::as_const(fallback).reserve_hint() == 10);
  auto unbounded = cuda::std::views::iota(0) | cuda::std::views::take(4);
  assert(ranges::reserve_hint(unbounded) == 4);
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
