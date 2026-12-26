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

TEST_FUNC constexpr bool test()
{
  int a[]    = {1, 2};
  int b[]    = {3, 4};
  auto empty = views::empty<int>;
  auto none  = views::concat(empty, empty);
  assert(none.begin() == none.end());
  auto v = views::concat(empty, a, empty, empty, b, empty);
  assert(v.size() == 4);
  auto it = v.begin();
  for (int i = 0; i < 4; ++i)
  {
    assert(*it++ == i + 1);
  }
  assert(it == v.end());
  for (int i = 4; i > 0; --i)
  {
    assert(*--it == i);
  }
  assert(it == v.begin());
  for (int i = 0; i <= 4; ++i)
  {
    for (int j = 0; j <= 4; ++j)
    {
      auto x = i + v.begin();
      auto y = v.end() - (4 - j);
      assert(x - y == i - j);
      assert((x < y) == (i < j));
      assert((x >= y) == (i >= j));
      assert((x > y) == (i > j));
      assert((x <= y) == (i <= j));
      assert((x == y) == (i == j));
      x += j - i;
      assert(x == y);
      x -= j - i;
      assert(x == v.begin() + i);
      if (j < 4)
      {
        assert(x[j - i] == j + 1);
      }
    }
  }

  ranges::iter_swap(v.begin(), v.begin() + 3);
  assert(a[0] == 4 && b[1] == 1);
  using Iter = bidirectional_iterator<int*>;
  auto mixed = views::concat(a, ranges::subrange{Iter{b}, Iter{b + 2}});
  static_assert(ranges::bidirectional_range<decltype(mixed)>);
  static_assert(!ranges::random_access_range<decltype(mixed)>);
  auto last = mixed.end();
  last--;
  ranges::iter_swap(mixed.begin(), last);
  assert(a[0] == 1 && b[1] == 4);
  assert(*--last == 3);
  assert(*--last == 2);
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
