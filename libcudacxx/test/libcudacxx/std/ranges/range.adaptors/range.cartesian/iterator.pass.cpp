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
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/limits>
#include <cuda/std/ranges>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

TEST_FUNC constexpr bool test_large_distances()
{
  using Diff           = cuda::std::ptrdiff_t;
  constexpr auto limit = cuda::std::numeric_limits<Diff>::max();
  constexpr auto width = Diff{1} << ((cuda::std::numeric_limits<Diff>::digits + 1) / 2);
  auto r               = views::repeat(0, width);
  auto v               = views::cartesian_product(r, r);
  auto x               = v.begin() + limit;
  ++x;
  auto y = v.begin() + (width - 1);
  assert(x - y == limit - width + 2);
  assert(y - x == -(limit - width + 2));

  // The distance fits even though the number of elements exceeds the limit by two.
  auto large = views::cartesian_product(views::repeat(0, limit / 3 + 1), views::repeat(0, Diff{3}));
  auto it    = large.begin() + 2;
  assert(cuda::std::default_sentinel - it == limit);
  assert(it - cuda::std::default_sentinel == -limit);

  // A nested product can make even a single row wider than the signed limit.
  auto nested = views::cartesian_product(views::single(0), large);
  auto pos    = nested.begin();
  ++pos;
  assert(pos - nested.end() == cuda::std::numeric_limits<Diff>::min());
  ++pos;
  assert(nested.end() - pos == limit);
  assert(pos - nested.end() == -limit);
  assert(nested.begin() + 2 == pos);
  assert(nested.end() - limit == pos);
  auto last = nested.begin() + limit;
  last += 1;
  assert(nested.end() - 1 == last);
  assert(last + 1 == nested.end());
  assert(last + cuda::std::numeric_limits<Diff>::min() == nested.begin());
  assert(nested.begin() - cuda::std::numeric_limits<Diff>::min() == last);

  auto rows     = views::cartesian_product(views::repeat(0, 2), large);
  auto boundary = rows.begin() + limit;
  boundary += 2;
  assert(boundary == rows.end() - limit - 2);
  assert(boundary - 2 == rows.begin() + limit);

  auto empty = views::cartesian_product(r, r, views::empty<int>);
  assert(cuda::std::default_sentinel - empty.begin() == 0);
  assert(empty.begin() - cuda::std::default_sentinel == 0);
  return true;
}

TEST_FUNC constexpr bool test()
{
  int a[] = {1, 2};
  int b[] = {3, 4, 5};
  int c[] = {6, 7};
  auto v  = views::cartesian_product(a, b, c);
  static_assert(
    cuda::std::same_as<typename ranges::iterator_t<decltype(v)>::iterator_category, cuda::std::input_iterator_tag>);
  auto it = v.begin();
  for (int x : a)
  {
    for (int y : b)
    {
      for (int z : c)
      {
        assert(*it++ == cuda::std::make_tuple(x, y, z));
      }
    }
  }
  assert(it == v.end());
  for (int i = 11; i >= 0; --i)
  {
    assert(*--it == v[i]);
  }
  for (int i = 0; i <= 12; ++i)
  {
    for (int j = 0; j <= 12; ++j)
    {
      auto x = i + v.begin();
      auto y = v.end() - (12 - j);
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
      if (j < 12)
      {
        assert(x[j - i] == *y);
      }
    }
  }
  auto moved = ranges::iter_move(v.begin());
  assert(&cuda::std::get<0>(moved) == a);
  assert(&cuda::std::get<1>(moved) == b);
  ranges::iter_swap(v.begin(), v.end() - 1);
  assert(a[0] == 2 && b[0] == 5 && c[0] == 7);
  assert(a[1] == 1 && b[2] == 3 && c[1] == 6);

  using Bidi   = bidirectional_iterator<int*>;
  auto reverse = views::cartesian_product(a, ranges::subrange{Bidi{c}, Bidi{c + 2}});
  static_assert(ranges::bidirectional_range<decltype(reverse)>);
  static_assert(!ranges::random_access_range<decltype(reverse)>);
  auto last = reverse.end();
  last--;
  assert(*last == cuda::std::make_tuple(1, 6));
  assert(*--last == cuda::std::make_tuple(1, 7));
  assert(*--last == cuda::std::make_tuple(2, 6));

  auto empty = views::cartesian_product(a, views::empty<int>, b);
  assert(empty.size() == 0);
  assert(empty.begin() == empty.end());
  assert(empty.begin() + 0 == empty.end());
  assert(views::cartesian_product(views::empty<int>, b).empty());
  return true;
}

int main(int, char**)
{
  test_large_distances();
  test();
#if defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test_large_distances());
  static_assert(test());
#endif
  return 0;
}
