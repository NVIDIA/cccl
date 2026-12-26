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
  int a[] = {1, 2};
  int b[] = {3, 4};
  {
    using It   = cpp20_input_iterator<int*>;
    auto input = ranges::subrange{It{a}, sentinel_wrapper<It>{It{a + 2}}};
    auto v     = views::concat(cuda::std::move(input), b);
    using View = decltype(v);
    static_assert(ranges::input_range<View>);
    static_assert(!ranges::forward_range<View>);
    static_assert(!ranges::range<const View>);
    static_assert(!ranges::common_range<View>);
    static_assert(!ranges::sized_range<View>);
    static_assert(cuda::std::same_as<ranges::sentinel_t<View>, cuda::std::default_sentinel_t>);
    auto it = v.begin();
    for (int i = 1; i <= 4; ++i)
    {
      assert(v.end() != it);
      assert(*it == i);
      it++;
    }
    assert(it == v.end());
  }
  {
    auto tail  = ranges::subrange{b, sized_sentinel<int*>{b + 2}};
    auto v     = views::concat(a, tail);
    using View = decltype(v);
    static_assert(ranges::random_access_range<View>);
    static_assert(!ranges::common_range<View>);
    static_assert(ranges::sized_range<View>);
    static_assert(cuda::std::sized_sentinel_for<ranges::sentinel_t<View>, ranges::iterator_t<View>>);
    auto it = v.begin();
    assert(v.end() - it == 4);
    it += 3;
    assert(it - v.end() == -1);
    assert(*it == 4);
    assert(++it == v.end());
    assert(it[-3] == 2);

    auto swapped = views::concat(tail, a);
    static_assert(ranges::common_range<decltype(swapped)>);
    static_assert(ranges::forward_range<decltype(swapped)>);
    static_assert(!ranges::bidirectional_range<decltype(swapped)>);
    assert(*swapped.begin() == 3);
  }
  {
    auto v = views::concat(a, ranges::subrange{b, sentinel_wrapper<int*>{b + 2}});
    static_assert(ranges::random_access_range<decltype(v)>);
    static_assert(!ranges::sized_range<decltype(v)>);
    assert(v.begin() + 4 == v.end());
    assert((v.begin() + 3) - v.begin() == 3);
  }
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
