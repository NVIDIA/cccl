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
#include <cuda/std/tuple>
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
    auto in    = ranges::subrange{It{a}, sentinel_wrapper<It>{It{a + 2}}};
    auto v     = views::cartesian_product(cuda::std::move(in), b);
    using View = decltype(v);
    static_assert(ranges::input_range<View>);
    static_assert(!ranges::forward_range<View>);
    static_assert(!ranges::range<const View>);
    static_assert(!ranges::sized_range<View>);
    static_assert(cuda::std::same_as<ranges::sentinel_t<View>, cuda::std::default_sentinel_t>);
    auto it = v.begin();
    for (int x : a)
    {
      for (int y : b)
      {
        assert(it != v.end());
        assert(*it == cuda::std::make_tuple(x, y));
        it++;
      }
    }
    assert(v.end() == it);
  }
  {
    auto head = ranges::subrange{a, sentinel_wrapper<int*>{a + 2}};
    auto tail = ranges::subrange{b, sized_sentinel<int*>{b + 2}};
    auto v    = views::cartesian_product(head, tail);
    static_assert(ranges::random_access_range<decltype(v)>);
    static_assert(!ranges::common_range<decltype(v)>);
    static_assert(!ranges::sized_range<decltype(v)>);
    assert(v.begin() + 4 == v.end());
    assert((v.begin() + 3) - v.begin() == 3);
    auto reversed = views::cartesian_product(tail, head);
    static_assert(ranges::common_range<decltype(reversed)>);
    static_assert(ranges::forward_range<decltype(reversed)>);
    static_assert(!ranges::bidirectional_range<decltype(reversed)>);
    auto empty = views::cartesian_product(head, views::empty<int>);
    static_assert(ranges::__static_size_v<decltype(empty)> == 0);
    assert(empty.begin() == empty.end());
  }
  {
    using It = forward_iterator<int*>;
    auto v   = views::cartesian_product(ranges::subrange{It{a}, sentinel_wrapper<It>{It{a + 2}}}, b);
    static_assert(!ranges::common_range<decltype(v)>);
    static_assert(ranges::forward_range<decltype(v)>);
    auto it = v.begin();
    assert(*it++ == cuda::std::make_tuple(1, 3));
    assert(*it == cuda::std::make_tuple(1, 4));
  }
  {
    auto v  = views::cartesian_product(a, b);
    auto it = v.begin() + 1;
    assert(cuda::std::default_sentinel - it == 3);
    assert(it - cuda::std::default_sentinel == -3);
  }
  return true;
}

int main(int, char**)
{
  test();
#if defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif
  return 0;
}
