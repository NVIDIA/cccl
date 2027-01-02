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
#include <cuda/std/string_view>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

using String = cuda::std::string_view;

template <class View, int N>
TEST_FUNC constexpr void check(View view, const String (&expected)[N])
{
  int index = 0;
  for (auto token : view)
  {
    assert(index < N);
    int size = 0;
    for (auto c : token)
    {
      assert(size < static_cast<int>(expected[index].size()));
      assert(c == expected[index][size]);
      ++size;
    }
    assert(size == static_cast<int>(expected[index].size()));
    ++index;
  }
  assert(index == N);
}

template <class Adaptor>
TEST_FUNC constexpr bool test(Adaptor split)
{
  auto empty = String{} | split(',');
  assert(empty.begin() == empty.end());
  check(split(String{"a,b,c"}, ','), {"a", "b", "c"});
  check(String{",x,,y,"} | split(','), {"", "x", "", "y", ""});
  check(String{"aaa"} | split(String{"aa"}), {"", "a"});
  check(split(String{"a::b::"}, String{"::"}), {"a", "b", ""});
  check(split(String{"a:b:"}, String{"::"}), {"a:b:"});
  check(split(String{"abc"}, String{}), {"a", "b", "c"});
  check(split(String{"x"}, String{"xy"}), {"x"});
  check(split(String{"aababa"}, String{"aba"}), {"a", "ba"});

  char chars[]   = {'a', ',', 'b', ','};
  using Iter     = forward_iterator<char*>;
  auto noncommon = ranges::subrange{Iter{chars}, sentinel_wrapper<Iter>{Iter{chars + 4}}};
  auto parts     = split(noncommon, ',');
  static_assert(ranges::forward_range<decltype(parts)>);
  static_assert(!ranges::common_range<decltype(parts)>);
  check(parts, {"a", "b", ""});
  return true;
}

int main(int, char**)
{
  test(views::split);
  test(views::lazy_split);
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test(views::split));
  static_assert(test(views::lazy_split));
#endif
  return 0;
}
