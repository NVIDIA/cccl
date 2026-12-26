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

using Split = decltype(views::split);
using Input = cpp20_input_iterator<int*>;
using Range = ranges::subrange<Input, sentinel_wrapper<Input>>;
static_assert(!cuda::std::is_invocable_v<Split, Range, int>);
static_assert(!cuda::std::is_invocable_v<Split, int, int>);
static_assert(!cuda::std::is_invocable_v<Split, int (&)[4], int*>);

struct Counted
{
  int n;
  int* calls;
  TEST_FUNC friend constexpr bool operator==(Counted lhs, Counted rhs)
  {
    ++*lhs.calls;
    return lhs.n == rhs.n;
  }
  TEST_FUNC friend constexpr bool operator!=(Counted lhs, Counted rhs)
  {
    return !(lhs == rhs);
  }
};

TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 0, 0};
  ranges::split_view v{values, 0};
  using View = decltype(v);
  static_assert(cuda::std::same_as<View, decltype(views::split(values, 0))>);
  static_assert(ranges::common_range<View>);
  static_assert(!ranges::range<const View>);
  static_assert(!ranges::bidirectional_range<View>);
  static_assert(!ranges::borrowed_range<View>);
  static_assert(cuda::std::same_as<ranges::range_value_t<View>, ranges::subrange<int*>>);
  static_assert(
    cuda::std::same_as<typename ranges::iterator_t<View>::iterator_category, cuda::std::input_iterator_tag>);
  assert(v.base().begin() == values);
  auto it = v.begin();
  assert(it.base() == values);
  auto first = *it++;
  assert(first.data() == values);
  assert(first.size() == 2);
  first[0] = 5;
  assert(values[0] == 5);
  assert((*it).empty());
  ++it;
  assert(it.base() == values + 4);
  assert(it != v.end());
  assert((*it).empty());
  assert(++it == v.end());
  assert(cuda::std::move(v).base().end() == values + 4);

  int calls       = 0;
  Counted elems[] = {{1, &calls}, {2, &calls}, {0, &calls}};
  auto cache      = views::split(elems, Counted{0, &calls});
  auto begin      = cache.begin();
  const auto once = calls;
  assert(once > 0);
  assert(begin == cache.begin());
  assert(calls == once);
  auto copy = cache;
  assert((*copy.begin()).size() == 2);
  assert(calls > once);
  return true;
}

int main(int, char**)
{
  test();
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif
  return 0;
}
