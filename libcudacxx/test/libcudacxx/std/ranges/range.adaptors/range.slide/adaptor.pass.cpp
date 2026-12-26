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
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"

namespace ranges = cuda::std::ranges;
namespace views  = cuda::std::views;

using Iter  = cpp20_input_iterator<int*>;
using Input = ranges::subrange<Iter, sentinel_wrapper<Iter>>;
static_assert(__cccl_lib_ranges_slide == 202202L);
static_assert(!cuda::std::is_invocable_v<decltype(views::slide), Input, int>);
static_assert(!cuda::std::is_invocable_v<decltype(views::slide), int, int>);
static_assert(!cuda::std::is_invocable_v<decltype(views::slide), int (&)[2], int*>);

TEST_FUNC constexpr bool test()
{
  int values[] = {1, 2, 3, 4, 5};
  ranges::slide_view windows{values, 3};
  using View = decltype(windows);
  static_assert(cuda::std::same_as<View, decltype(views::slide(values, 3))>);
  static_assert(ranges::random_access_range<const View>);
  static_assert(ranges::borrowed_range<View>);
  static_assert(ranges::common_range<View>);
  static_assert(!ranges::contiguous_range<View>);
  static_assert(cuda::std::same_as<ranges::range_value_t<View>, cuda::std::span<int>>);
  static_assert(
    cuda::std::same_as<typename ranges::iterator_t<View>::iterator_category, cuda::std::input_iterator_tag>);
  assert(windows.base().begin() == values);
  assert(windows.size() == 3);
  assert(cuda::std::as_const(windows).size() == 3);
  assert(windows[1].size() == 3);
  assert(windows[0].data() == values);
  assert(windows[2].data() == values + 2);
  windows[0][2] = 8;
  assert(windows[1][1] == 8);
  assert(windows[2][0] == 8);
  auto it = windows.begin();
  assert((*it++)[1] == 2);
  assert(it == 1 + windows.begin());
  assert(it < windows.end());
  assert(windows.end() - it == 2);
  assert(it[-1][1] == 2);
  it += 2;
  assert(it == windows.end());
  assert((*--it)[2] == 5);
  it -= 2;
  assert(it == windows.begin());
  assert(cuda::std::move(windows).base().end() == values + 5);

  assert((values | views::slide(1)).size() == 5);
  assert((values | views::slide(5)).size() == 1);
  assert((values | views::slide(6)).empty());
  assert((views::empty<int> | views::slide(1)).empty());

  auto single  = views::single(2) | views::slide(1);
  using Single = decltype(single);
  static_assert(!ranges::borrowed_range<Single>);
  ranges::iterator_t<const Single> pos = single.begin();
  assert((*pos)[0] == 2);
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
