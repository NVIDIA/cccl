//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

// <ranges>

// class enumerate_view

// class enumerate_view::iterator

// friend constexpr bool operator==(const iterator& x, const iterator& y) noexcept;

#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/ranges>

#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

TEST_FUNC constexpr bool test()
{
  constexpr cuda::std::size_t arrSize = 3;
  int buff[arrSize]                   = {94, 82, 49};

  using EnumerateView = cuda::std::ranges::enumerate_view<RangeView>;
  const RangeView range(buff, buff + arrSize);

  decltype(auto) ev = cuda::std::views::enumerate(range);
  static_assert(cuda::std::same_as<decltype(ev), EnumerateView>);

  auto it1 = ev.begin();
  auto it2 = it1 + arrSize; // End of the array.

  assert(it1 == it1);
  assert(it1 != it2);
  assert(it2 != it1);
  assert(it2 == ev.end());
  assert(ev.end() == it2);

  // Increment x3 to the end of the array.
  ++it1;
  ++it1;
  ++it1;

  assert(it1 == ev.end());
  assert(ev.end() == it1);

  static_assert(noexcept(it1 == it1));
  static_assert(noexcept(it1 != it2));

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
