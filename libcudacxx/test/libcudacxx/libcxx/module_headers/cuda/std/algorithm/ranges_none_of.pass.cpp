//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/algorithm.ranges.none_of.h>
#include <cuda/std/cassert>

#include "test_macros.h"

struct ranges_none_of_even
{
  TEST_FUNC constexpr bool operator()(int x) const
  {
    return x % 2 == 0;
  }
};

TEST_FUNC constexpr bool test()
{
  int a[] = {2, 4, 5};
  assert(cuda::std::ranges::none_of(a, a + 2, ranges_none_of_even{}) == false);
  assert(cuda::std::ranges::none_of(a, ranges_none_of_even{}) == false);

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
