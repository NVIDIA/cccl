//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/algorithm.ranges.contains_subrange.h>
#include <cuda/std/cassert>

#include "test_macros.h"

TEST_FUNC constexpr bool test()
{
  int a[] = {1, 2, 3};
  int b[] = {2, 3};
  int c[] = {3, 2};
  assert(cuda::std::ranges::contains_subrange(a, a + 3, b, b + 2));
  assert(!cuda::std::ranges::contains_subrange(a, c));

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
