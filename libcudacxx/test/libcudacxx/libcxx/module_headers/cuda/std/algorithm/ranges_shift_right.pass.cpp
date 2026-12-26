//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/algorithm.ranges.shift_right.h>
#include <cuda/std/cassert>

#include "test_macros.h"

TEST_FUNC constexpr bool test()
{
  int a[] = {1, 2, 3, 4};
  auto r  = cuda::std::ranges::shift_right(a, 1);
  assert(r.begin() == a + 1 && r.end() == a + 4 && a[3] == 3);
  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  return 0;
}
