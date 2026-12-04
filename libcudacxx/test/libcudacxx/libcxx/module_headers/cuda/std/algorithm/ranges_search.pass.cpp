//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/algorithm.ranges.search.h>
#include <cuda/std/cassert>

#include "test_macros.h"

TEST_FUNC constexpr bool test()
{
  int a[]     = {1, 2, 3, 2, 3};
  int b[]     = {2, 3};
  auto result = cuda::std::ranges::search(a, a + 5, b, b + 2);
  assert(result.begin() == a + 1 && result.end() == a + 3);
  assert(cuda::std::ranges::search(a, b).begin() == a + 1);

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
