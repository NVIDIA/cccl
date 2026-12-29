//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// Tile code cannot access global device variables.

// <cuda/std/iterator>

// default_sentinel must be usable by reference in device code, for example when it is perfectly forwarded

#include <cuda/std/cassert>
#include <cuda/std/iterator>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

template <class Tag, class T>
TEST_FUNC void test_forwarding_reference(T&&)
{
  static_assert(cuda::std::is_same_v<T, const Tag&>);
}

template <class Tag>
TEST_FUNC void test_const_reference(const Tag&)
{}

TEST_FUNC void test()
{
  test_forwarding_reference<cuda::std::default_sentinel_t>(cuda::std::default_sentinel);
  test_const_reference<cuda::std::default_sentinel_t>(cuda::std::default_sentinel);

  int values[2] = {1, 2};
  using iter    = cuda::std::counted_iterator<int*>;
  cuda::std::pair<iter, cuda::std::default_sentinel_t> range(iter(values, 0), cuda::std::default_sentinel);
  assert(range.first == range.second);
}

int main(int, char**)
{
  test();
  return 0;
}
