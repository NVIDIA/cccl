// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/version>

#include <algorithm>
#include <cstddef>
#include <execution>
#include <utility>
#include <vector>

// Ensure that we are indeed using the correct CCCL version
static_assert(CCCL_MAJOR_VERSION == CMAKE_CCCL_VERSION_MAJOR);
static_assert(CCCL_MINOR_VERSION == CMAKE_CCCL_VERSION_MINOR);
static_assert(CCCL_PATCH_VERSION == CMAKE_CCCL_VERSION_PATCH);

int main()
{
  constexpr std::size_t num_items = 1 << 16;
  std::vector<int> values(num_items, 0);
  const auto first = values.begin();
  const auto last  = values.end();

  // Both orderings should pick the first of two equal minima.
  values[1]             = -1;
  values[num_items / 2] = -1;
  values[num_items - 2] = 1;
  const auto result     = std::minmax_element(std::execution::par, first, last);
  if (result.first != first + 1 || result.second != last - 2)
  {
    return 1;
  }

  constexpr auto greater = [](const int lhs, const int rhs) {
    return lhs > rhs;
  };
  values[num_items / 2] = 1;
  const auto reversed   = std::minmax_element(std::execution::par, first, last, greater);
  if (reversed.first != first + num_items / 2 || reversed.second != first + 1)
  {
    return 1;
  }

  const auto empty = std::make_pair(first, first);
  if (std::minmax_element(std::execution::par, first, first) != empty
      || std::minmax_element(std::execution::par, first, first, greater) != empty)
  {
    return 1;
  }

  return 0;
}
