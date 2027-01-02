// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/version>

#include <algorithm>
#include <cstddef>
#include <execution>
#include <vector>

// Ensure that we are indeed using the correct CCCL version
static_assert(CCCL_MAJOR_VERSION == CMAKE_CCCL_VERSION_MAJOR);
static_assert(CCCL_MINOR_VERSION == CMAKE_CCCL_VERSION_MINOR);
static_assert(CCCL_PATCH_VERSION == CMAKE_CCCL_VERSION_PATCH);

int main()
{
  constexpr std::size_t num_items = 1 << 16;
  std::vector<int> values(num_items, 2);

  constexpr auto is_even = [](const int value) {
    return value % 2 == 0;
  };

  const auto all_even = std::find_if_not(std::execution::par, values.begin(), values.end(), is_even);
  if (all_even != values.end())
  {
    return 1;
  }

  values[num_items / 4] = 3;
  values.back()         = 5;
  const auto first_odd  = std::find_if_not(std::execution::par, values.begin(), values.end(), is_even);
  const auto empty      = std::find_if_not(std::execution::par, values.begin(), values.begin(), is_even);
  if (first_odd != values.begin() + num_items / 4 || empty != values.begin())
  {
    return 1;
  }

  return 0;
}
