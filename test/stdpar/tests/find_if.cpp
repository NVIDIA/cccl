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
  std::vector<int> values(num_items, 0);

  constexpr auto is_one = [](const int value) {
    return value == 1;
  };

  const auto no_match = std::find_if(std::execution::par, values.begin(), values.end(), is_one);
  if (no_match != values.end())
  {
    return 1;
  }

  values[num_items / 4]  = 1;
  values.back()          = 1;
  const auto first_match = std::find_if(std::execution::par, values.begin(), values.end(), is_one);
  const auto empty       = std::find_if(std::execution::par, values.begin(), values.begin(), is_one);
  if (first_match != values.begin() + num_items / 4 || empty != values.begin())
  {
    return 1;
  }

  return 0;
}
