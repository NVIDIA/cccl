// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/device/device_radix_sort.cuh>

#include <cuda/argument>

// %PARAM% TEST_ERR err 0:1

int main()
{
  int* d_num_items = nullptr;
  const auto count = cuda::args::deferred{d_num_items};

  // expected-error {{"cub::DeviceRadixSort requires an upper bound for a deferred num_items"}}
#if TEST_ERR == 0
  cub::DoubleBuffer<int> keys;
  const auto error = cub::DeviceRadixSort::SortKeys(keys, count);
#else
  int* d_keys      = nullptr;
  float* d_values  = nullptr;
  const auto error = cub::DeviceRadixSort::SortPairsDescending(d_keys, d_keys, d_values, d_values, count);
#endif
  return error == cudaSuccess ? 0 : 1;
}
