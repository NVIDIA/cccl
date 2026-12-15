// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Smoke test that a real algorithm dispatch emits a logging line when logging is enabled. This file must not include
// <sstream> or <ostream>: CUB has to print the tuning policy on its own.

#include <cub/device/device_reduce.cuh>

#include <thrust/device_vector.h>

#include <cstdio>

#include "cub_non_catch2_test_memory.h"

CUB_TEST_MEMORY_CLASS(CUB_SMALL);

int main()
{
  thrust::device_vector<int> in{1, 2, 3, 4, 5};
  thrust::device_vector<int> out(1, thrust::no_init);
  const cudaError_t status = cub::DeviceReduce::Sum(in.begin(), out.begin(), in.size());
  if (status != cudaSuccess)
  {
    std::fprintf(stderr, "cub::DeviceReduce::Sum failed: %s\n", cudaGetErrorString(status));
    return 1;
  }
  return out[0] == 15 ? 0 : 1;
}
