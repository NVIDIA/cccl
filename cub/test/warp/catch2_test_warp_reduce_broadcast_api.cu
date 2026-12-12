// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/warp/warp_reduce_broadcast.cuh>

#include <thrust/memory.h>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

namespace
{
// example-begin warp-reduce-broadcast
__global__ void sum_eight(int* out)
{
  using Reduce = cub::WarpReduceBroadcast<int, 8>;
  __shared__ Reduce::TempStorage temp_storage[4];
  const int tid = static_cast<int>(threadIdx.x);
  out[tid]      = Reduce(temp_storage[tid / 8]).Sum(tid);
}
// example-end warp-reduce-broadcast
} // namespace

CUB_TEST("WarpReduceBroadcast eight-lane example", "[warp][reduce][broadcast]", CUB_SMALL)
{
  c2h::device_vector<int> results(32);
  sum_eight<<<1, 32>>>(thrust::raw_pointer_cast(results.data()));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  const c2h::host_vector<int> actual = results;
  constexpr int sums[]{28, 92, 156, 220};
  for (int tid = 0; tid < 32; ++tid)
  {
    REQUIRE(actual[tid] == sums[tid / 8]);
  }
}
