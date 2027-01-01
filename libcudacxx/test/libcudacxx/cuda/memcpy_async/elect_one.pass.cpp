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
// error: accessing gridDim/blockDim/blockIdx/threadIdx/warpSize is unsupported in tile code

#include <cuda/__memcpy_async/elect_one.h>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include <nv/target>

#include "test_macros.h"

inline constexpr int num_warps         = 4;
inline constexpr int thread_block_size = num_warps * 32;

TEST_DEVICE_FUNC void test_warp_elect_one()
{
  static_assert(cuda::std::is_same_v<decltype(cuda::device::__warp_elect_one()), bool>);
  static_assert(noexcept(cuda::device::__warp_elect_one()));

  __shared__ int elected_per_warp[num_warps];
  elected_per_warp[threadIdx.x / 32] = 0;
  __syncthreads();

  if (cuda::device::__warp_elect_one())
  {
    atomicAdd(&elected_per_warp[threadIdx.x / 32], 1);
  }
  __syncthreads();

  assert(elected_per_warp[threadIdx.x / 32] == 1);
}

TEST_DEVICE_FUNC void test_block_elect_one()
{
  static_assert(cuda::std::is_same_v<decltype(cuda::device::__block_elect_one()), bool>);
  static_assert(noexcept(cuda::device::__block_elect_one()));

  __shared__ int elected;
  __shared__ int elected_warp_id;
  if (threadIdx.x == 0)
  {
    elected         = 0;
    elected_warp_id = -1;
  }
  __syncthreads();

  if (cuda::device::__block_elect_one())
  {
    atomicAdd(&elected, 1);
    elected_warp_id = threadIdx.x / 32;
  }
  __syncthreads();

  assert(elected == 1);
  assert(elected_warp_id == 0);
}

TEST_DEVICE_FUNC void test()
{
  test_warp_elect_one();
  test_block_elect_one();
}

int main(int, char**)
{
  // important: `cuda__thread__count =` (typo on purpose) needs to be followed by an integer literal, otherwise nvrtcc
  // cannot regex-match it
  NV_IF_TARGET(NV_IS_HOST, (cuda_thread_count = 128;), ({
                 assert(blockDim.x == thread_block_size);
                 test();
               }))

  return 0;
}
