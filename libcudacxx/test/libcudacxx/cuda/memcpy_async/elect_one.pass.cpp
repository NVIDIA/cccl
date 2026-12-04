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
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include "test_macros.h"

inline constexpr int num_warps         = 4;
inline constexpr int thread_block_size = num_warps * 32;

TEST_DEVICE_FUNC void test_make_warp_uniform()
{
  static_assert(cuda::std::is_same_v<decltype(cuda::device::__make_warp_uniform(int{})), int>);
  static_assert(cuda::std::is_same_v<decltype(cuda::device::__make_warp_uniform(uint32_t{})), uint32_t>);
  static_assert(cuda::std::is_same_v<decltype(cuda::device::__make_warp_uniform(uint64_t{})), uint64_t>);
  static_assert(noexcept(cuda::device::__make_warp_uniform(int{})));
  static_assert(noexcept(cuda::device::__make_warp_uniform(uint32_t{})));
  static_assert(noexcept(cuda::device::__make_warp_uniform(uint64_t{})));

  // the value is the same in all threads of a warp, but differs between warps
  const uint32_t warp_id = threadIdx.x / 32;

  assert(cuda::device::__make_warp_uniform(warp_id) == warp_id);
  assert(cuda::device::__make_warp_uniform(0xFFFF'FFFFu - warp_id) == 0xFFFF'FFFFu - warp_id);

  const int signed_value = -static_cast<int>(warp_id) - 1;
  assert(cuda::device::__make_warp_uniform(signed_value) == signed_value);

  const uint64_t wide_value = (uint64_t{warp_id + 1} << 40) | 0x1234'5678u;
  assert(cuda::device::__make_warp_uniform(wide_value) == wide_value);
}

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

__global__ void test_kernel()
{
  test_make_warp_uniform();
  test_warp_elect_one();
  test_block_elect_one();
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (test_kernel<<<2, thread_block_size>>>(); assert(cudaDeviceSynchronize() == cudaSuccess);))
  return 0;
}
