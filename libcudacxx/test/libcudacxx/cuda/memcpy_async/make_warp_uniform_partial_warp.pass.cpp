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

#include <cuda/__memcpy_async/make_warp_uniform.h>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>

#include "test_macros.h"

// The last warp holds a single thread, so an implementation that needs all 32 lanes of a warp to reconstruct the value
// fails there.
inline constexpr int thread_block_size = 2 * 32 + 1;

TEST_DEVICE_FUNC void test_make_warp_uniform()
{
  // the value is the same in all threads of a warp, but differs between warps
  const uint32_t warp_id = threadIdx.x / 32;

  assert(cuda::device::__make_warp_uniform(warp_id) == warp_id);
  assert(cuda::device::__make_warp_uniform(0xFFFF'FFFFu - warp_id) == 0xFFFF'FFFFu - warp_id);

  const int signed_value = -static_cast<int>(warp_id) - 1;
  assert(cuda::device::__make_warp_uniform(signed_value) == signed_value);

  const uint64_t wide_value = (uint64_t{warp_id + 1} << 40) | 0x1234'5678u;
  assert(cuda::device::__make_warp_uniform(wide_value) == wide_value);
}

TEST_DEVICE_FUNC void test()
{
  test_make_warp_uniform();
}

int main(int, char**)
{
  // important: `cuda__thread__count =` (typo on purpose) needs to be followed by an integer literal, otherwise nvrtcc
  // cannot regex-match it
  NV_IF_TARGET(NV_IS_HOST, (cuda_thread_count = 65;), ({
                 assert(blockDim.x == thread_block_size);
                 test();
               }))

  return 0;
}
