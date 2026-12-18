//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: accessing gridDim/blockDim/blockIdx/threadIdx/warpSize is unsupported in tile code

// UNSUPPORTED: pre-sm-70

#include <cuda/std/cassert>
#include <cuda/std/cstdint>

#include <nv/target>

#include "group_memcpy_async.h"

int main(int argc, char** argv)
{
  // important: `cuda__thread__count =` (typo on purpose) needs to be followed by an integer literal, otherwise nvrtcc
  // cannot regex-match it
  NV_IF_TARGET(NV_IS_HOST, (cuda_thread_count = 64;), (assert(blockDim.x == thread_block_size);))

  test_select_source<uint16_t>();

  return 0;
}
