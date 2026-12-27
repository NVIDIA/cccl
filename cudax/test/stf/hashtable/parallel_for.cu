//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/__stf/internal/hashtable_linearprobing.cuh>
#include <cuda/experimental/__stf/stream/interfaces/hashtable_linearprobing.cuh> // IWYU pragma: keep
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>
#include <cuda/experimental/__stf/utility/dimensions.cuh>

#include <cassert>
#include <cstddef>
#include <cstdint>

using namespace cuda::experimental::stf;

int main()
{
  stream_ctx ctx;

  // This constructor automatically initializes an empty hashtable on the host
  const hashtable h;
  auto lh = ctx.logical_data(h);

  ctx.parallel_for(box(16), lh.rw())->*[] _CCCL_DEVICE(size_t i, auto h) {
    const uint32_t key   = 10 * i;
    const uint32_t value = 17 + (i * 14);
    h.insert(key, value);
  };

  ctx.finalize();

  // Thanks to the write-back mechanism on lh, h has been updated
  for (size_t i = 0; i < 16; i++)
  {
    assert(h.get(i * 10) == 17 + (i * 14));
  }
}
