//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/experimental/__places/place_partition.cuh> // IWYU pragma: keep
#include <cuda/experimental/__stf/internal/stf_places_partition_into_stf.cuh>
#include <cuda/experimental/stf.cuh>

#include <cstddef>

using namespace cuda::experimental::stf;

int main()
{
#if _CCCL_CTK_BELOW(12, 4)
  fprintf(stderr, "Green contexts are not supported by this version of CUDA: skipping test.\n");
  return 0;
#else // ^^^ _CCCL_CTK_BELOW(12, 4) ^^^ / vvv _CCCL_CTK_AT_LEAST(12, 4) vvv

  context ctx;

  auto lX = ctx.logical_data<int>(size_t(32 * 1024 * 1024));

  ctx.parallel_for(lX.shape(), lX.write())->*[] __device__(size_t i, auto x) {
    x(i) = (3 * i) - 7;
  };

  for (const auto& sub_place :
       place_partition(exec_place::current_device(), ctx.async_resources(), place_partition_scope::green_context))
  {
    for (size_t i = 0; i < 4; i++)
    {
      ctx.parallel_for(sub_place, lX.shape(), lX.rw())->*[] __device__(size_t i, auto x) {
        x(i) += 1;
      };
    }
  }

  ctx.finalize();
#endif // ^^^ _CCCL_CKT_AT_LEAST(12, 4) ^^^
}
