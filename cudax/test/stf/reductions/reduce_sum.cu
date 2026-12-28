//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 *
 * @brief Test reduce access mode
 *
 */

#include <cuda/experimental/stf.cuh>

#include <cstddef>

using namespace cuda::experimental::stf;

template <typename context_t>
void run()
{
  context_t ctx;
  auto lsum = ctx.logical_data(shape_of<scalar_view<size_t>>());

  const size_t N = 100000;

  ctx.parallel_for(box(N), lsum.reduce(reducer::sum<size_t>{}))->*[] __device__(size_t i, auto& sum) {
    sum++;
  };

  const size_t res_sum = ctx.wait(lsum);

  // Shape with more than 2^32 indices
  auto lsum_large      = ctx.logical_data(shape_of<scalar_view<size_t>>());
  const size_t N_large = (size_t(1) << 32) + 1;

  ctx.parallel_for(box(N_large), lsum_large.reduce(reducer::sum<size_t>{}))->*[] __device__(size_t i, auto& sum) {
    sum++;
  };

  const size_t res_sum_large = ctx.wait(lsum_large);

  ctx.finalize();

  _CCCL_ASSERT(res_sum == N, "Invalid result");
  _CCCL_ASSERT(res_sum_large == N_large, "Invalid result");
}

int main()
{
  run<stream_ctx>();
  run<graph_ctx>();
}
