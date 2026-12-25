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

// Many reduction variables in the same parallel_for
template <typename context_t>
void run_many()
{
  context_t ctx;
  using R = reducer::sum<double>;
  auto s  = shape_of<scalar_view<double>>();
  auto l0 = ctx.logical_data(s), l1 = ctx.logical_data(s), l2 = ctx.logical_data(s), l3 = ctx.logical_data(s);
  auto l4 = ctx.logical_data(s), l5 = ctx.logical_data(s), l6 = ctx.logical_data(s), l7 = ctx.logical_data(s);

  const size_t N = 1000003;

  ctx.parallel_for(
    box(N),
    l0.reduce(R{}),
    l1.reduce(R{}),
    l2.reduce(R{}),
    l3.reduce(R{}),
    l4.reduce(R{}),
    l5.reduce(R{}),
    l6.reduce(R{}),
    l7.reduce(R{}))
      ->*[] __device__(size_t, auto& a0, auto& a1, auto& a2, auto& a3, auto& a4, auto& a5, auto& a6, auto& a7) {
            a0 += 1;
            a1 += 2;
            a2 += 3;
            a3 += 4;
            a4 += 5;
            a5 += 6;
            a6 += 7;
            a7 += 8;
          };

  const double res0 = ctx.wait(l0);
  const double res7 = ctx.wait(l7);

  ctx.finalize();

  _CCCL_ASSERT(res0 == N, "Invalid result");
  _CCCL_ASSERT(res7 == 8 * N, "Invalid result");
}

int main()
{
  run<stream_ctx>();
  run<graph_ctx>();
  run_many<stream_ctx>();
  run_many<graph_ctx>();
}
