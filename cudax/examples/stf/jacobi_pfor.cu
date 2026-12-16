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
 * @brief Jacobi method with parallel_for
 *
 */

#include <cuda/experimental/stf.cuh>

#include <cstddef>
#include <cstdio>
#include <string>

using namespace cuda::experimental::stf;

int main(int argc, char** argv) // NOLINT(misc-const-correctness)
{
  context ctx;

  size_t n        = 4096;
  size_t m        = 4096;
  double tol      = 0.5;
  size_t iter_max = 1000;

  if (argc > 2)
  {
    n = ::std::stol(argv[1]);
    m = ::std::stol(argv[2]);
  }

  if (argc > 3)
  {
    tol = ::std::stod(argv[3]);
  }

  if (argc > 4)
  {
    iter_max = ::std::stoi(argv[4]);
  }

  auto lA    = ctx.logical_data(shape_of<slice<double, 2>>(m, n));
  auto lAnew = ctx.logical_data(lA.shape());

  ctx.parallel_for(lA.shape(), lA.write(), lAnew.write()).set_symbol("init")->*
    [=] __device__(size_t i, size_t j, auto A, auto Anew) {
      A(i, j)    = (i == j) ? 10.0 : -1.0;
      Anew(i, j) = A(i, j);
    };

  cudaEvent_t start;
  cudaEvent_t stop;

  cuda_safe_call(cudaEventCreate(&start));
  cuda_safe_call(cudaEventCreate(&stop));

  cuda_safe_call(cudaEventRecord(start, ctx.fence()));

  auto lresidual = ctx.logical_data(shape_of<scalar_view<double>>());

  size_t iter = 0;
  do
  {
    ctx.parallel_for(inner<1>(lA.shape()), lA.read(), lAnew.rw(), lresidual.reduce(reducer::maxval<double>{}))
        ->*[] __device__(size_t i, size_t j, auto A, auto Anew, auto& residual) {
              Anew(i, j) = 0.25 * (A(i - 1, j) + A(i + 1, j) + A(i, j - 1) + A(i, j + 1));
              residual   = ::std::max(residual, fabs(A(i, j) - Anew(i, j)));
            };

    ctx.parallel_for(inner<1>(lA.shape()), lA.rw(), lAnew.read())->*[] __device__(size_t i, size_t j, auto A, auto Anew) {
      A(i, j) = Anew(i, j);
    };

    iter++;

  } while (ctx.wait(lresidual) > tol && iter < iter_max);

  cuda_safe_call(cudaEventRecord(stop, ctx.fence()));

  const double final_residual = ctx.wait(lresidual);

  printf("Converged after %ld iterations, residual = %lf\n", iter, final_residual);

  ctx.finalize();

  float elapsedTime;
  // finalize() does not wait for work recorded in a stream returned by fence().
  cuda_safe_call(cudaEventSynchronize(stop));
  cuda_safe_call(cudaEventElapsedTime(&elapsedTime, start, stop));
  printf("Elapsed time: %f ms\n", static_cast<double>(elapsedTime));
}
