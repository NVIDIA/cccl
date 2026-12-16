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
 * @brief Jacobi method with a while scope guard and explicit management of the conditional handle
 *
 */

#include <cuda/experimental/stf.cuh>

#include <cstddef>
#include <cstdio>
#include <string>

using namespace cuda::experimental::stf;

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) // NOLINT(misc-const-correctness)
{
#if _CCCL_CTK_BELOW(12, 4)
  fprintf(stderr, "Waiving test: conditional nodes are only available since CUDA 12.4.\n");
  return 0;
#else
  stackable_ctx ctx;

  size_t n   = 4096;
  size_t m   = 4096;
  double tol = 0.1;

  if (argc > 2)
  {
    n = ::std::stol(argv[1]);
    m = ::std::stol(argv[2]);
  }

  if (argc > 3)
  {
    tol = ::std::stod(argv[3]);
  }

  auto lA    = ctx.logical_data(shape_of<slice<double, 2>>(m, n));
  auto lAnew = ctx.logical_data(lA.shape());

  ctx.parallel_for(lA.shape(), lA.write(), lAnew.write()).set_symbol("init")->*
    [=] __device__(size_t i, size_t j, auto A, auto Anew) {
      A(i, j) = (i == j) ? 1.0 : -1.0;
    };

  cudaEvent_t start;
  cudaEvent_t stop;

  cuda_safe_call(cudaEventCreate(&start));
  cuda_safe_call(cudaEventCreate(&stop));

  cuda_safe_call(cudaEventRecord(start, ctx.fence()));

  size_t iter = 0;

  auto lresidual = ctx.logical_data(shape_of<scalar_view<double>>());

  {
    const auto while_guard = ctx.while_graph_scope();

    ctx.parallel_for(inner<1>(lA.shape()), lA.read(), lAnew.write(), lresidual.reduce(reducer::maxval<double>{}))
        ->*[] __device__(size_t i, size_t j, auto A, auto Anew, auto& residual) {
              Anew(i, j)         = 0.25 * (A(i - 1, j) + A(i + 1, j) + A(i, j - 1) + A(i, j + 1));
              const double error = fabs(A(i, j) - Anew(i, j));
              residual           = ::std::max(residual, error);
            };

    ctx.parallel_for(inner<1>(lA.shape()), lA.rw(), lAnew.read())->*[] __device__(size_t i, size_t j, auto A, auto Anew) {
      A(i, j) = Anew(i, j);
    };

    const auto handle = while_guard.cond_handle();
    ctx.parallel_for(box(1), lresidual.read())->*[handle, tol] __device__(size_t, auto residual) {
      const bool converged = (*residual < tol);
      cudaGraphSetConditional(handle, !converged);
    };
  }

  // Store final residual for verification
  const double final_residual = ctx.wait(lresidual);

  fprintf(stderr, "ITER %zu: converged residual %e\n", iter++, final_residual);

  cuda_safe_call(cudaEventRecord(stop, ctx.fence()));

  ctx.finalize();

  EXPECT(final_residual <= tol); // Algorithm should have converged within tolerance

  float elapsedTime;
  // finalize() does not wait for work recorded in a stream returned by fence().
  cuda_safe_call(cudaEventSynchronize(stop));
  cuda_safe_call(cudaEventElapsedTime(&elapsedTime, start, stop));
  printf("Elapsed time: %f ms\n", static_cast<double>(elapsedTime));
#endif
}
