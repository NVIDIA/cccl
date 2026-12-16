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
 * @brief An AXPY kernel implemented using the parallel_for construct
 *
 */

#include <cuda/experimental/stf.cuh>

#include <cassert>
#include <cmath>
#include <cstddef>

using namespace cuda::experimental::stf;

double X0(int i)
{
  return sin((double) i);
}

double Y0(int i)
{
  return cos((double) i);
}

int main()
{
  context ctx;
  const size_t N = 16;
  double X[N];
  double Y[N];

  for (size_t i = 0; i < N; i++)
  {
    X[i] = X0(static_cast<int>(i));
    Y[i] = Y0(static_cast<int>(i));
  }

  double alpha = 3.14;

  const auto lX = ctx.logical_data(X);
  auto lY       = ctx.logical_data(Y);

  /* Compute Y = Y + alpha X */
  ctx.parallel_for(lY.shape(), lX.read(), lY.rw())->*[alpha] __device__(size_t i, auto dX, auto dY) {
    dY(i) += alpha * dX(i);
  };

  ctx.finalize();

  for (size_t i = 0; i < N; i++)
  {
    assert(fabs(Y[i] - (Y0(i) + (alpha * X0(i)))) < 0.0001);
    assert(fabs(X[i] - X0(i)) < 0.0001);
  }
}
