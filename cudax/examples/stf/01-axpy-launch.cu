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
 * @brief Example of AXPY kernel implemented with the launch API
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
  ctx.launch(lX.read(), lY.rw())->*[=] _CCCL_DEVICE(auto t, auto dX, auto dY) {
    for (const auto ind : t.apply_partition(shape(dX)))
    {
      dY(ind) += alpha * dX(ind);
    }
  };

  ctx.finalize();

  for (size_t i = 0; i < N; i++)
  {
    assert(fabs(Y[i] - (Y0(i) + (alpha * X0(i)))) < 0.0001);
    assert(fabs(X[i] - X0(i)) < 0.0001);
  }
}
