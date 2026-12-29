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
 * @brief Freeze data in read-only fashion
 *
 */

#include <cuda/experimental/__stf/internal/slice.cuh>
#include <cuda/experimental/__stf/internal/stf_places_into_stf_core.cuh>
#include <cuda/experimental/__stf/stream/interfaces/slice_reduction_ops.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <cstddef>
#include <cstdio>
#include <memory>

using namespace cuda::experimental::stf;

int X0(int i)
{
  return (17 * i) + 45;
}

__global__ void print(slice<int> s)
{
  const int tid      = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  const int nthreads = static_cast<int>(gridDim.x * blockDim.x);

  for (int i = tid; i < s.size(); i += nthreads)
  {
    printf("%d %d\n", i, s(i));
  }
}

static void test_freeze_after_relaxed()
{
  stream_ctx ctx;
  int initial = 7;
  auto x      = ctx.logical_data(make_slice(&initial, 1));
  auto sum    = std::make_shared<slice_reduction_op_sum<int>>();
  ctx.parallel_for(x.shape(), x.relaxed(sum))->*[] _CCCL_DEVICE(size_t i, auto a) {
    a(i) += 5;
  };

  auto frozen = ctx.freeze(x);
  auto stream = ctx.pick_stream();
  auto value  = frozen.get(data_place::current_device(), stream);
  int result  = 0;
  cuda_safe_call(cudaMemcpyAsync(&result, value.data_handle(), sizeof(result), cudaMemcpyDeviceToHost, stream));
  frozen.unfreeze(stream);
  ctx.finalize();
  EXPECT(result == 12);
}

int main()
{
  test_freeze_after_relaxed();

  stream_ctx ctx;

  cudaStream_t stream = ctx.pick_stream();

  const int N = 16;
  int X[N];

  for (int i = 0; i < N; i++)
  {
    X[i] = X0(i);
  }

  auto lX = ctx.logical_data(X).set_symbol("X");
  auto lY = ctx.logical_data(lX.shape()).set_symbol("Y");

  ctx.parallel_for(lX.shape(), lX.rw()).set_symbol("X=2X")->*[] __device__(size_t i, auto x) {
    x(i) *= 2;
  };

  auto fx = ctx.freeze(lX);

  auto dX = fx.get(data_place::current_device(), stream);

  print<<<8, 4, 0, stream>>>(dX);

  ctx.parallel_for(lX.shape(), lX.read(), lY.write()).set_symbol("Y=X")->*[] __device__(size_t i, auto x, auto y) {
    y(i) = x(i);
  };

  fx.unfreeze(stream);

  ctx.parallel_for(lX.shape(), lX.rw()).set_symbol("X+=1")->*[] __device__(size_t i, auto x) {
    x(i) += 1;
  };

  ctx.finalize();

  for (int i = 0; i < N; i++)
  {
    EXPECT(X[i] == (2 * X0(i)) + 1);
  }
}
