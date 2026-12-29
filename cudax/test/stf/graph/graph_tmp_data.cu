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
 * @brief Ensure temporary data are destroyed
 *
 */

#include <cuda/experimental/__stf/graph/graph_ctx.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <cmath>
#include <cstddef>
#include <string>

using namespace cuda::experimental::stf;

double X0(int i)
{
  return sin((double) i);
}

__global__ void dummy() {}

static void test_device_scratch()
{
  graph_ctx ctx;
  int* result = nullptr;
  cuda_safe_call(cudaMalloc(&result, sizeof(int)));
  cuda_safe_call(cudaMemset(result, 0, sizeof(int)));
  auto x = ctx.logical_data(make_slice(result, 1), data_place::current_device());
  // Two blocks force the outer level to use device storage.
  auto spec = par<2>(mem(32 * sizeof(int)), con<32>());
  ctx.launch(spec, exec_place::current_device(), x.rw())->*[] _CCCL_DEVICE(auto th, auto out) {
    if (th.rank() == 0)
    {
      auto tmp = th.template storage<int>(0);
      if (tmp.data_handle() && tmp.size() == 32)
      {
        // Force a real access at the end of the allocation on both launches.
        volatile int* ptr = tmp.data_handle();
        ptr[31]           = out(0) + 1;
        out(0)            = ptr[31];
      }
    }
  };

  auto exec = ctx.instantiate();
  cuda_safe_call(cudaGraphLaunch(*exec, nullptr));
  cuda_safe_call(cudaGraphLaunch(*exec, nullptr));
  int value = 0;
  cuda_safe_call(cudaMemcpy(&value, result, sizeof(value), cudaMemcpyDeviceToHost));
  cuda_safe_call(cudaFree(result));
  EXPECT(value == 2);
}

int main()
{
  test_device_scratch();

  //    stream_ctx ctx;
  graph_ctx ctx;
  const int N = 16;
  double X[N];

  for (int i = 0; i < N; i++)
  {
    X[i] = X0(i);
  }

  auto lX = ctx.logical_data(X);

  for (int i = 0; i < 10; i++)
  {
    // fprintf(stderr, "START loop %ld\n", i);
    auto lY = ctx.logical_data(lX.shape());
    lY.set_symbol("tmp" + std::to_string(i));

    // fprintf(stderr, "START pfor %ld\n", i);
    ctx.parallel_for(lX.shape(), lX.rw(), lY.write())->*[] _CCCL_DEVICE(size_t ind, auto dX, auto dY) {
      dY(ind) = dX(ind);
      dX(ind) = dY(ind) + 1.0;
    };
    // fprintf(stderr, "End loop %ld\n", i);
  }
  // fprintf(stderr, "OVER...\n");

  ctx.finalize();
}
