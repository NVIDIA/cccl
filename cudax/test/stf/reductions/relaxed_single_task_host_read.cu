//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief Ensure the value rebuilt after a single relaxed access on a device
 *        includes the contribution of that access
 *
 * With a single relaxed access on a device, reading the data on the host
 * copies the device instance to the host before reducing it. That copy must
 * wait for the relaxed task: the task is delayed here so that a copy which
 * does not wait reads the instance before the task has contributed to it.
 */

#include <cuda/experimental/__stf/stream/interfaces/slice_reduction_ops.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>

#include <chrono>
#include <memory>
#include <thread>

using namespace cuda::experimental::stf;

__global__ void add(int* ptr, int value)
{
  *ptr = *ptr + value;
}

void CUDART_CB delay(void*)
{
  ::std::this_thread::sleep_for(::std::chrono::milliseconds(20));
}

int main()
{
  // Whether a copy that does not wait is overtaken depends on the streams
  // picked by the runtime, so the scenario is repeated
  const int niter = 16;

  stream_ctx ctx;

  int a[niter];
  for (int i = 0; i < niter; i++)
  {
    a[i] = 17;

    auto handle   = ctx.logical_data(make_slice(&a[i], 1));
    auto redux_op = std::make_shared<slice_reduction_op_sum<int>>();

    ctx.task(handle.relaxed(redux_op))->*[](cudaStream_t stream, auto s) {
      // Hold the stream for a while before the contribution is added
      cuda_safe_call(cudaLaunchHostFunc(stream, delay, nullptr));
      add<<<1, 1, 0, stream>>>(s.data_handle(), 42);
    };

    ctx.task(exec_place::host(), handle.read())->*[](cudaStream_t stream, auto s) {
      cuda_safe_call(cudaStreamSynchronize(stream));
      EXPECT(s(0) == 17 + 42);
    };
  }

  ctx.finalize();

  for (int i = 0; i < niter; i++)
  {
    EXPECT(a[i] == 17 + 42);
  }
}
