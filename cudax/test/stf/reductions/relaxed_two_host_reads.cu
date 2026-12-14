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
 * @brief Ensure a second reader waits for the copy made when a value is
 *        rebuilt after relaxed accesses
 *
 * The value is rebuilt on the host by a copy from the device into the host
 * instance. The first reader of the host instance does not block, so that the
 * second reader is submitted while the copy is pending: it must wait for it.
 * The relaxed task is delayed to keep the copy pending, and the scenario is
 * repeated because a reader that does not wait is not always ahead of the
 * copy.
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
  const int niter = 16;

  stream_ctx ctx;

  int a[niter];
  for (int i = 0; i < niter; i++)
  {
    a[i] = 17;

    auto handle   = ctx.logical_data(make_slice(&a[i], 1));
    auto redux_op = std::make_shared<slice_reduction_op_sum<int>>();

    // A relaxed access on the device, then the value is rebuilt on the host
    ctx.task(exec_place::device(0), handle.relaxed(redux_op))->*[](cudaStream_t stream, auto s) {
      add<<<1, 1, 0, stream>>>(s.data_handle(), 42);
    };

    ctx.task(exec_place::host(), handle.read())->*[](cudaStream_t stream, auto s) {
      cuda_safe_call(cudaStreamSynchronize(stream));
      EXPECT(s(0) == 17 + 42);
    };

    // The host instance becomes invalid
    ctx.task(exec_place::device(0), handle.rw())->*[](cudaStream_t stream, auto s) {
      add<<<1, 1, 0, stream>>>(s.data_handle(), 1);
    };

    // A delayed relaxed access on the device
    ctx.task(exec_place::device(0), handle.relaxed(redux_op))->*[](cudaStream_t stream, auto s) {
      cuda_safe_call(cudaLaunchHostFunc(stream, delay, nullptr));
      add<<<1, 1, 0, stream>>>(s.data_handle(), 100);
    };

    // The first reader rebuilds the value on the host and does not block
    ctx.task(exec_place::host(), handle.read())->*[](cudaStream_t, auto) {};

    // The second reader must wait for the value to be there
    ctx.task(exec_place::host(), handle.read())->*[](cudaStream_t stream, auto s) {
      cuda_safe_call(cudaStreamSynchronize(stream));
      EXPECT(s(0) == 17 + 42 + 1 + 100);
    };
  }

  ctx.finalize();
}
