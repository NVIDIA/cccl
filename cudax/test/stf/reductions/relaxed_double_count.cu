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
 * @brief Ensure the value of a logical data is not counted twice when it is
 *        rebuilt after relaxed accesses into one of several valid copies
 *
 * The data has a valid copy on the host and one on device 0 when a relaxed
 * access on device 0 is followed by a write on device 0. The value is rebuilt
 * into the valid copy of device 0, which already holds the value of the data:
 * the host copy must not be reduced into it as well.
 */

#include <cuda/experimental/__stf/stream/interfaces/slice_reduction_ops.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>

#include <memory>

using namespace cuda::experimental::stf;

__global__ void add(int* ptr, int value)
{
  *ptr = *ptr + value;
}

int main()
{
  int ndevs;
  cuda_safe_call(cudaGetDeviceCount(&ndevs));

  if (ndevs < 2)
  {
    fprintf(stderr, "Skipping test: need at least 2 devices.\n");
    return 0;
  }

  int a = 17;

  {
    stream_ctx ctx;

    auto handle   = ctx.logical_data(make_slice(&a, 1));
    auto redux_op = std::make_shared<slice_reduction_op_sum<int>>();

    // A relaxed access on device 1, then the value is rebuilt on the host
    ctx.task(exec_place::device(1), handle.relaxed(redux_op))->*[](cudaStream_t stream, auto s) {
      add<<<1, 1, 0, stream>>>(s.data_handle(), 42);
    };

    ctx.task(exec_place::host(), handle.read())->*[](cudaStream_t stream, auto s) {
      cuda_safe_call(cudaStreamSynchronize(stream));
      EXPECT(s(0) == 17 + 42);
    };

    // A second valid copy, on device 0
    ctx.task(exec_place::device(0), handle.read())->*[](cudaStream_t, auto) {};

    // A relaxed access on device 0
    ctx.task(exec_place::device(0), handle.relaxed(redux_op))->*[](cudaStream_t stream, auto s) {
      add<<<1, 1, 0, stream>>>(s.data_handle(), 100);
    };

    // The value is rebuilt into the valid copy of device 0
    ctx.task(exec_place::device(0), handle.rw())->*[](cudaStream_t stream, auto s) {
      add<<<1, 1, 0, stream>>>(s.data_handle(), 1000);
    };

    ctx.task(exec_place::host(), handle.read())->*[](cudaStream_t stream, auto s) {
      cuda_safe_call(cudaStreamSynchronize(stream));
      EXPECT(s(0) == 17 + 42 + 100 + 1000);
    };

    ctx.finalize();
  }

  EXPECT(a == 17 + 42 + 100 + 1000);
}
