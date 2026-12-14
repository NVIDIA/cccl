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
 * @brief Ensure a stale instance is not reduced into when a value is rebuilt
 *        after relaxed accesses
 *
 * The host instance of the data becomes invalid while another invalid host
 * instance is left over from a previous reconstruction. When the value is
 * rebuilt on the host again, the device instance must be copied into the
 * target instance itself: if it is copied into the other one and then reduced
 * into the target, the old content of the target is added to the result.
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
  int a = 17;

  {
    stream_ctx ctx;

    auto handle   = ctx.logical_data(make_slice(&a, 1));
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

    // Another relaxed access on the device, and the value is rebuilt on the host again
    ctx.task(exec_place::device(0), handle.relaxed(redux_op))->*[](cudaStream_t stream, auto s) {
      add<<<1, 1, 0, stream>>>(s.data_handle(), 100);
    };

    ctx.task(exec_place::host(), handle.read())->*[](cudaStream_t stream, auto s) {
      cuda_safe_call(cudaStreamSynchronize(stream));
      EXPECT(s(0) == 17 + 42 + 1 + 100);
    };

    ctx.finalize();
  }

  EXPECT(a == 17 + 42 + 1 + 100);
}
