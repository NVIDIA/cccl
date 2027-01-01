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
 * @brief Ensure two reduce accesses on the same logical data at two data
 *        places are ordered
 *
 * A reduce access overwrites the logical data, so the second reduction must
 * wait for the first one. The first reduction is delayed here, and the result
 * of the second is brought back to the data place of the first: a first
 * reduction that is not ordered before the second completes after that copy
 * and overwrites it.
 */

#include <cuda/experimental/stf.cuh>

#include <chrono>
#include <cstdio>
#include <thread>

using namespace cuda::experimental::stf;

void CUDART_CB delay(void*)
{
  ::std::this_thread::sleep_for(::std::chrono::milliseconds(20));
}

int main()
{
  // The second reduction is performed in managed memory, so that a single
  // device is enough to have two data places
  cudaDeviceProp prop{};
  cuda_safe_call(cudaGetDeviceProperties(&prop, 0));
  if (!prop.concurrentManagedAccess)
  {
    fprintf(stderr, "Concurrent CPU/GPU access not supported, skipping test.\n");
    return 0;
  }

  stream_ctx ctx;

  auto lsum   = ctx.logical_data(shape_of<scalar_view<int>>());
  auto lstart = ctx.logical_data(shape_of<slice<int>>(1));
  auto ldone  = ctx.logical_data(shape_of<slice<int>>(1));

  // The first reduction depends on this task, which holds its stream for a while
  ctx.task(lstart.write())->*[](cudaStream_t stream, auto start) {
    cuda_safe_call(cudaLaunchHostFunc(stream, delay, nullptr));
    cuda_safe_call(cudaMemsetAsync(start.data_handle(), 0, sizeof(int), stream));
  };

  // First reduction, on the device: its result is 3 * 64
  ctx.parallel_for(box(64), lstart.read(), ldone.write(), lsum.reduce(reducer::sum<int>{}))
      ->*[] __device__(size_t i, auto, auto done, auto& sum) {
            if (i == 0)
            {
              done(0) = 1;
            }
            sum += 3;
          };

  // Second reduction, in managed memory: its result is 7
  ctx.parallel_for(box(7), lsum.reduce(reducer::sum<int>{}, data_place::managed()))->*[] __device__(size_t, auto& sum) {
    sum += 1;
  };

  // Bring the result back to the device
  ctx.task(lsum.read())->*[](cudaStream_t, auto) {};

  // Read it on the device once the first reduction has completed
  int res = -1;
  ctx.task(lsum.read(), ldone.read())->*[&res](cudaStream_t stream, auto sum, auto) {
    cuda_safe_call(cudaMemcpyAsync(&res, sum.addr, sizeof(int), cudaMemcpyDeviceToHost, stream));
  };

  ctx.finalize();

  EXPECT(res == 7);
}
