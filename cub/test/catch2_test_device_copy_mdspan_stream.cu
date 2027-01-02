// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// %PARAM% CUDA_API_PER_THREAD_DEFAULT_STREAM ptds 1

#include <cub/device/device_copy.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/std/mdspan>

#include <thread>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

CUB_TEST("DeviceCopy::Copy uses the default stream of the calling thread", "[copy][mdspan]", CUB_SMALL)
{
  using extents_t = cuda::std::extents<int, 2, 3>;
  thrust::device_vector<int> input{1, 2, 3, 4, 5, 6};
  thrust::device_vector<int> output(6, 0);
  const cuda::std::mdspan<int, extents_t> src(thrust::raw_pointer_cast(input.data()), extents_t{});
  const cuda::std::mdspan<int, extents_t, cuda::std::layout_left> dst(
    thrust::raw_pointer_cast(output.data()), extents_t{});
  REQUIRE_CUDART(cudaDeviceSynchronize());

  SECTION("first CUDA call on a new host thread")
  {
    cudaError_t status{};
    std::thread worker([&] {
      status = cub::DeviceCopy::Copy(src, dst);
      if (status == cudaSuccess)
      {
        status = cudaStreamSynchronize(nullptr);
      }
    });
    worker.join();
    REQUIRE_CUDART(status);
  }
  SECTION("capture on the per-thread default stream")
  {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    REQUIRE_CUDART(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal));
    const auto status = cub::DeviceCopy::Copy(src, dst);
    const auto end    = cudaStreamEndCapture(cudaStreamPerThread, &graph);
    REQUIRE_CUDART(status);
    REQUIRE_CUDART(end);
    REQUIRE_CUDART(cudaGraphInstantiate(&exec, graph, 0));
    REQUIRE_CUDART(cudaGraphLaunch(exec, cudaStreamPerThread));
    REQUIRE_CUDART(cudaStreamSynchronize(cudaStreamPerThread));
    REQUIRE_CUDART(cudaGraphExecDestroy(exec));
    REQUIRE_CUDART(cudaGraphDestroy(graph));
  }
  const thrust::device_vector<int> expected{1, 4, 2, 5, 3, 6};
  REQUIRE(output == expected);
}
