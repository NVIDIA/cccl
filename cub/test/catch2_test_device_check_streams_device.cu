// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/detail/check_streams_device_is_current.cuh>
#include <cub/device/device_reduce.cuh>

#include <thrust/detail/raw_pointer_cast.h>

#include <cuda/devices>
#include <cuda/std/cstdint>
#include <cuda/stream>

#include <numeric>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

// Passing a stream from a different device than the current one aborts the process and is therefore tested in
// cub/test/stream_device_check. This file only covers the accepted cases.

CUB_TEST("Stream device check accepts a stream on the current device", "[device][stream]", CUB_SMALL)
{
  // The default streams follow the current device and must always be accepted.
  REQUIRE(cub::detail::check_streams_device_is_current(nullptr) == cudaSuccess);
  REQUIRE(cub::detail::check_streams_device_is_current(cudaStreamLegacy) == cudaSuccess);
  REQUIRE(cub::detail::check_streams_device_is_current(cudaStreamPerThread) == cudaSuccess);

  const cuda::stream stream{cuda::devices[0]};
  REQUIRE(cub::detail::check_streams_device_is_current(stream.get()) == cudaSuccess);
}

CUB_TEST("Stream device check does not break graph capture", "[device][stream]", CUB_SMALL)
{
  // The device of a stream cannot be queried while the stream is capturing. The check must not invalidate the capture.
  const cuda::stream stream{cuda::devices[0]};
  REQUIRE(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal) == cudaSuccess);
  REQUIRE(cub::detail::check_streams_device_is_current(stream.get()) == cudaSuccess);
  cudaGraph_t graph{};
  REQUIRE(cudaStreamEndCapture(stream.get(), &graph) == cudaSuccess);
  REQUIRE(cudaGraphDestroy(graph) == cudaSuccess);
}

CUB_TEST("DeviceReduce works with a stream on the current device", "[device][stream]", CUB_SMALL)
{
  constexpr int num_items = 1024;
  c2h::device_vector<int> d_input(num_items, thrust::no_init);
  c2h::gen(C2H_SEED(1), d_input);
  c2h::device_vector<::cuda::std::int64_t> d_output(1, thrust::no_init);

  const c2h::host_vector<int> h_input = d_input;
  const ::cuda::std::int64_t expected = ::std::accumulate(h_input.begin(), h_input.end(), ::cuda::std::int64_t{0});

  const cuda::stream stream{cuda::devices[0]};

  void* d_temp_storage     = nullptr;
  ::std::size_t temp_bytes = 0;
  REQUIRE(
    cub::DeviceReduce::Sum(
      d_temp_storage,
      temp_bytes,
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_output.data()),
      num_items,
      stream.get())
    == cudaSuccess);

  c2h::device_vector<::cuda::std::uint8_t> temp_storage(temp_bytes, thrust::no_init);
  REQUIRE(
    cub::DeviceReduce::Sum(
      thrust::raw_pointer_cast(temp_storage.data()),
      temp_bytes,
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_output.data()),
      num_items,
      stream.get())
    == cudaSuccess);
  stream.sync();

  const c2h::host_vector<::cuda::std::int64_t> h_output = d_output;
  REQUIRE(h_output[0] == expected);
}
