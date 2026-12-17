// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/detail/check_streams_device_is_current.cuh>

#include <cuda/stream>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/device_and_stream.h>

// A stream from a different device aborts at kernel launch and is therefore tested in
// cub/test/stream_device_check. This file only covers the accepted cases.

CUB_TEST("Stream device check accepts a stream on the current device", "[device][stream]", CUB_SMALL)
{
  // The default streams follow the current device and must always be accepted.
  REQUIRE(cub::detail::check_streams_device_is_current(nullptr) == cudaSuccess);
  REQUIRE(cub::detail::check_streams_device_is_current(cudaStreamLegacy) == cudaSuccess);
  REQUIRE(cub::detail::check_streams_device_is_current(cudaStreamPerThread) == cudaSuccess);

  const cuda::stream stream = c2h::make_current_device_stream();
  REQUIRE(cub::detail::check_streams_device_is_current(stream.get()) == cudaSuccess);
}

CUB_TEST("Stream device check does not break graph capture", "[device][stream]", CUB_SMALL)
{
  // The device of a stream cannot be queried while the stream is capturing. The check must not invalidate the capture.
  const cuda::stream stream = c2h::make_current_device_stream();
  REQUIRE(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal) == cudaSuccess);
  REQUIRE(cub::detail::check_streams_device_is_current(stream.get()) == cudaSuccess);
  cudaGraph_t graph{};
  REQUIRE(cudaStreamEndCapture(stream.get(), &graph) == cudaSuccess);
  REQUIRE(cudaGraphDestroy(graph) == cudaSuccess);
}
