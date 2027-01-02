// SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_rotate.cuh>

#include <thrust/device_vector.h>

#include <cuda/stream>

#include <iostream>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/device_and_stream.h>

CUB_TEST("cub::DeviceRotate::Rotate accepts env with stream", "[rotate][env]", CUB_SMALL)
{
  // the test runner may have selected a device other than the first one
  const cuda::stream stream = c2h::make_current_device_stream();

  // example-begin rotate-env
  thrust::device_vector<int> data{0, 1, 2, 3, 4, 5, 6};
  const int middle = 2; // index of the item that becomes the first item

  const cuda::stream_ref stream_ref{stream}; // a stream on the current device

  const auto error = cub::DeviceRotate::Rotate(data.begin(), static_cast<int>(data.size()), middle, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceRotate::Rotate failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{2, 3, 4, 5, 6, 0, 1};
  // example-end rotate-env

  stream.sync();
  REQUIRE(error == cudaSuccess);
  REQUIRE(data == expected);
}
