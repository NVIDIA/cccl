// SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_rotate.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cstddef>
#include <iostream>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

CUB_TEST("DeviceRotate::Rotate API example", "[rotate][device]", CUB_SMALL)
{
  // example-begin rotate
  thrust::device_vector<int> data{0, 1, 2, 3, 4, 5, 6};
  const int middle = 2; // index of the item that becomes the first item

  // 1) Get temp storage size
  std::size_t temp_storage_bytes = 0;
  const auto query_error =
    cub::DeviceRotate::Rotate(nullptr, temp_storage_bytes, data.begin(), static_cast<int>(data.size()), middle);
  if (query_error != cudaSuccess)
  {
    std::cerr << "cub::DeviceRotate::Rotate failed with status: " << query_error << '\n';
  }

  // 2) Allocate temp storage
  thrust::device_vector<char> temp_storage(temp_storage_bytes, thrust::no_init);

  // 3) Perform rotate operation
  const auto error = cub::DeviceRotate::Rotate(
    thrust::raw_pointer_cast(temp_storage.data()),
    temp_storage_bytes,
    data.begin(),
    static_cast<int>(data.size()),
    middle);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceRotate::Rotate failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{2, 3, 4, 5, 6, 0, 1};
  // example-end rotate
  REQUIRE(query_error == cudaSuccess);
  REQUIRE(error == cudaSuccess);
  REQUIRE(data == expected);
}
