// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// %PARAM% CCCL_DISABLE_EXCEPTIONS noexc 1

#include <cub/device/device_copy.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/std/mdspan>

#include <cstddef>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

CUB_TEST("DeviceCopy::Copy returns errors without exceptions", "[copy][mdspan]", CUB_SMALL)
{
  using extents_t = cuda::std::dextents<int, 2>;
  thrust::device_vector<int> input{1, 2, 3, 4, 5, 6};
  thrust::device_vector<int> output(6, 0);
  const cuda::std::mdspan<int, extents_t> src(thrust::raw_pointer_cast(input.data()), 2, 3);
  const cuda::std::mdspan<int, extents_t> wrong(thrust::raw_pointer_cast(output.data()), 3, 2);
  REQUIRE(cub::DeviceCopy::Copy(src, wrong) == cudaErrorInvalidValue);

  size_t bytes = 1;
  thrust::device_vector<char> storage(bytes);
  REQUIRE(cub::DeviceCopy::Copy(thrust::raw_pointer_cast(storage.data()), bytes, src, wrong) == cudaErrorInvalidValue);

  const cuda::std::mdspan<int, extents_t, cuda::std::layout_left> dst(thrust::raw_pointer_cast(output.data()), 2, 3);
  REQUIRE_CUDART(cub::DeviceCopy::Copy(src, dst));
  const thrust::device_vector<int> expected{1, 4, 2, 5, 3, 6};
  REQUIRE(output == expected);
}
