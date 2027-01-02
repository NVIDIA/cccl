// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/device/device_copy.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/mdspan>
#include <cuda/std/mdspan>

#include <cstddef>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

void check_status(cudaError_t status)
{
  REQUIRE(status == cudaSuccess);
}

CUB_TEST("DeviceCopy::Copy Mdspan API example", "[copy][mdspan]", CUB_SMALL)
{
  // clang-format off
// example-begin copy-mdspan-example-op
  // Example: Copy a 2D array from row-major to column-major layout
  constexpr int N = 10;
  constexpr int M = 8;

  // Allocate device memory using thrust::device_vector
  thrust::device_vector<float> d_input(N * M);
  thrust::device_vector<float> d_output(N * M, thrust::no_init);

  using extents_t    = cuda::std::extents<int, N, M>;
  using mdspan_in_t  = cuda::std::mdspan<float, extents_t, cuda::std::layout_right>; // row-major
  using mdspan_out_t = cuda::std::mdspan<float, extents_t, cuda::std::layout_left>; // column-major
  // Create mdspans with different layouts
  const mdspan_in_t mdspan_in(thrust::raw_pointer_cast(d_input.data()), extents_t{});
  const mdspan_out_t mdspan_out(thrust::raw_pointer_cast(d_output.data()), extents_t{});

  // Determine temporary device storage requirements
  void*  d_temp_storage     = nullptr;
  size_t temp_storage_bytes = 0;
  auto status = cub::DeviceCopy::Copy(d_temp_storage, temp_storage_bytes, mdspan_in, mdspan_out);
  check_status(status);

  // Allocate temporary storage using thrust::device_vector
  thrust::device_vector<char> temp_storage(temp_storage_bytes, thrust::no_init);
  d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  // Run copy algorithm
  status = cub::DeviceCopy::Copy(d_temp_storage, temp_storage_bytes, mdspan_in, mdspan_out);
  check_status(status);
// example-end copy-mdspan-example-op
  // clang-format on
  REQUIRE(d_input == d_output);
}

CUB_TEST("DeviceCopy::Copy accepts device and managed mdspans", "[copy][mdspan]", CUB_SMALL)
{
  using extents_t = cuda::std::extents<int, 2, 3>;
  thrust::device_vector<int> input{1, 2, 3, 4, 5, 6};
  thrust::device_vector<int> output(6, 0);
  const cuda::device_mdspan<const int, extents_t> src(thrust::raw_pointer_cast(input.data()), extents_t{});
  const cuda::device_mdspan<int, extents_t> dst(thrust::raw_pointer_cast(output.data()), extents_t{});

  SECTION("device to device")
  {
    REQUIRE_CUDART(cub::DeviceCopy::Copy(src, dst));
  }
  SECTION("device to managed to plain")
  {
    int* ptr = nullptr;
    REQUIRE_CUDART(cudaMallocManaged(&ptr, 6 * sizeof(int)));
    const cuda::managed_mdspan<int, extents_t> tmp(ptr, extents_t{});
    const cuda::std::mdspan<int, extents_t> plain(dst.data_handle(), extents_t{});
    size_t bytes = 1;
    thrust::device_vector<char> storage(bytes);
    REQUIRE_CUDART(cub::DeviceCopy::Copy(thrust::raw_pointer_cast(storage.data()), bytes, src, tmp));
    REQUIRE_CUDART(cub::DeviceCopy::Copy(tmp, plain));
    REQUIRE_CUDART(cudaFree(ptr));
  }
  REQUIRE(input == output);
}
