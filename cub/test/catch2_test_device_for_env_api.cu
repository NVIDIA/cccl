// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_for.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/devices>
#include <cuda/stream>

#include <iostream>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

#if _CCCL_STD_VER >= 2020
#  include <cub/device/dispatch/tuning/tuning_for.cuh>

#  include <cuda/execution.tune.h>
#endif // _CCCL_STD_VER >= 2020

// example-begin bulk-square-env-t
struct square_t
{
  int* d_ptr;

  __device__ void operator()(int i) const
  {
    d_ptr[i] *= d_ptr[i];
  }
};
// example-end bulk-square-env-t

// example-begin square-ref-env-t
struct square_ref_t
{
  __device__ void operator()(int& i)
  {
    i *= i;
  }
};
// example-end square-ref-env-t

// example-begin odd-count-env-t
struct odd_count_t
{
  int* d_count;

  __device__ void operator()(int i) const
  {
    if (i % 2 == 1)
    {
      atomicAdd(d_count, 1);
    }
  }
};
// example-end odd-count-env-t

CUB_TEST("cub::DeviceFor::Bulk env-based API", "[for][env]", CUB_SMALL)
{
  // example-begin bulk-env
  auto vec = thrust::device_vector<int>{1, 2, 3, 4};
  const square_t op{thrust::raw_pointer_cast(vec.data())};

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceFor::Bulk(static_cast<int>(vec.size()), op, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceFor::Bulk failed: " << error << '\n';
  }

  const thrust::device_vector<int> expected{1, 4, 9, 16};
  // example-end bulk-env

  stream.sync();
  REQUIRE(error == cudaSuccess);
  REQUIRE(vec == expected);
}

CUB_TEST("cub::DeviceFor::ForEachN env-based API", "[for][env]", CUB_SMALL)
{
  // example-begin for-each-n-env
  auto vec = thrust::device_vector<int>{1, 2, 3, 4};
  const square_ref_t op{};

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceFor::ForEachN(vec.begin(), static_cast<int>(vec.size()), op, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceFor::ForEachN failed: " << error << '\n';
  }

  const thrust::device_vector<int> expected{1, 4, 9, 16};
  // example-end for-each-n-env

  stream.sync();
  REQUIRE(error == cudaSuccess);
  REQUIRE(vec == expected);
}

CUB_TEST("cub::DeviceFor::ForEach env-based API", "[for][env]", CUB_SMALL)
{
  // example-begin for-each-env
  auto vec = thrust::device_vector<int>{1, 2, 3, 4};
  const square_ref_t op{};

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceFor::ForEach(vec.begin(), vec.end(), op, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceFor::ForEach failed: " << error << '\n';
  }

  const thrust::device_vector<int> expected{1, 4, 9, 16};
  // example-end for-each-env

  stream.sync();
  REQUIRE(error == cudaSuccess);
  REQUIRE(vec == expected);
}

CUB_TEST("cub::DeviceFor::ForEachCopyN env-based API", "[for][env]", CUB_SMALL)
{
  // example-begin for-each-copy-n-env
  auto vec   = thrust::device_vector<int>{1, 2, 3, 4};
  auto count = thrust::device_vector<int>(1);
  const odd_count_t op{thrust::raw_pointer_cast(count.data())};

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceFor::ForEachCopyN(vec.begin(), static_cast<int>(vec.size()), op, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceFor::ForEachCopyN failed: " << error << '\n';
  }

  const thrust::device_vector<int> expected_count{2};
  // example-end for-each-copy-n-env

  stream.sync();
  REQUIRE(error == cudaSuccess);
  REQUIRE(count == expected_count);
}

CUB_TEST("cub::DeviceFor::ForEachCopy env-based API", "[for][env]", CUB_SMALL)
{
  // example-begin for-each-copy-env
  auto vec   = thrust::device_vector<int>{1, 2, 3, 4};
  auto count = thrust::device_vector<int>(1);
  const odd_count_t op{thrust::raw_pointer_cast(count.data())};

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  const auto error = cub::DeviceFor::ForEachCopy(vec.begin(), vec.end(), op, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceFor::ForEachCopy failed: " << error << '\n';
  }

  const thrust::device_vector<int> expected_count{2};
  // example-end for-each-copy-env

  stream.sync();
  REQUIRE(error == cudaSuccess);
  REQUIRE(count == expected_count);
}

#if _CCCL_STD_VER >= 2020

// example-begin bulk-policy-selector
struct ForPolicySelector
{
  __host__ __device__ constexpr auto operator()(cuda::compute_capability cc) const -> cub::ForPolicy
  {
    return {.threads_per_block = cc > cuda::compute_capability{9, 0} ? 512 : 256, .items_per_thread = 4};
  }
};
// example-end bulk-policy-selector

CUB_TEST("cub::DeviceFor::Bulk accepts a custom policy selector", "[for][env]", CUB_SMALL)
{
  // example-begin bulk-tuning
  auto vec = thrust::device_vector<int>{1, 2, 3, 4};
  square_t op{thrust::raw_pointer_cast(vec.data())};

  const auto error = cub::DeviceFor::Bulk(static_cast<int>(vec.size()), op, cuda::execution::tune(ForPolicySelector{}));
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceFor::Bulk failed: " << error << '\n';
  }

  thrust::device_vector<int> expected{1, 4, 9, 16};
  // example-end bulk-tuning

  REQUIRE(error == cudaSuccess);
  REQUIRE(vec == expected);
}

#endif // _CCCL_STD_VER >= 2020
