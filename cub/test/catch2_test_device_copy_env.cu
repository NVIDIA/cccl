// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_copy.cuh>
#include <cub/device/dispatch/tuning/tuning_batch_memcpy.cuh>

#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/memory.h>

#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/iterator>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include <c2h/catch2_test_helper.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceCopy::Batched, device_copy_batched);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

template <typename T>
struct index_to_ptr
{
  T* base;
  const int* offsets;
  __host__ __device__ __forceinline__ T* operator()(int index) const
  {
    return base + offsets[index];
  }
};

struct get_size
{
  const int* offsets;
  __host__ __device__ __forceinline__ int operator()(int index) const
  {
    return offsets[index + 1] - offsets[index];
  }
};

#if TEST_LAUNCH == 0

CUB_TEST_CASE("DeviceCopy::Batched works with default environment", "[copy][device]", CUB_SMALL)
{
  // 3 ranges: [10, 20], [30, 40, 50], [60]
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, 0);
  auto d_offsets = c2h::device_vector<int>{0, 2, 5, 6};

  const int num_ranges = 3;

  const thrust::counting_iterator<int> iota(0);
  const auto input_it = thrust::make_transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = thrust::make_transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto sizes = thrust::make_transform_iterator(iota, get_size{thrust::raw_pointer_cast(d_offsets.data())});

  REQUIRE(cudaSuccess == cub::DeviceCopy::Batched(input_it, output_it, sizes, num_ranges));

  REQUIRE(d_dst == d_src);
}

#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceCopy::Batched uses environment", "[copy][device]", CUB_SMALL)
{
  // 3 ranges: [10, 20], [30, 40, 50], [60]
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, 0);
  auto d_offsets = c2h::device_vector<int>{0, 2, 5, 6};

  const int num_ranges = 3;

  const thrust::counting_iterator<int> iota(0);
  const auto input_it = thrust::make_transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = thrust::make_transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto sizes = thrust::make_transform_iterator(iota, get_size{thrust::raw_pointer_cast(d_offsets.data())});

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess == cub::DeviceCopy::Batched(nullptr, expected_bytes_allocated, input_it, output_it, sizes, num_ranges));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_copy_batched(input_it, output_it, sizes, num_ranges, env);

  REQUIRE(d_dst == d_src);
}

CUB_TEST_CASE("DeviceCopy::Batched uses custom stream", "[copy][device]", CUB_SMALL)
{
  // 3 ranges: [10, 20], [30, 40, 50], [60]
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, 0);
  auto d_offsets = c2h::device_vector<int>{0, 2, 5, 6};

  const int num_ranges = 3;

  const thrust::counting_iterator<int> iota(0);
  const auto input_it = thrust::make_transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = thrust::make_transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto sizes = thrust::make_transform_iterator(iota, get_size{thrust::raw_pointer_cast(d_offsets.data())});

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess == cub::DeviceCopy::Batched(nullptr, expected_bytes_allocated, input_it, output_it, sizes, num_ranges));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  device_copy_batched(input_it, output_it, sizes, num_ranges, env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));
  REQUIRE(d_dst == d_src);
  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

template <int BlockThreads>
struct batch_copy_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::BatchedCopyPolicy
  {
    return {
      cub::BatchedCopyAlgorithm::lookback,
      {
        {BlockThreads, 4, 8, false, 256 * 32, 128, 8 * 1024, {}, {}},
        {256, 32},
      },
    };
  }
};

template <int BlockThreads>
struct batch_copy_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability /*cc*/, cub::BatchedCopyPolicy policy) const
    -> cub::BatchedCopyPolicy
  {
    policy.lookback.small_buffer.threads_per_block = BlockThreads;
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

#if TEST_LAUNCH != 1

CUB_TEST("DeviceCopy::Batched can be tuned", "[copy][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  // 3 ranges of 2 ints each
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, 0);
  auto d_offsets = c2h::device_vector<int>{0, 2, 4, 6};

  const int num_ranges          = 3;
  constexpr int items_per_range = 2;

  const cuda::counting_iterator<int> iota(0);
  const auto input_it = cuda::make_transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = thrust::make_transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});

  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator sizes(items_per_range, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env = cuda::execution::tune(batch_copy_tuning<target_block_size>{});

  device_copy_batched(input_it, output_it, sizes, num_ranges, env);

  REQUIRE(d_dst == d_src);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceCopy::Batched tuning can be modified", "[copy][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production

  // 3 ranges of 2 ints each
  auto d_src     = c2h::device_vector<int>{10, 20, 30, 40, 50, 60};
  auto d_dst     = c2h::device_vector<int>(6, thrust::no_init);
  auto d_offsets = c2h::device_vector<int>{0, 2, 4, 6};

  const int num_ranges          = 3;
  constexpr int items_per_range = 2;

  const cuda::counting_iterator<int> iota(0);
  const auto input_it = cuda::make_transform_iterator(
    iota, index_to_ptr<const int>{thrust::raw_pointer_cast(d_src.data()), thrust::raw_pointer_cast(d_offsets.data())});
  const auto output_it = thrust::make_transform_iterator(
    iota, index_to_ptr<int>{thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_offsets.data())});

  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator sizes(items_per_range, thrust::raw_pointer_cast(d_block_size.data()));

  // the default tuning must not already use the target block size, otherwise the test passes vacuously
  {
    device_copy_batched(input_it, output_it, sizes, num_ranges, stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  const auto env = cuda::execution::tune(batch_copy_tuning_transform<target_block_size>{});

  device_copy_batched(input_it, output_it, sizes, num_ranges, env);

  REQUIRE(d_dst == d_src);
  REQUIRE(d_block_size[0] == target_block_size);
}

#endif // TEST_LAUNCH != 1
