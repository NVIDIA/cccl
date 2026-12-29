// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/double_buffer.cuh>
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/detail/null_type.cuh> // IWYU pragma: keep
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_radix_sort.cuh>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>

#include <cuda/__cccl_config>
#include <cuda/__functional/call_or.h> // IWYU pragma: keep
#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "stream_registry_factory.h" // IWYU pragma: keep
#include <c2h/catch2_test_helper.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedRadixSort::SortPairs, sort_pairs);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedRadixSort::SortPairsDescending, sort_pairs_descending);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedRadixSort::SortKeys, sort_keys);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedRadixSort::SortKeysDescending, sort_keys_descending);

DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedRadixSort::SortKeys, sort_keys_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedRadixSort::SortKeysDescending, sort_keys_descending_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedRadixSort::SortPairs, sort_pairs_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedRadixSort::SortPairsDescending, sort_pairs_descending_two_phase);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

#if TEST_LAUNCH == 0

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortPairs works with default environment",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortPairs(
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      thrust::raw_pointer_cast(values_in.data()),
      thrust::raw_pointer_cast(values_out.data()),
      static_cast<int>(keys_in.size()),
      3,
      offsets.begin(),
      offsets.begin() + 1));

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  const c2h::device_vector<int> expected_values{1, 2, 0, 5, 4, 3, 6};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortPairsDescending works with default environment",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortPairsDescending(
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      thrust::raw_pointer_cast(values_in.data()),
      thrust::raw_pointer_cast(values_out.data()),
      static_cast<int>(keys_in.size()),
      3,
      offsets.begin(),
      offsets.begin() + 1));

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  const c2h::device_vector<int> expected_values{0, 2, 1, 6, 3, 4, 5};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortKeys works with default environment",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortKeys(
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      static_cast<int>(keys_in.size()),
      3,
      offsets.begin(),
      offsets.begin() + 1));

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  REQUIRE(keys_out == expected_keys);
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortKeysDescending works with default environment",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortKeysDescending(
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      static_cast<int>(keys_in.size()),
      3,
      offsets.begin(),
      offsets.begin() + 1));

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  REQUIRE(keys_out == expected_keys);
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortKeys DoubleBuffer works with default environment",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_alt = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys_buf.data()), thrust::raw_pointer_cast(keys_alt.data()));

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedRadixSort::SortKeys(
            d_keys, static_cast<int>(keys_buf.size()), 3, offsets.begin(), offsets.begin() + 1));

  const c2h::device_vector<int> result_keys(
    thrust::device_pointer_cast(d_keys.Current()), thrust::device_pointer_cast(d_keys.Current()) + 7);

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  REQUIRE(result_keys == expected_keys);
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortKeysDescending DoubleBuffer works with default environment",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_alt = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys_buf.data()), thrust::raw_pointer_cast(keys_alt.data()));

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedRadixSort::SortKeysDescending(
            d_keys, static_cast<int>(keys_buf.size()), 3, offsets.begin(), offsets.begin() + 1));

  const c2h::device_vector<int> result_keys(
    thrust::device_pointer_cast(d_keys.Current()), thrust::device_pointer_cast(d_keys.Current()) + 7);

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  REQUIRE(result_keys == expected_keys);
}

#endif

CUB_TEST("DeviceSegmentedRadixSort::SortPairs uses environment", "[segmented_radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortPairs(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      thrust::raw_pointer_cast(values_in.data()),
      thrust::raw_pointer_cast(values_out.data()),
      static_cast<cuda::std::int64_t>(keys_in.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  sort_pairs(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    static_cast<int>(keys_in.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  const c2h::device_vector<int> expected_values{1, 2, 0, 5, 4, 3, 6};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST("DeviceSegmentedRadixSort::SortPairsDescending uses environment", "[segmented_radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortPairsDescending(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      thrust::raw_pointer_cast(values_in.data()),
      thrust::raw_pointer_cast(values_out.data()),
      static_cast<cuda::std::int64_t>(keys_in.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  sort_pairs_descending(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    static_cast<int>(keys_in.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  const c2h::device_vector<int> expected_values{0, 2, 1, 6, 3, 4, 5};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

CUB_TEST("DeviceSegmentedRadixSort::SortKeys uses environment", "[segmented_radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortKeys(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      static_cast<cuda::std::int64_t>(keys_in.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  sort_keys(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    static_cast<int>(keys_in.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  REQUIRE(keys_out == expected_keys);
}

CUB_TEST("DeviceSegmentedRadixSort::SortKeysDescending uses environment", "[segmented_radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortKeysDescending(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      static_cast<cuda::std::int64_t>(keys_in.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  sort_keys_descending(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    static_cast<int>(keys_in.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  REQUIRE(keys_out == expected_keys);
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortPairs uses custom stream", "[segmented_radix_sort][device]", CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortPairs(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      thrust::raw_pointer_cast(values_in.data()),
      thrust::raw_pointer_cast(values_out.data()),
      static_cast<cuda::std::int64_t>(keys_in.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  sort_pairs(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    static_cast<int>(keys_in.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  const c2h::device_vector<int> expected_values{1, 2, 0, 5, 4, 3, 6};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortPairsDescending uses custom stream",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in    = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out   = c2h::device_vector<int>(7);
  auto values_in  = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_out = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortPairsDescending(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      thrust::raw_pointer_cast(values_in.data()),
      thrust::raw_pointer_cast(values_out.data()),
      static_cast<cuda::std::int64_t>(keys_in.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  sort_pairs_descending(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    static_cast<int>(keys_in.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  const c2h::device_vector<int> expected_values{0, 2, 1, 6, 3, 4, 5};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortKeys uses custom stream", "[segmented_radix_sort][device]", CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortKeys(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      static_cast<cuda::std::int64_t>(keys_in.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  sort_keys(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    static_cast<int>(keys_in.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  REQUIRE(keys_out == expected_keys);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortKeysDescending uses custom stream",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_in  = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_out = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortKeysDescending(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      static_cast<cuda::std::int64_t>(keys_in.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  sort_keys_descending(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    static_cast<int>(keys_in.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  REQUIRE(keys_out == expected_keys);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

CUB_TEST("DeviceSegmentedRadixSort::SortKeys DoubleBuffer uses environment", "[segmented_radix_sort][device]", CUB_SMALL)
{
  auto keys_buf = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_alt = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys_buf.data()), thrust::raw_pointer_cast(keys_alt.data()));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortKeys(
      nullptr,
      expected_bytes_allocated,
      d_keys,
      static_cast<cuda::std::int64_t>(keys_buf.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  sort_keys(
    d_keys,
    static_cast<int>(keys_buf.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> result_keys(
    thrust::device_pointer_cast(d_keys.Current()), thrust::device_pointer_cast(d_keys.Current()) + 7);

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  REQUIRE(result_keys == expected_keys);
}

CUB_TEST("DeviceSegmentedRadixSort::SortKeysDescending DoubleBuffer uses environment",
         "[segmented_radix_sort][device]",
         CUB_SMALL)
{
  auto keys_buf = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_alt = c2h::device_vector<int>(7);
  auto offsets  = c2h::device_vector<int>{0, 3, 3, 7};

  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys_buf.data()), thrust::raw_pointer_cast(keys_alt.data()));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortKeysDescending(
      nullptr,
      expected_bytes_allocated,
      d_keys,
      static_cast<cuda::std::int64_t>(keys_buf.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  sort_keys_descending(
    d_keys,
    static_cast<int>(keys_buf.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> result_keys(
    thrust::device_pointer_cast(d_keys.Current()), thrust::device_pointer_cast(d_keys.Current()) + 7);

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  REQUIRE(result_keys == expected_keys);
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortPairs DoubleBuffer works with default environment",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_alt   = c2h::device_vector<int>(7);
  auto values_buf = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_alt = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys_buf.data()), thrust::raw_pointer_cast(keys_alt.data()));
  cub::DoubleBuffer<int> d_values(
    thrust::raw_pointer_cast(values_buf.data()), thrust::raw_pointer_cast(values_alt.data()));

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedRadixSort::SortPairs(
            d_keys, d_values, static_cast<int>(keys_buf.size()), 3, offsets.begin(), offsets.begin() + 1));

  const c2h::device_vector<int> result_keys(
    thrust::device_pointer_cast(d_keys.Current()), thrust::device_pointer_cast(d_keys.Current()) + 7);
  const c2h::device_vector<int> result_values(
    thrust::device_pointer_cast(d_values.Current()), thrust::device_pointer_cast(d_values.Current()) + 7);

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  const c2h::device_vector<int> expected_values{1, 2, 0, 5, 4, 3, 6};
  REQUIRE(result_keys == expected_keys);
  REQUIRE(result_values == expected_values);
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortPairsDescending DoubleBuffer works with default environment",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_alt   = c2h::device_vector<int>(7);
  auto values_buf = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_alt = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys_buf.data()), thrust::raw_pointer_cast(keys_alt.data()));
  cub::DoubleBuffer<int> d_values(
    thrust::raw_pointer_cast(values_buf.data()), thrust::raw_pointer_cast(values_alt.data()));

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedRadixSort::SortPairsDescending(
            d_keys, d_values, static_cast<int>(keys_buf.size()), 3, offsets.begin(), offsets.begin() + 1));

  const c2h::device_vector<int> result_keys(
    thrust::device_pointer_cast(d_keys.Current()), thrust::device_pointer_cast(d_keys.Current()) + 7);
  const c2h::device_vector<int> result_values(
    thrust::device_pointer_cast(d_values.Current()), thrust::device_pointer_cast(d_values.Current()) + 7);

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  const c2h::device_vector<int> expected_values{0, 2, 1, 6, 3, 4, 5};
  REQUIRE(result_keys == expected_keys);
  REQUIRE(result_values == expected_values);
}

CUB_TEST("DeviceSegmentedRadixSort::SortPairs DoubleBuffer uses environment",
         "[segmented_radix_sort][device]",
         CUB_SMALL)
{
  auto keys_buf   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_alt   = c2h::device_vector<int>(7);
  auto values_buf = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_alt = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys_buf.data()), thrust::raw_pointer_cast(keys_alt.data()));
  cub::DoubleBuffer<int> d_values(
    thrust::raw_pointer_cast(values_buf.data()), thrust::raw_pointer_cast(values_alt.data()));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortPairs(
      nullptr,
      expected_bytes_allocated,
      d_keys,
      d_values,
      static_cast<cuda::std::int64_t>(keys_buf.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  sort_pairs(
    d_keys,
    d_values,
    static_cast<int>(keys_buf.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> result_keys(
    thrust::device_pointer_cast(d_keys.Current()), thrust::device_pointer_cast(d_keys.Current()) + 7);
  const c2h::device_vector<int> result_values(
    thrust::device_pointer_cast(d_values.Current()), thrust::device_pointer_cast(d_values.Current()) + 7);

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  const c2h::device_vector<int> expected_values{1, 2, 0, 5, 4, 3, 6};
  REQUIRE(result_keys == expected_keys);
  REQUIRE(result_values == expected_values);
}

CUB_TEST("DeviceSegmentedRadixSort::SortPairsDescending DoubleBuffer uses environment",
         "[segmented_radix_sort][device]",
         CUB_SMALL)
{
  auto keys_buf   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_alt   = c2h::device_vector<int>(7);
  auto values_buf = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_alt = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys_buf.data()), thrust::raw_pointer_cast(keys_alt.data()));
  cub::DoubleBuffer<int> d_values(
    thrust::raw_pointer_cast(values_buf.data()), thrust::raw_pointer_cast(values_alt.data()));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortPairsDescending(
      nullptr,
      expected_bytes_allocated,
      d_keys,
      d_values,
      static_cast<cuda::std::int64_t>(keys_buf.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  sort_pairs_descending(
    d_keys,
    d_values,
    static_cast<int>(keys_buf.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  const c2h::device_vector<int> result_keys(
    thrust::device_pointer_cast(d_keys.Current()), thrust::device_pointer_cast(d_keys.Current()) + 7);
  const c2h::device_vector<int> result_values(
    thrust::device_pointer_cast(d_values.Current()), thrust::device_pointer_cast(d_values.Current()) + 7);

  const c2h::device_vector<int> expected_keys{8, 7, 6, 9, 5, 3, 0};
  const c2h::device_vector<int> expected_values{0, 2, 1, 6, 3, 4, 5};
  REQUIRE(result_keys == expected_keys);
  REQUIRE(result_values == expected_values);
}

CUB_TEST_CASE("DeviceSegmentedRadixSort::SortPairs DoubleBuffer uses custom stream",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  auto keys_buf   = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto keys_alt   = c2h::device_vector<int>(7);
  auto values_buf = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto values_alt = c2h::device_vector<int>(7);
  auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};

  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys_buf.data()), thrust::raw_pointer_cast(keys_alt.data()));
  cub::DoubleBuffer<int> d_values(
    thrust::raw_pointer_cast(values_buf.data()), thrust::raw_pointer_cast(values_alt.data()));

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedRadixSort::SortPairs(
      nullptr,
      expected_bytes_allocated,
      d_keys,
      d_values,
      static_cast<cuda::std::int64_t>(keys_buf.size()),
      static_cast<cuda::std::int64_t>(3),
      offsets.begin(),
      offsets.begin() + 1));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  sort_pairs(
    d_keys,
    d_values,
    static_cast<int>(keys_buf.size()),
    3,
    offsets.begin(),
    offsets.begin() + 1,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> result_keys(
    thrust::device_pointer_cast(d_keys.Current()), thrust::device_pointer_cast(d_keys.Current()) + 7);
  const c2h::device_vector<int> result_values(
    thrust::device_pointer_cast(d_values.Current()), thrust::device_pointer_cast(d_values.Current()) + 7);

  const c2h::device_vector<int> expected_keys{6, 7, 8, 0, 3, 5, 9};
  const c2h::device_vector<int> expected_values{1, 2, 0, 5, 4, 3, 6};
  REQUIRE(result_keys == expected_keys);
  REQUIRE(result_values == expected_values);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

// Radix sort does not accept user-provided functors or iterators, so we cannot use the block_size_extracting_op
// approach. Instead, we pass block_size_extracting_constant_iterator for the offsets, which records blockDim.x when
// dereferenced on the device. A custom policy selector sets threads_per_block, and we verify the recorded block size
// matches.
template <typename KeyT, typename ValueT, int ThreadsPerBlock>
struct segmented_radix_sort_block_size_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::SegmentedRadixSortPolicy
  {
    using default_selector_t = cub::detail::segmented_radix_sort::policy_selector_from_types<KeyT, ValueT, int>;
    auto policy              = default_selector_t{}(cc);
    policy.regular_pass.threads_per_block   = ThreadsPerBlock;
    policy.alternate_pass.threads_per_block = ThreadsPerBlock;
    return policy;
  }
};

template <int ThreadsPerBlock>
struct segmented_radix_sort_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::SegmentedRadixSortPolicy policy) const
    -> cub::SegmentedRadixSortPolicy
  {
    policy.regular_pass.threads_per_block   = ThreadsPerBlock;
    policy.alternate_pass.threads_per_block = ThreadsPerBlock;
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

#if TEST_LAUNCH != 1

CUB_TEST("DeviceSegmentedRadixSort::SortPairs can be tuned", "[segmented_radix_sort][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  auto keys_in    = c2h::device_vector<int>(10'000);
  auto keys_out   = c2h::device_vector<int>(10'000);
  auto values_in  = c2h::device_vector<int>(10'000);
  auto values_out = c2h::device_vector<int>(10'000);
  c2h::device_vector<unsigned int> d_block_size(1, 0);

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env = cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, int, target_block_size>{});

  sort_pairs(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    static_cast<cuda::std::int64_t>(keys_in.size()),
    cuda::std::int64_t{1},
    d_begin_offsets,
    d_end_offsets,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceSegmentedRadixSort::SortPairs tuning can be modified", "[segmented_radix_sort][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production

  auto keys_in    = c2h::device_vector<int>(10'000);
  auto keys_out   = c2h::device_vector<int>(10'000, thrust::no_init);
  auto values_in  = c2h::device_vector<int>(10'000);
  auto values_out = c2h::device_vector<int>(10'000, thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1, 0);

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));

  {
    sort_pairs(
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      thrust::raw_pointer_cast(values_in.data()),
      thrust::raw_pointer_cast(values_out.data()),
      static_cast<cuda::std::int64_t>(keys_in.size()),
      cuda::std::int64_t{1},
      d_begin_offsets,
      d_end_offsets,
      0,
      static_cast<int>(sizeof(int) * 8),
      stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  const auto env = cuda::execution::tune(segmented_radix_sort_tuning_transform<target_block_size>{});

  sort_pairs(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    static_cast<cuda::std::int64_t>(keys_in.size()),
    cuda::std::int64_t{1},
    d_begin_offsets,
    d_end_offsets,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceSegmentedRadixSort::SortPairsDescending can be tuned",
         "[segmented_radix_sort][device]",
         CUB_SMALL,
         block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  auto keys_in    = c2h::device_vector<int>(10'000);
  auto keys_out   = c2h::device_vector<int>(10'000);
  auto values_in  = c2h::device_vector<int>(10'000);
  auto values_out = c2h::device_vector<int>(10'000);
  c2h::device_vector<unsigned int> d_block_size(1, 0);

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env = cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, int, target_block_size>{});

  sort_pairs_descending(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    static_cast<cuda::std::int64_t>(keys_in.size()),
    cuda::std::int64_t{1},
    d_begin_offsets,
    d_end_offsets,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceSegmentedRadixSort::SortKeys can be tuned", "[segmented_radix_sort][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  auto keys_in  = c2h::device_vector<int>(10'000);
  auto keys_out = c2h::device_vector<int>(10'000);
  c2h::device_vector<unsigned int> d_block_size(1, 0);

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env =
    cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, cub::NullType, target_block_size>{});

  sort_keys(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    static_cast<cuda::std::int64_t>(keys_in.size()),
    cuda::std::int64_t{1},
    d_begin_offsets,
    d_end_offsets,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST(
  "DeviceSegmentedRadixSort::SortKeysDescending can be tuned", "[segmented_radix_sort][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  auto keys_in  = c2h::device_vector<int>(10'000);
  auto keys_out = c2h::device_vector<int>(10'000);
  c2h::device_vector<unsigned int> d_block_size(1, 0);

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env =
    cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, cub::NullType, target_block_size>{});

  sort_keys_descending(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    static_cast<cuda::std::int64_t>(keys_in.size()),
    cuda::std::int64_t{1},
    d_begin_offsets,
    d_end_offsets,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceSegmentedRadixSort::SortPairs DoubleBuffer can be tuned",
         "[segmented_radix_sort][device]",
         CUB_SMALL,
         block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  auto keys       = c2h::device_vector<int>(10'000);
  auto alt_keys   = c2h::device_vector<int>(10'000);
  auto values     = c2h::device_vector<int>(10'000);
  auto alt_values = c2h::device_vector<int>(10'000);
  c2h::device_vector<unsigned int> d_block_size(1, 0);

  // NOLINTNEXTLINE(misc-const-correctness)
  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys.data()), thrust::raw_pointer_cast(alt_keys.data()));
  // NOLINTNEXTLINE(misc-const-correctness)
  cub::DoubleBuffer<int> d_values(thrust::raw_pointer_cast(values.data()), thrust::raw_pointer_cast(alt_values.data()));

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env = cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, int, target_block_size>{});

  sort_pairs(
    d_keys,
    d_values,
    static_cast<cuda::std::int64_t>(keys.size()),
    cuda::std::int64_t{1},
    d_begin_offsets,
    d_end_offsets,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceSegmentedRadixSort::SortPairsDescending DoubleBuffer can be tuned",
         "[segmented_radix_sort][device]",
         CUB_SMALL,
         block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  auto keys       = c2h::device_vector<int>(10'000);
  auto alt_keys   = c2h::device_vector<int>(10'000);
  auto values     = c2h::device_vector<int>(10'000);
  auto alt_values = c2h::device_vector<int>(10'000);
  c2h::device_vector<unsigned int> d_block_size(1, 0);

  // NOLINTNEXTLINE(misc-const-correctness)
  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys.data()), thrust::raw_pointer_cast(alt_keys.data()));
  // NOLINTNEXTLINE(misc-const-correctness)
  cub::DoubleBuffer<int> d_values(thrust::raw_pointer_cast(values.data()), thrust::raw_pointer_cast(alt_values.data()));

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env = cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, int, target_block_size>{});

  sort_pairs_descending(
    d_keys,
    d_values,
    static_cast<cuda::std::int64_t>(keys.size()),
    cuda::std::int64_t{1},
    d_begin_offsets,
    d_end_offsets,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceSegmentedRadixSort::SortKeys DoubleBuffer can be tuned",
         "[segmented_radix_sort][device]",
         CUB_SMALL,
         block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  auto keys     = c2h::device_vector<int>(10'000);
  auto alt_keys = c2h::device_vector<int>(10'000);
  c2h::device_vector<unsigned int> d_block_size(1, 0);

  // NOLINTNEXTLINE(misc-const-correctness)
  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys.data()), thrust::raw_pointer_cast(alt_keys.data()));

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env =
    cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, cub::NullType, target_block_size>{});

  sort_keys(
    d_keys,
    static_cast<cuda::std::int64_t>(keys.size()),
    cuda::std::int64_t{1},
    d_begin_offsets,
    d_end_offsets,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceSegmentedRadixSort::SortKeysDescending DoubleBuffer can be tuned",
         "[segmented_radix_sort][device]",
         CUB_SMALL,
         block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  auto keys     = c2h::device_vector<int>(10'000);
  auto alt_keys = c2h::device_vector<int>(10'000);
  c2h::device_vector<unsigned int> d_block_size(1, 0);

  // NOLINTNEXTLINE(misc-const-correctness)
  cub::DoubleBuffer<int> d_keys(thrust::raw_pointer_cast(keys.data()), thrust::raw_pointer_cast(alt_keys.data()));

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env =
    cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, cub::NullType, target_block_size>{});

  sort_keys_descending(
    d_keys,
    static_cast<cuda::std::int64_t>(keys.size()),
    cuda::std::int64_t{1},
    d_begin_offsets,
    d_end_offsets,
    0,
    static_cast<int>(sizeof(int) * 8),
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

#endif // TEST_LAUNCH != 1

// The graph launch appends its own stream argument, which cannot be combined with an environment
#if TEST_LAUNCH != 2

constexpr int key_bits = sizeof(int) * 8;

c2h::device_vector<int> sorted_keys(bool descending)
{
  return descending ? c2h::device_vector<int>{8, 7, 6, 9, 5, 3, 0} : c2h::device_vector<int>{6, 7, 8, 0, 3, 5, 9};
}

template <class... Args>
cudaError_t sort_keys_direct(bool descending, Args&&... args)
{
  return descending ? cub::DeviceSegmentedRadixSort::SortKeysDescending(cuda::std::forward<Args>(args)...)
                    : cub::DeviceSegmentedRadixSort::SortKeys(cuda::std::forward<Args>(args)...);
}

template <class... Args>
void launch_sort_keys_two_phase(bool descending, Args... args)
{
  if (descending)
  {
    sort_keys_descending_two_phase(args...);
  }
  else
  {
    sort_keys_two_phase(args...);
  }
}

c2h::device_vector<int> sorted_values(bool descending)
{
  return descending ? c2h::device_vector<int>{0, 2, 1, 6, 3, 4, 5} : c2h::device_vector<int>{1, 2, 0, 5, 4, 3, 6};
}

template <class... Args>
cudaError_t sort_pairs_direct(bool descending, Args&&... args)
{
  return descending ? cub::DeviceSegmentedRadixSort::SortPairsDescending(cuda::std::forward<Args>(args)...)
                    : cub::DeviceSegmentedRadixSort::SortPairs(cuda::std::forward<Args>(args)...);
}

template <class... Args>
void launch_sort_pairs_two_phase(bool descending, Args... args)
{
  if (descending)
  {
    sort_pairs_descending_two_phase(args...);
  }
  else
  {
    sort_pairs_two_phase(args...);
  }
}

template <class EnvT, class TwoPhaseFn>
void run_two_phase(const EnvT& env, TwoPhaseFn two_phase)
{
  const stream_scope scope{cuda::__call_or(cuda::get_stream, cuda::stream_ref{cudaStream_t{}}, env).get()};

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == two_phase(nullptr, temp_storage_bytes));

  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  REQUIRE(cudaSuccess == two_phase(thrust::raw_pointer_cast(temp_storage.data()), temp_storage_bytes));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

#  if TEST_LAUNCH == 0

// The launch wrappers copy their arguments, which the non-copyable streams of test_with_custom_streams do not allow
CUB_TEST_CASE("DeviceSegmentedRadixSort keys two-phase works with custom streams",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  const bool descending = GENERATE(false, true);
  const auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};
  auto keys             = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto alt_keys         = c2h::device_vector<int>(7, thrust::no_init);
  int* d_keys_buf       = thrust::raw_pointer_cast(keys.data());
  int* d_keys_alt       = thrust::raw_pointer_cast(alt_keys.data());

  SECTION("pointers")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return sort_keys_direct(
          descending,
          d_temp_storage,
          temp_storage_bytes,
          d_keys_buf,
          d_keys_alt,
          7,
          3,
          offsets.begin(),
          offsets.begin() + 1,
          0,
          key_bits,
          env);
      });
      REQUIRE(alt_keys == sorted_keys(descending));
    });
  }

  SECTION("DoubleBuffer")
  {
    test_with_custom_streams([&](const auto& env) {
      cub::DoubleBuffer<int> d_keys(d_keys_buf, d_keys_alt);
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return sort_keys_direct(
          descending,
          d_temp_storage,
          temp_storage_bytes,
          d_keys,
          7,
          3,
          offsets.begin(),
          offsets.begin() + 1,
          0,
          key_bits,
          env);
      });
      REQUIRE((d_keys.selector == 0 ? keys : alt_keys) == sorted_keys(descending));
    });
  }
}

CUB_TEST_CASE("DeviceSegmentedRadixSort pairs two-phase works with custom streams",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  const bool descending = GENERATE(false, true);
  const auto offsets    = c2h::device_vector<int>{0, 3, 3, 7};
  auto keys             = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto values           = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto alt_keys         = c2h::device_vector<int>(7, thrust::no_init);
  auto alt_values       = c2h::device_vector<int>(7, thrust::no_init);
  int* d_keys_buf       = thrust::raw_pointer_cast(keys.data());
  int* d_values_buf     = thrust::raw_pointer_cast(values.data());
  int* d_keys_alt       = thrust::raw_pointer_cast(alt_keys.data());
  int* d_values_alt     = thrust::raw_pointer_cast(alt_values.data());

  SECTION("pointers")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return sort_pairs_direct(
          descending,
          d_temp_storage,
          temp_storage_bytes,
          d_keys_buf,
          d_keys_alt,
          d_values_buf,
          d_values_alt,
          7,
          3,
          offsets.begin(),
          offsets.begin() + 1,
          0,
          key_bits,
          env);
      });
      REQUIRE(alt_keys == sorted_keys(descending));
      REQUIRE(alt_values == sorted_values(descending));
    });
  }

  SECTION("DoubleBuffer")
  {
    test_with_custom_streams([&](const auto& env) {
      cub::DoubleBuffer<int> d_keys(d_keys_buf, d_keys_alt);
      cub::DoubleBuffer<int> d_values(d_values_buf, d_values_alt);
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return sort_pairs_direct(
          descending,
          d_temp_storage,
          temp_storage_bytes,
          d_keys,
          d_values,
          7,
          3,
          offsets.begin(),
          offsets.begin() + 1,
          0,
          key_bits,
          env);
      });
      REQUIRE((d_keys.selector == 0 ? keys : alt_keys) == sorted_keys(descending));
      REQUIRE((d_values.selector == 0 ? values : alt_values) == sorted_values(descending));
    });
  }
}

#  endif // TEST_LAUNCH == 0

CUB_TEST_CASE("DeviceSegmentedRadixSort keys two-phase accepts legacy null streams",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  const bool descending    = GENERATE(false, true);
  const bool double_buffer = GENERATE(false, true);
  const auto offsets       = c2h::device_vector<int>{0, 3, 3, 7};
  auto keys                = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto alt_keys            = c2h::device_vector<int>(7, thrust::no_init);
  int* d_keys_buf          = thrust::raw_pointer_cast(keys.data());
  int* d_keys_alt          = thrust::raw_pointer_cast(alt_keys.data());

  const stream_scope scope{cudaStream_t{}};
  const auto sort = [&](auto stream) {
    if (double_buffer)
    {
      const cub::DoubleBuffer<int> d_keys(d_keys_buf, d_keys_alt);
      launch_sort_keys_two_phase(descending, d_keys, 7, 3, offsets.begin(), offsets.begin() + 1, 0, key_bits, stream);
    }
    else
    {
      launch_sort_keys_two_phase(
        descending, d_keys_buf, d_keys_alt, 7, 3, offsets.begin(), offsets.begin() + 1, 0, key_bits, stream);
    }
  };

  SECTION("nullptr")
  {
    sort(nullptr);
  }
  SECTION("literal 0")
  {
    sort(0);
  }
  SECTION("cudaStream_t{}")
  {
    sort(cudaStream_t{});
  }

  // the launch wrappers copy the DoubleBuffer, so its selector is not observable here
  const auto expected_keys = sorted_keys(descending);
  REQUIRE((keys == expected_keys || alt_keys == expected_keys));
}

// The tuning environments are empty classes, which older CTKs (at least 12.9 and 13.0) cannot pass as kernel
// parameters, so these tests cannot use the device launch (TEST_LAUNCH == 1).
#  if TEST_LAUNCH == 0

CUB_TEST(
  "DeviceSegmentedRadixSort keys two-phase can be tuned", "[segmented_radix_sort][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const bool descending                    = GENERATE(false, true);

  auto keys     = c2h::device_vector<int>(10'000);
  auto alt_keys = c2h::device_vector<int>(10'000, thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  int* d_keys_buf = thrust::raw_pointer_cast(keys.data());
  int* d_keys_alt = thrust::raw_pointer_cast(alt_keys.data());

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));
  const auto env =
    cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, cub::NullType, target_block_size>{});

  SECTION("pointers")
  {
    launch_sort_keys_two_phase(
      descending,
      d_keys_buf,
      d_keys_alt,
      cuda::std::int64_t{10'000},
      cuda::std::int64_t{1},
      d_begin_offsets,
      d_end_offsets,
      0,
      key_bits,
      env);
  }
  SECTION("DoubleBuffer")
  {
    const cub::DoubleBuffer<int> d_keys(d_keys_buf, d_keys_alt);
    launch_sort_keys_two_phase(
      descending,
      d_keys,
      cuda::std::int64_t{10'000},
      cuda::std::int64_t{1},
      d_begin_offsets,
      d_end_offsets,
      0,
      key_bits,
      env);
  }
  REQUIRE(d_block_size[0] == target_block_size);
}

#  endif // TEST_LAUNCH == 0

CUB_TEST_CASE("DeviceSegmentedRadixSort pairs two-phase accepts legacy null streams",
              "[segmented_radix_sort][device]",
              CUB_SMALL)
{
  const bool descending    = GENERATE(false, true);
  const bool double_buffer = GENERATE(false, true);
  const auto offsets       = c2h::device_vector<int>{0, 3, 3, 7};
  auto keys                = c2h::device_vector<int>{8, 6, 7, 5, 3, 0, 9};
  auto values              = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};
  auto alt_keys            = c2h::device_vector<int>(7, thrust::no_init);
  auto alt_values          = c2h::device_vector<int>(7, thrust::no_init);
  int* d_keys_buf          = thrust::raw_pointer_cast(keys.data());
  int* d_values_buf        = thrust::raw_pointer_cast(values.data());
  int* d_keys_alt          = thrust::raw_pointer_cast(alt_keys.data());
  int* d_values_alt        = thrust::raw_pointer_cast(alt_values.data());

  const stream_scope scope{cudaStream_t{}};
  const auto sort = [&](auto stream) {
    if (double_buffer)
    {
      const cub::DoubleBuffer<int> d_keys(d_keys_buf, d_keys_alt);
      const cub::DoubleBuffer<int> d_values(d_values_buf, d_values_alt);
      launch_sort_pairs_two_phase(
        descending, d_keys, d_values, 7, 3, offsets.begin(), offsets.begin() + 1, 0, key_bits, stream);
    }
    else
    {
      launch_sort_pairs_two_phase(
        descending,
        d_keys_buf,
        d_keys_alt,
        d_values_buf,
        d_values_alt,
        7,
        3,
        offsets.begin(),
        offsets.begin() + 1,
        0,
        key_bits,
        stream);
    }
  };

  SECTION("nullptr")
  {
    sort(nullptr);
  }
  SECTION("literal 0")
  {
    sort(0);
  }
  SECTION("cudaStream_t{}")
  {
    sort(cudaStream_t{});
  }

  // the launch wrappers copy the DoubleBuffer, so its selector is not observable here
  const auto expected_keys   = sorted_keys(descending);
  const auto expected_values = sorted_values(descending);
  REQUIRE(((keys == expected_keys && values == expected_values)
           || (alt_keys == expected_keys && alt_values == expected_values)));
}

// The tuning environments are empty classes, which older CTKs (at least 12.9 and 13.0) cannot pass as kernel
// parameters, so these tests cannot use the device launch (TEST_LAUNCH == 1).
#  if TEST_LAUNCH == 0

CUB_TEST(
  "DeviceSegmentedRadixSort pairs two-phase can be tuned", "[segmented_radix_sort][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const bool descending                    = GENERATE(false, true);

  auto keys       = c2h::device_vector<int>(10'000);
  auto values     = c2h::device_vector<int>(10'000);
  auto alt_keys   = c2h::device_vector<int>(10'000, thrust::no_init);
  auto alt_values = c2h::device_vector<int>(10'000, thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  int* d_keys_buf   = thrust::raw_pointer_cast(keys.data());
  int* d_values_buf = thrust::raw_pointer_cast(values.data());
  int* d_keys_alt   = thrust::raw_pointer_cast(alt_keys.data());
  int* d_values_alt = thrust::raw_pointer_cast(alt_values.data());

  const auto d_begin_offsets =
    block_size_extracting_constant_iterator(0, thrust::raw_pointer_cast(d_block_size.data()));
  const auto d_end_offsets =
    block_size_extracting_constant_iterator(10'000, thrust::raw_pointer_cast(d_block_size.data()));
  const auto env = cuda::execution::tune(segmented_radix_sort_block_size_tuning<int, int, target_block_size>{});

  SECTION("pointers")
  {
    launch_sort_pairs_two_phase(
      descending,
      d_keys_buf,
      d_keys_alt,
      d_values_buf,
      d_values_alt,
      cuda::std::int64_t{10'000},
      cuda::std::int64_t{1},
      d_begin_offsets,
      d_end_offsets,
      0,
      key_bits,
      env);
  }
  SECTION("DoubleBuffer")
  {
    const cub::DoubleBuffer<int> d_keys(d_keys_buf, d_keys_alt);
    const cub::DoubleBuffer<int> d_values(d_values_buf, d_values_alt);
    launch_sort_pairs_two_phase(
      descending,
      d_keys,
      d_values,
      cuda::std::int64_t{10'000},
      cuda::std::int64_t{1},
      d_begin_offsets,
      d_end_offsets,
      0,
      key_bits,
      env);
  }
  REQUIRE(d_block_size[0] == target_block_size);
}

#  endif // TEST_LAUNCH == 0

#endif // TEST_LAUNCH != 2

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test SegmentedRadixSortPolicy properties", "[segmented_radix_sort][device]", CUB_SMALL)
{
  // no need to test RadixSortDownsweepPolicy, already covered by the radix sort tests

  STATIC_REQUIRE(::cuda::std::semiregular<cub::SegmentedRadixSortPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::SegmentedRadixSortPolicy>);

  // aggregate init
  constexpr auto p1 = cub::SegmentedRadixSortPolicy{
    cub::RadixSortDownsweepPolicy{
      192, 15, cub::BLOCK_LOAD_TRANSPOSE, cub::LOAD_DEFAULT, cub::RADIX_RANK_MEMOIZE, cub::BLOCK_SCAN_WARP_SCANS, 6},
    cub::RadixSortDownsweepPolicy{
      384, 11, cub::BLOCK_LOAD_TRANSPOSE, cub::LOAD_DEFAULT, cub::RADIX_RANK_MEMOIZE, cub::BLOCK_SCAN_WARP_SCANS, 5}};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::SegmentedRadixSortPolicy{
    .regular_pass =
      cub::RadixSortDownsweepPolicy{
        .threads_per_block = 192,
        .items_per_thread  = 15,
        .load_algorithm    = cub::BLOCK_LOAD_TRANSPOSE,
        .load_modifier     = cub::LOAD_DEFAULT,
        .rank_algorithm    = cub::RADIX_RANK_MEMOIZE,
        .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
        .radix_bits        = 6},
    .alternate_pass = cub::RadixSortDownsweepPolicy{
      .threads_per_block = 384,
      .items_per_thread  = 11,
      .load_algorithm    = cub::BLOCK_LOAD_TRANSPOSE,
      .load_modifier     = cub::LOAD_DEFAULT,
      .rank_algorithm    = cub::RADIX_RANK_MEMOIZE,
      .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
      .radix_bits        = 5}};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2 = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    // the stream that CUB logs the policy with must format it like a standard stream with std::boolalpha
    std::ostringstream alpha_os;
    alpha_os << std::boolalpha << p;
    cub::detail::log_stream log_os;
    log_os << p;
    REQUIRE(alpha_os.str() == log_os.c_str());
    return os.str();
  };
  REQUIRE(
    to_string(p1)
    == "SegmentedRadixSortPolicy { .regular_pass = RadixSortDownsweepPolicy {"
       " .threads_per_block = 192, .items_per_thread = 15"
       ", .load_algorithm = BLOCK_LOAD_TRANSPOSE, .load_modifier = LOAD_DEFAULT"
       ", .rank_algorithm = RADIX_RANK_MEMOIZE, .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
       ", .radix_bits = 6 }"
       ", .alternate_pass = RadixSortDownsweepPolicy { .threads_per_block = 384"
       ", .items_per_thread = 11, .load_algorithm = BLOCK_LOAD_TRANSPOSE"
       ", .load_modifier = LOAD_DEFAULT, .rank_algorithm = RADIX_RANK_MEMOIZE"
       ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS, .radix_bits = 5 } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
