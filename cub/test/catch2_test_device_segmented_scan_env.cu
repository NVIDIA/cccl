// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh> // IWYU pragma: keep
#include <cub/block/block_scan.cuh> // IWYU pragma: keep
#include <cub/block/block_store.cuh> // IWYU pragma: keep
#include <cub/detail/input_value.cuh>
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_segmented_scan.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/dispatch_segmented_scan.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_segmented_scan.cuh> // IWYU pragma: keep
#include <cub/thread/thread_load.cuh> // IWYU pragma: keep

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/memory.h>

#include <cuda/__cccl_config>
#include <cuda/__functional/call_or.h> // IWYU pragma: keep
#include <cuda/devices>
#include <cuda/iterator>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/stream> // IWYU pragma: keep

#include <cstddef>
#include <sstream> // IWYU pragma: keep
#include <vector>

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_device_segmented_scan_schedules.cuh"
#include "catch2_test_launch_helper.h"
#include "stream_registry_factory.h" // IWYU pragma: keep
#include <c2h/catch2_test_helper.h>
#include <c2h/vector_generators.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedScan::ExclusiveSegmentedSum, device_segmented_exclusive_sum);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedScan::ExclusiveSegmentedScan, device_segmented_exclusive_scan);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedScan::InclusiveSegmentedSum, device_segmented_inclusive_sum);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedScan::InclusiveSegmentedScan, device_segmented_inclusive_scan);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedScan::InclusiveSegmentedScanInit, device_segmented_inclusive_scan_init);

DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedScan::ExclusiveSegmentedSum, device_segmented_exclusive_sum_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedScan::ExclusiveSegmentedScan, device_segmented_exclusive_scan_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedScan::InclusiveSegmentedSum, device_segmented_inclusive_sum_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedScan::InclusiveSegmentedScan, device_segmented_inclusive_scan_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedScan::InclusiveSegmentedScanInit,
                       device_segmented_inclusive_scan_init_two_phase);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include <cuda/execution.tune.h> // IWYU pragma: keep

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

// Test data (separate input/output offsets):
// Input data: {1,2,3,4,5,6,7,8}  - 3 segments of sizes 3, 2, 3 at input offsets {0,3,5,8}
// Output layout: 10 slots with padding at positions 3 and 6; output begin offsets {0,4,7}

#if TEST_LAUNCH == 0

CUB_TEST_CASE("Device segmented exclusive sum works with default environment", "[segmented_scan][device]", CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
            d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments));

  const thrust::device_vector<int> expected{0, 8, 14, 21, 0, 3, 3, 0, 1};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented exclusive scan works with default environment", "[segmented_scan][device]", CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
            d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, ::cuda::std::plus<>{}, 100));

  const thrust::device_vector<int> expected{100, 108, 114, 121, 100, 103, 103, 100, 101};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented inclusive sum works with default environment", "[segmented_scan][device]", CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedScan::InclusiveSegmentedSum(
            d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments));

  const thrust::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented scan rejects a negative num_items", "[segmented_scan][device]", CUB_SMALL)
{
  thrust::device_vector<int> d_offsets{0, 2};
  thrust::device_vector<int> d_in{1, 1};
  thrust::device_vector<int> d_out(2);
  const auto env = stdexec::env{cub::segmented_scan_num_items(-1), cub::segmented_scan_load_balancing};
  REQUIRE(cudaErrorInvalidValue
          == cub::DeviceSegmentedScan::InclusiveSegmentedSum(
            d_in.begin(), d_out.begin(), d_offsets.begin(), d_offsets.begin() + 1, 1, env));
  REQUIRE(
    cudaErrorInvalidValue
    == cub::DeviceSegmentedScan::InclusiveSegmentedSum(
      d_in.begin(),
      d_out.begin(),
      d_offsets.begin(),
      d_offsets.begin() + 1,
      1,
      stdexec::env{cub::segmented_scan_num_items(-1)}));
}

CUB_TEST_CASE("Device segmented scan selects segments per block from num_items", "[segmented_scan][device]", CUB_SMALL)
{
  using cub::detail::segmented_scan::segments_per_block_for_mean;

  STATIC_REQUIRE(segments_per_block_for_mean(512, 16, 11, 3072) == 1);
  STATIC_REQUIRE(segments_per_block_for_mean(512, 16, 12, 3072) == 4);
  STATIC_REQUIRE(segments_per_block_for_mean(512, 16, 16, 3072) == 5);
  STATIC_REQUIRE(segments_per_block_for_mean(512, 16, 1024, 2048) == 16);
  STATIC_REQUIRE(segments_per_block_for_mean(512, 16, 4096, 2048) == 16);
  STATIC_REQUIRE(segments_per_block_for_mean(512, 16, 0, 2048) == 1);
  STATIC_REQUIRE(segments_per_block_for_mean(512, 16, 1024, 0) == 1);
}

CUB_TEST_CASE("Device segmented inclusive scan works with default environment", "[segmented_scan][device]", CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedScan::InclusiveSegmentedScan(
            d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, ::cuda::std::plus<>{}));

  const thrust::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented inclusive scan init works with default environment",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
            d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, ::cuda::std::plus<>{}, 100));

  const thrust::device_vector<int> expected{108, 114, 121, 126, 103, 103, 112, 101, 103};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented exclusive sum with separate offsets works with default environment",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
            d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments));

  const thrust::device_vector<int> expected{0, 1, 3, sentinel, 0, 4, sentinel, 0, 6, 13};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented exclusive scan with separate offsets works with default environment",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
      d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments, ::cuda::std::plus<>{}, 100));

  const thrust::device_vector<int> expected{100, 101, 103, sentinel, 100, 104, sentinel, 100, 106, 113};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented inclusive sum with separate offsets works with default environment",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedScan::InclusiveSegmentedSum(
            d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments));

  const thrust::device_vector<int> expected{1, 3, 6, sentinel, 4, 9, sentinel, 6, 13, 21};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented inclusive scan with separate offsets works with default environment",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::InclusiveSegmentedScan(
      d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments, ::cuda::std::plus<>{}));

  const thrust::device_vector<int> expected{1, 3, 6, sentinel, 4, 9, sentinel, 6, 13, 21};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented inclusive scan init with separate offsets works with default environment",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
      d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments, ::cuda::std::plus<>{}, 100));

  const thrust::device_vector<int> expected{101, 103, 106, sentinel, 104, 109, sentinel, 106, 113, 121};
  REQUIRE(d_out == expected);
}

#endif

CUB_TEST("Device segmented exclusive sum uses environment", "[segmented_scan][device]", CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
      nullptr, expected_bytes_allocated, d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_exclusive_sum(d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, env);

  const thrust::device_vector<int> expected{0, 8, 14, 21, 0, 3, 3, 0, 1};
  REQUIRE(d_out == expected);
}

CUB_TEST("Device segmented exclusive scan uses environment", "[segmented_scan][device]", CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_out.begin(),
      d_offsets_it,
      d_offsets_it + 1,
      num_segments,
      ::cuda::std::plus<>{},
      100));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_exclusive_scan(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, ::cuda::std::plus<>{}, 100, env);

  const thrust::device_vector<int> expected{100, 108, 114, 121, 100, 103, 103, 100, 101};
  REQUIRE(d_out == expected);
}

CUB_TEST("Device segmented inclusive sum uses environment", "[segmented_scan][device]", CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::InclusiveSegmentedSum(
      nullptr, expected_bytes_allocated, d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_inclusive_sum(d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, env);

  const thrust::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};
  REQUIRE(d_out == expected);
}

CUB_TEST("Device segmented inclusive scan uses environment", "[segmented_scan][device]", CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::InclusiveSegmentedScan(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_out.begin(),
      d_offsets_it,
      d_offsets_it + 1,
      num_segments,
      ::cuda::std::plus<>{}));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_inclusive_scan(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, ::cuda::std::plus<>{}, env);

  const thrust::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};
  REQUIRE(d_out == expected);
}

CUB_TEST("Device segmented inclusive scan init uses environment", "[segmented_scan][device]", CUB_SMALL)
{
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_out.begin(),
      d_offsets_it,
      d_offsets_it + 1,
      num_segments,
      ::cuda::std::plus<>{},
      100));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_inclusive_scan_init(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, ::cuda::std::plus<>{}, 100, env);

  const thrust::device_vector<int> expected{108, 114, 121, 126, 103, 103, 112, 101, 103};
  REQUIRE(d_out == expected);
}

CUB_TEST("Device segmented exclusive sum with separate offsets uses environment", "[segmented_scan][device]", CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_out.begin(),
      d_in_off_it,
      d_in_off_it + 1,
      d_out_off_it,
      num_segments));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_exclusive_sum(
    d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments, env);

  const thrust::device_vector<int> expected{0, 1, 3, sentinel, 0, 4, sentinel, 0, 6, 13};
  REQUIRE(d_out == expected);
}

CUB_TEST("Device segmented exclusive scan with separate offsets uses environment", "[segmented_scan][device]", CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_out.begin(),
      d_in_off_it,
      d_in_off_it + 1,
      d_out_off_it,
      num_segments,
      ::cuda::std::plus<>{},
      100));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_exclusive_scan(
    d_in.begin(),
    d_out.begin(),
    d_in_off_it,
    d_in_off_it + 1,
    d_out_off_it,
    num_segments,
    ::cuda::std::plus<>{},
    100,
    env);

  const thrust::device_vector<int> expected{100, 101, 103, sentinel, 100, 104, sentinel, 100, 106, 113};
  REQUIRE(d_out == expected);
}

CUB_TEST("Device segmented inclusive sum with separate offsets uses environment", "[segmented_scan][device]", CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::InclusiveSegmentedSum(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_out.begin(),
      d_in_off_it,
      d_in_off_it + 1,
      d_out_off_it,
      num_segments));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_inclusive_sum(
    d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments, env);

  const thrust::device_vector<int> expected{1, 3, 6, sentinel, 4, 9, sentinel, 6, 13, 21};
  REQUIRE(d_out == expected);
}

CUB_TEST("Device segmented inclusive scan with separate offsets uses environment", "[segmented_scan][device]", CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::InclusiveSegmentedScan(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_out.begin(),
      d_in_off_it,
      d_in_off_it + 1,
      d_out_off_it,
      num_segments,
      ::cuda::std::plus<>{}));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_inclusive_scan(
    d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments, ::cuda::std::plus<>{}, env);

  const thrust::device_vector<int> expected{1, 3, 6, sentinel, 4, 9, sentinel, 6, 13, 21};
  REQUIRE(d_out == expected);
}

CUB_TEST("Device segmented inclusive scan init with separate offsets uses environment",
         "[segmented_scan][device]",
         CUB_SMALL)
{
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_out.begin(),
      d_in_off_it,
      d_in_off_it + 1,
      d_out_off_it,
      num_segments,
      ::cuda::std::plus<>{},
      100));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_segmented_inclusive_scan_init(
    d_in.begin(),
    d_out.begin(),
    d_in_off_it,
    d_in_off_it + 1,
    d_out_off_it,
    num_segments,
    ::cuda::std::plus<>{},
    100,
    env);

  const thrust::device_vector<int> expected{101, 103, 106, sentinel, 104, 109, sentinel, 106, 113, 121};
  REQUIRE(d_out == expected);
}

using offset_types = c2h::type_list<cuda::std::int32_t, cuda::std::uint32_t>;

// Segments placed out of order in the input and in the output, with gaps that hold a canary between them.
CUB_TEST("Device segmented scan with schedule properties scans out-of-order segments with gaps",
         "[segmented_scan][device]",
         CUB_SMALL,
         offset_types)
{
  using offset_t = c2h::get<0, TestType>;

  constexpr int canary          = -1;
  constexpr int init            = 7;
  constexpr offset_t input_gap  = 3;
  constexpr offset_t output_gap = 5;

  // Segments longer and shorter than a tile, and empty ones. The mean of 97 items lets several share a block.
  std::vector<offset_t> sizes{3, 0, 1500, 7, 0, 0, 129, 512, 1, 40, 2100, 5, 64, 0, 511, 513, 2};
  for (offset_t i = 0; i < 40; ++i)
  {
    sizes.push_back(i % 8);
  }
  const auto num_segments = static_cast<::cuda::std::int64_t>(sizes.size());

  // Segment (slot * 37) % num_segments takes the slot-th place, in the input and in the output.
  c2h::host_vector<offset_t> h_begins(num_segments);
  c2h::host_vector<offset_t> h_ends(num_segments);
  c2h::host_vector<offset_t> h_out_begins(num_segments);
  offset_t num_input             = input_gap;
  offset_t num_output            = output_gap;
  ::cuda::std::int64_t num_items = 0;
  for (::cuda::std::int64_t slot = 0; slot < num_segments; ++slot)
  {
    const auto segment    = static_cast<size_t>((slot * 37) % num_segments);
    h_begins[segment]     = num_input;
    h_ends[segment]       = num_input + sizes[segment];
    h_out_begins[segment] = num_output;
    num_input += sizes[segment] + input_gap;
    num_output += sizes[segment] + output_gap;
    num_items += sizes[segment];
  }
  // Segment 13 holds no items. A segment whose end precedes its begin is empty too.
  h_ends[13] = h_begins[13] - 1;

  const c2h::device_vector<offset_t> d_begins     = h_begins;
  const c2h::device_vector<offset_t> d_ends       = h_ends;
  const c2h::device_vector<offset_t> d_out_begins = h_out_begins;
  const offset_t* d_begins_it                     = thrust::raw_pointer_cast(d_begins.data());
  const offset_t* d_ends_it                       = thrust::raw_pointer_cast(d_ends.data());
  const offset_t* d_out_begins_it                 = thrust::raw_pointer_cast(d_out_begins.data());

  c2h::device_vector<int> d_in(num_input);
  c2h::gen(C2H_SEED(1), d_in, -100, 100);
  const c2h::host_vector<int> h_in = d_in;

  // Scans every segment of h_in into expected, starting at the segment's entry of h_dest_begins.
  const auto scan_segments =
    [&](c2h::host_vector<int>& expected, const c2h::host_vector<offset_t>& h_dest_begins, bool inclusive, int first) {
      for (size_t segment = 0; segment < sizes.size(); ++segment)
      {
        int prefix = first;
        for (offset_t item = 0; item < sizes[segment]; ++item)
        {
          const int value                         = h_in[h_begins[segment] + item];
          expected[h_dest_begins[segment] + item] = inclusive ? prefix + value : prefix;
          prefix += value;
        }
      }
    };

  const auto num_items_env     = stdexec::env{cub::segmented_scan_num_items(num_items)};
  const auto load_balanced_env = stdexec::env{cub::segmented_scan_load_balancing};
  const auto both_env = stdexec::env{cub::segmented_scan_num_items(num_items), cub::segmented_scan_load_balancing};

  SECTION("inclusive sum")
  {
    c2h::host_vector<int> expected(num_output, canary);
    scan_segments(expected, h_out_begins, true, 0);
    c2h::device_vector<int> d_out(num_output);

    // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
    const auto run = [&, num_segments](const auto& schedule_env) {
      const size_t bytes = schedule_allocation_size<cub::ForceInclusive::No, false>(
        schedule_env,
        d_in.begin(),
        d_out.begin(),
        num_segments,
        d_begins_it,
        d_ends_it,
        d_out_begins_it,
        ::cuda::std::plus<>{},
        cub::NullType{});
      thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
      device_segmented_inclusive_sum(
        d_in.begin(),
        d_out.begin(),
        d_begins_it,
        d_ends_it,
        d_out_begins_it,
        num_segments,
        stdexec::env{expected_allocation_size(bytes), schedule_env});
      REQUIRE(c2h::host_vector<int>(d_out) == expected);
    };
    run(num_items_env);
    run(load_balanced_env);
    run(both_env);
  }

  SECTION("exclusive scan in place")
  {
    // The gaps keep their input values.
    c2h::host_vector<int> expected = h_in;
    scan_segments(expected, h_begins, false, init);
    c2h::device_vector<int> d_data(num_input);

    // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
    const auto run = [&, num_segments](const auto& schedule_env) {
      const size_t bytes = schedule_allocation_size<cub::ForceInclusive::No, true>(
        schedule_env,
        d_data.begin(),
        d_data.begin(),
        num_segments,
        d_begins_it,
        d_ends_it,
        d_begins_it,
        ::cuda::std::plus<>{},
        cub::detail::InputValue<int>{init});
      d_data = d_in;
      device_segmented_exclusive_scan(
        d_data.begin(),
        d_data.begin(),
        d_begins_it,
        d_ends_it,
        num_segments,
        ::cuda::std::plus<>{},
        init,
        stdexec::env{expected_allocation_size(bytes), schedule_env});
      REQUIRE(c2h::host_vector<int>(d_data) == expected);
    };
    run(num_items_env);
    run(load_balanced_env);
    run(both_env);
  }
}

// The input at index base + k is k % 7 + 1.
template <typename OffsetT>
struct high_offset_value
{
  OffsetT base;

  __host__ __device__ ::cuda::std::int64_t operator()(OffsetT index) const
  {
    const OffsetT remainder = (index - base) % OffsetT{7};
    return static_cast<::cuda::std::int64_t>(remainder) + 1;
  }
};

CUB_TEST("Device segmented scan with load balancing scans segments near the offset maximum",
         "[segmented_scan][device]",
         CUB_SMALL,
         offset_types)
{
  using offset_t = c2h::get<0, TestType>;
  using value_t  = ::cuda::std::int64_t;

  // Two segments of 1 and 63 items that begin within 100 of the offset maximum and write to the start of the output.
  const offset_t base = ::cuda::std::numeric_limits<offset_t>::max() - offset_t{100};
  const c2h::device_vector<offset_t> d_begins{base, base + offset_t{1}};
  const c2h::device_vector<offset_t> d_ends{base + offset_t{1}, base + offset_t{64}};
  const c2h::device_vector<offset_t> d_out_begins{0, 1};
  const offset_t* d_begins_it             = thrust::raw_pointer_cast(d_begins.data());
  const offset_t* d_ends_it               = thrust::raw_pointer_cast(d_ends.data());
  const offset_t* d_out_begins_it         = thrust::raw_pointer_cast(d_out_begins.data());
  const ::cuda::std::int64_t num_segments = 2;
  const value_t init                      = 7;
  const auto d_in = cuda::transform_iterator(cuda::counting_iterator(offset_t{0}), high_offset_value<offset_t>{base});
  c2h::device_vector<value_t> d_out(64, value_t{-1});

  c2h::host_vector<value_t> expected(64);
  value_t prefix = init;
  expected[0]    = prefix;
  for (int item = 1; item < 64; ++item)
  {
    expected[item] = prefix;
    prefix += (item % 7) + 1;
  }

  const auto schedule_env = stdexec::env{cub::segmented_scan_load_balancing};
  const size_t bytes      = schedule_allocation_size<cub::ForceInclusive::No, false>(
    schedule_env,
    d_in,
    d_out.begin(),
    num_segments,
    d_begins_it,
    d_ends_it,
    d_out_begins_it,
    ::cuda::std::plus<>{},
    cub::detail::InputValue<value_t>{init});
  device_segmented_exclusive_scan(
    d_in,
    d_out.begin(),
    d_begins_it,
    d_ends_it,
    d_out_begins_it,
    num_segments,
    ::cuda::std::plus<>{},
    init,
    stdexec::env{expected_allocation_size(bytes), schedule_env});
  REQUIRE(c2h::host_vector<value_t>(d_out) == expected);
}

// The low byte of the larger operand, so that a scan of std::uint64_t input accumulates std::uint8_t.
struct low_byte_max_op
{
  __host__ __device__ ::cuda::std::uint8_t operator()(::cuda::std::uint64_t lhs, ::cuda::std::uint64_t rhs) const
  {
    return static_cast<::cuda::std::uint8_t>(lhs < rhs ? rhs : lhs);
  }
};

CUB_TEST("Device segmented scan with schedule properties converts the input to a narrower accumulator type",
         "[segmented_scan][device]",
         CUB_SMALL)
{
  using input_t = ::cuda::std::uint64_t;
  using accum_t = ::cuda::std::uint8_t;
  using op_t    = low_byte_max_op;
  static_assert(::cuda::std::is_same_v<::cuda::std::__accumulator_t<op_t, input_t, input_t>, accum_t>);

  // Segments longer than a tile, so that load-balanced ranges begin inside them, and short and empty ones.
  const std::vector<int> sizes{3, 0, 1, 20000, 7, 129, 40000, 512, 5, 2100, 70000, 2};
  std::vector<int> h_offsets{0};
  for (const int size : sizes)
  {
    h_offsets.push_back(h_offsets.back() + size);
  }
  const auto num_segments = static_cast<::cuda::std::int64_t>(sizes.size());
  const int num_items     = h_offsets.back();
  const c2h::device_vector<int> d_offsets(h_offsets.begin(), h_offsets.end());
  const int* d_offsets_it = thrust::raw_pointer_cast(d_offsets.data());

  c2h::device_vector<input_t> d_in(num_items);
  c2h::gen(C2H_SEED(1), d_in);
  const c2h::host_vector<input_t> h_in = d_in;

  // Each input converts to its low byte before the scan, so each output is the largest low byte of its segment so far.
  // Applying the operator to unconverted input would give the low byte of the largest input instead.
  c2h::host_vector<accum_t> expected(num_items);
  for (size_t segment = 0; segment < sizes.size(); ++segment)
  {
    accum_t running{};
    for (int item = h_offsets[segment]; item < h_offsets[segment + 1]; ++item)
    {
      const auto value = static_cast<accum_t>(h_in[item]);
      running          = (item == h_offsets[segment] || running < value) ? value : running;
      expected[item]   = running;
    }
  }

  c2h::device_vector<accum_t> d_out(num_items);
  const auto num_items_env     = stdexec::env{cub::segmented_scan_num_items(num_items)};
  const auto load_balanced_env = stdexec::env{cub::segmented_scan_load_balancing};
  const auto both_env = stdexec::env{cub::segmented_scan_num_items(num_items), cub::segmented_scan_load_balancing};

  // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
  const auto run = [&, num_segments](const auto& schedule_env) {
    const size_t bytes = schedule_allocation_size<cub::ForceInclusive::No, true>(
      schedule_env,
      d_in.begin(),
      d_out.begin(),
      num_segments,
      d_offsets_it,
      d_offsets_it + 1,
      d_offsets_it,
      op_t{},
      cub::NullType{});
    thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), accum_t{});
    device_segmented_inclusive_scan(
      d_in.begin(),
      d_out.begin(),
      d_offsets_it,
      d_offsets_it + 1,
      num_segments,
      op_t{},
      stdexec::env{expected_allocation_size(bytes), schedule_env});
    REQUIRE(c2h::host_vector<accum_t>(d_out) == expected);
  };
  run(num_items_env);
  run(load_balanced_env);
  run(both_env);
}

CUB_TEST("Device segmented scan with schedule properties skips runs of empty segments",
         "[segmented_scan][device]",
         CUB_SMALL)
{
  using offset_t = ::cuda::std::int64_t;

  constexpr int canary = -1;
  constexpr int init   = 7;

  // Eight groups of 1024 items. Each starts with a run of empty segments and holds a second run after 301 items, so
  // runs of several lengths begin both at the first item of a tile and inside one. Every run is followed by a one-item
  // segment. The first segment and the last segment are empty.
  const int runs[] = {3, 1, 2, 31, 32, 33, 10'000, 5};
  std::vector<offset_t> h_offsets_vec{0};
  const auto push = [&](int count, offset_t size) {
    for (int i = 0; i < count; ++i)
    {
      h_offsets_vec.push_back(h_offsets_vec.back() + size);
    }
  };
  for (int group = 0; group < 8; ++group)
  {
    push(runs[group], 0);
    push(1, 1);
    push(1, 300);
    push(runs[7 - group], 0);
    push(1, 1);
    push(1, 722);
  }
  push(33, 0);

  const c2h::host_vector<offset_t> h_offsets(h_offsets_vec.begin(), h_offsets_vec.end());
  const c2h::device_vector<offset_t> d_offsets = h_offsets;
  const offset_t* d_offsets_it                 = thrust::raw_pointer_cast(d_offsets.data());
  const auto num_segments                      = static_cast<::cuda::std::int64_t>(h_offsets.size() - 1);
  const offset_t num_items                     = h_offsets_vec.back();

  c2h::device_vector<int> d_in(num_items);
  c2h::gen(C2H_SEED(1), d_in, -100, 100);
  const c2h::host_vector<int> h_in = d_in;

  const auto num_items_env     = stdexec::env{cub::segmented_scan_num_items(num_items)};
  const auto load_balanced_env = stdexec::env{cub::segmented_scan_load_balancing};
  const auto both_env = stdexec::env{cub::segmented_scan_num_items(num_items), cub::segmented_scan_load_balancing};

  SECTION("exclusive scan")
  {
    c2h::host_vector<int> expected(num_items);
    for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
    {
      int prefix = init;
      for (offset_t item = h_offsets[segment]; item < h_offsets[segment + 1]; ++item)
      {
        expected[item] = prefix;
        prefix += h_in[item];
      }
    }
    c2h::device_vector<int> d_out(num_items);

    // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
    const auto run = [&, num_segments](const auto& schedule_env) {
      const size_t bytes = schedule_allocation_size<cub::ForceInclusive::No, true>(
        schedule_env,
        d_in.begin(),
        d_out.begin(),
        num_segments,
        d_offsets_it,
        d_offsets_it + 1,
        d_offsets_it,
        ::cuda::std::plus<>{},
        cub::detail::InputValue<int>{init});
      thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
      device_segmented_exclusive_scan(
        d_in.begin(),
        d_out.begin(),
        d_offsets_it,
        d_offsets_it + 1,
        num_segments,
        ::cuda::std::plus<>{},
        init,
        stdexec::env{expected_allocation_size(bytes), schedule_env});
      REQUIRE(c2h::host_vector<int>(d_out) == expected);
    };
    run(num_items_env);
    run(load_balanced_env);
    run(both_env);
  }

  SECTION("inclusive sum with gaps between output segments")
  {
    const auto num_output = static_cast<size_t>(num_items) + static_cast<size_t>(num_segments);
    c2h::host_vector<offset_t> h_out_offsets(num_segments);
    c2h::host_vector<int> expected(num_output, canary);
    for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
    {
      h_out_offsets[segment] = h_offsets[segment] + static_cast<offset_t>(segment);
      int sum                = 0;
      for (offset_t item = h_offsets[segment]; item < h_offsets[segment + 1]; ++item)
      {
        sum += h_in[item];
        expected[h_out_offsets[segment] + (item - h_offsets[segment])] = sum;
      }
    }
    const c2h::device_vector<offset_t> d_out_offsets = h_out_offsets;
    const offset_t* d_out_offsets_it                 = thrust::raw_pointer_cast(d_out_offsets.data());
    c2h::device_vector<int> d_out(num_output);

    // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
    const auto run = [&, num_segments](const auto& schedule_env) {
      const size_t bytes = schedule_allocation_size<cub::ForceInclusive::No, false>(
        schedule_env,
        d_in.begin(),
        d_out.begin(),
        num_segments,
        d_offsets_it,
        d_offsets_it + 1,
        d_out_offsets_it,
        ::cuda::std::plus<>{},
        cub::NullType{});
      thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
      device_segmented_inclusive_sum(
        d_in.begin(),
        d_out.begin(),
        d_offsets_it,
        d_offsets_it + 1,
        d_out_offsets_it,
        num_segments,
        stdexec::env{expected_allocation_size(bytes), schedule_env});
      REQUIRE(c2h::host_vector<int>(d_out) == expected);
    };
    run(num_items_env);
    run(load_balanced_env);
    run(both_env);
  }

  SECTION("inclusive sum with gaps between input segments")
  {
    const auto num_input = static_cast<size_t>(num_items) + static_cast<size_t>(num_segments);
    c2h::host_vector<offset_t> h_in_begins(num_segments);
    c2h::host_vector<offset_t> h_in_ends(num_segments);
    c2h::host_vector<int> h_gapped_in(num_input, canary);
    c2h::host_vector<int> expected(num_items);
    for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
    {
      h_in_begins[segment] = h_offsets[segment] + static_cast<offset_t>(segment);
      h_in_ends[segment]   = h_in_begins[segment] + (h_offsets[segment + 1] - h_offsets[segment]);
      int sum              = 0;
      for (offset_t item = h_offsets[segment]; item < h_offsets[segment + 1]; ++item)
      {
        h_gapped_in[h_in_begins[segment] + (item - h_offsets[segment])] = h_in[item];
        sum += h_in[item];
        expected[item] = sum;
      }
    }
    const c2h::device_vector<offset_t> d_in_begins = h_in_begins;
    const c2h::device_vector<offset_t> d_in_ends   = h_in_ends;
    const c2h::device_vector<int> d_gapped_in      = h_gapped_in;
    const offset_t* d_in_begins_it                 = thrust::raw_pointer_cast(d_in_begins.data());
    const offset_t* d_in_ends_it                   = thrust::raw_pointer_cast(d_in_ends.data());
    c2h::device_vector<int> d_out(num_items);

    // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
    const auto run = [&, num_segments](const auto& schedule_env) {
      const size_t bytes = schedule_allocation_size<cub::ForceInclusive::No, false>(
        schedule_env,
        d_gapped_in.begin(),
        d_out.begin(),
        num_segments,
        d_in_begins_it,
        d_in_ends_it,
        d_offsets_it,
        ::cuda::std::plus<>{},
        cub::NullType{});
      thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
      device_segmented_inclusive_sum(
        d_gapped_in.begin(),
        d_out.begin(),
        d_in_begins_it,
        d_in_ends_it,
        d_offsets_it,
        num_segments,
        stdexec::env{expected_allocation_size(bytes), schedule_env});
      REQUIRE(c2h::host_vector<int>(d_out) == expected);
    };
    run(num_items_env);
    run(load_balanced_env);
    run(both_env);
  }
}

// A three-offset call whose output begin pointer is its input begin pointer allocates what the two-offset call does.
CUB_TEST("Device segmented scan with load balancing treats output begins equal to input begins as the two-offset form",
         "[segmented_scan][device]",
         CUB_SMALL)
{
  constexpr int canary    = -1;
  constexpr int num_items = 1500;

  // Six segments, one empty and one longer than any tile.
  const c2h::host_vector<int> h_offsets{0, 3, 3, 10, 600, 601, 1500};
  const auto num_segments                      = static_cast<::cuda::std::int64_t>(h_offsets.size() - 1);
  c2h::device_vector<int> d_offsets            = h_offsets;
  const c2h::device_vector<int> d_offsets_copy = h_offsets;
  int* d_begins_mut                            = thrust::raw_pointer_cast(d_offsets.data());
  const int* d_begins                          = d_begins_mut;
  const int* d_distinct                        = thrust::raw_pointer_cast(d_offsets_copy.data());

  c2h::host_vector<int> h_in(num_items);
  c2h::host_vector<int> expected(num_items);
  for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
  {
    int sum = 0;
    for (int item = h_offsets[segment]; item < h_offsets[segment + 1]; ++item)
    {
      h_in[item] = (item % 7) + 1;
      sum += h_in[item];
      expected[item] = sum;
    }
  }
  const c2h::device_vector<int> d_in = h_in;
  c2h::device_vector<int> d_out(num_items);

  // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
  const auto run = [&, num_segments](const auto& schedule_env) {
    const size_t bytes_two = schedule_allocation_size<cub::ForceInclusive::No, true>(
      schedule_env,
      d_in.begin(),
      d_out.begin(),
      num_segments,
      d_begins,
      d_begins + 1,
      d_begins,
      ::cuda::std::plus<>{},
      cub::NullType{});
    const size_t bytes_same = schedule_allocation_size<cub::ForceInclusive::No, false>(
      schedule_env,
      d_in.begin(),
      d_out.begin(),
      num_segments,
      d_begins,
      d_begins + 1,
      d_begins_mut,
      ::cuda::std::plus<>{},
      cub::NullType{});
    const size_t bytes_distinct = schedule_allocation_size<cub::ForceInclusive::No, false>(
      schedule_env,
      d_in.begin(),
      d_out.begin(),
      num_segments,
      d_begins,
      d_begins + 1,
      d_distinct,
      ::cuda::std::plus<>{},
      cub::NullType{});
    REQUIRE(bytes_same == bytes_two);

    thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
    device_segmented_inclusive_sum(
      d_in.begin(),
      d_out.begin(),
      d_begins,
      d_begins + 1,
      num_segments,
      stdexec::env{expected_allocation_size(bytes_two), schedule_env});
    REQUIRE(c2h::host_vector<int>(d_out) == expected);

    thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
    device_segmented_inclusive_sum(
      d_in.begin(),
      d_out.begin(),
      d_begins,
      d_begins + 1,
      d_begins_mut,
      num_segments,
      stdexec::env{expected_allocation_size(bytes_same), schedule_env});
    REQUIRE(c2h::host_vector<int>(d_out) == expected);

    thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
    device_segmented_inclusive_sum(
      d_in.begin(),
      d_out.begin(),
      d_begins,
      d_begins + 1,
      d_distinct,
      num_segments,
      stdexec::env{expected_allocation_size(bytes_distinct), schedule_env});
    REQUIRE(c2h::host_vector<int>(d_out) == expected);
  };
  run(stdexec::env{cub::segmented_scan_load_balancing});
  run(stdexec::env{cub::segmented_scan_num_items(num_items), cub::segmented_scan_load_balancing});
}

CUB_TEST("Device segmented scan with schedule properties handles zero segments", "[segmented_scan][device]", CUB_SMALL)
{
  const int canary                     = -1;
  thrust::device_vector<int> d_offsets = {0};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5};
  thrust::device_vector<int> d_out(d_in.size(), canary);
  const thrust::device_vector<int> expected(d_in.size(), canary);

  const auto run = [&](const auto& schedule_env) {
    device_segmented_inclusive_sum(
      d_in.begin(),
      d_out.begin(),
      d_offsets_it,
      d_offsets_it + 1,
      0,
      stdexec::env{expected_allocation_size(0), schedule_env});
    REQUIRE(d_out == expected);
  };
  run(stdexec::env{cub::segmented_scan_num_items(0)});
  run(stdexec::env{cub::segmented_scan_load_balancing});
  run(stdexec::env{cub::segmented_scan_num_items(0), cub::segmented_scan_load_balancing});
}

// Counts its calls in *count, so an input iterator built on it records every dereference.
struct dereference_counting_op
{
  unsigned int* count;

  template <typename IndexT>
  _CCCL_DEVICE_API int operator()(IndexT) const
  {
    atomicAdd(count, 1u);
    return 1;
  }
};

CUB_TEST("Device segmented scan with schedule properties handles segments that are all empty",
         "[segmented_scan][device]",
         CUB_SMALL,
         offset_types)
{
  using offset_t = c2h::get<0, TestType>;

  constexpr int canary     = -1;
  constexpr int init       = 7;
  constexpr int num_output = 64;

  // One segment, and enough segments to span several blocks of every kernel.
  const auto num_segments = static_cast<::cuda::std::int64_t>(GENERATE(values({1, 3000})));
  const bool reversed     = GENERATE(false, true);

  // Segment s begins at 3 + (s * 7) % 40 in the input and at (s * 11) % 60 in the output. Its end equals its begin, or
  // precedes it by one to three items.
  c2h::host_vector<offset_t> h_begins(num_segments);
  c2h::host_vector<offset_t> h_ends(num_segments);
  c2h::host_vector<offset_t> h_out_begins(num_segments);
  for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
  {
    h_begins[segment]     = static_cast<offset_t>(3 + ((segment * 7) % 40));
    h_ends[segment]       = reversed ? static_cast<offset_t>(h_begins[segment] - 1 - segment % 3) : h_begins[segment];
    h_out_begins[segment] = static_cast<offset_t>((segment * 11) % 60);
  }
  const c2h::device_vector<offset_t> d_begins     = h_begins;
  const c2h::device_vector<offset_t> d_ends       = h_ends;
  const c2h::device_vector<offset_t> d_out_begins = h_out_begins;
  const offset_t* d_begins_it                     = thrust::raw_pointer_cast(d_begins.data());
  const offset_t* d_ends_it                       = thrust::raw_pointer_cast(d_ends.data());
  const offset_t* d_out_begins_it                 = thrust::raw_pointer_cast(d_out_begins.data());

  c2h::device_vector<unsigned int> d_dereferences(1, 0u);
  const auto d_in = cuda::transform_iterator(
    cuda::counting_iterator(offset_t{0}), dereference_counting_op{thrust::raw_pointer_cast(d_dereferences.data())});
  c2h::device_vector<int> d_out(num_output, canary);
  const c2h::host_vector<int> expected(num_output, canary);

  // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
  const auto run = [&, num_segments](const auto& schedule_env) {
    const size_t sum_bytes = schedule_allocation_size<cub::ForceInclusive::No, false>(
      schedule_env,
      d_in,
      d_out.begin(),
      num_segments,
      d_begins_it,
      d_ends_it,
      d_out_begins_it,
      ::cuda::std::plus<>{},
      cub::NullType{});
    device_segmented_inclusive_sum(
      d_in,
      d_out.begin(),
      d_begins_it,
      d_ends_it,
      d_out_begins_it,
      num_segments,
      stdexec::env{expected_allocation_size(sum_bytes), schedule_env});
    REQUIRE(c2h::host_vector<int>(d_out) == expected);

    const size_t scan_bytes = schedule_allocation_size<cub::ForceInclusive::No, true>(
      schedule_env,
      d_in,
      d_out.begin(),
      num_segments,
      d_begins_it,
      d_ends_it,
      d_begins_it,
      ::cuda::std::plus<>{},
      cub::detail::InputValue<int>{init});
    device_segmented_exclusive_scan(
      d_in,
      d_out.begin(),
      d_begins_it,
      d_ends_it,
      num_segments,
      ::cuda::std::plus<>{},
      init,
      stdexec::env{expected_allocation_size(scan_bytes), schedule_env});
    REQUIRE(c2h::host_vector<int>(d_out) == expected);
    REQUIRE(d_dereferences[0] == 0u);
  };
  run(stdexec::env{});
  run(stdexec::env{cub::segmented_scan_num_items(0)});
  run(stdexec::env{cub::segmented_scan_load_balancing});
  run(stdexec::env{cub::segmented_scan_num_items(0), cub::segmented_scan_load_balancing});
}

CUB_TEST("Device segmented scan with schedule properties writes to a discard iterator",
         "[segmented_scan][device]",
         CUB_SMALL)
{
  using offset_t = int;

  constexpr int init = 7;

  // Segments longer and shorter than a tile, and empty ones, back to back or with gaps between them in the input.
  const offset_t input_gap = GENERATE(values({0, 3}));
  const std::vector<offset_t> sizes{3, 0, 1500, 7, 0, 129, 512, 1, 2100, 5, 64, 0, 511, 513, 2};
  const auto num_segments = static_cast<::cuda::std::int64_t>(sizes.size());

  c2h::host_vector<offset_t> h_begins(num_segments);
  c2h::host_vector<offset_t> h_ends(num_segments);
  c2h::host_vector<offset_t> h_out_begins(num_segments);
  offset_t num_input = 0;
  offset_t num_items = 0;
  for (::cuda::std::int64_t segment = 0; segment < num_segments; ++segment)
  {
    h_begins[segment]     = num_input;
    h_ends[segment]       = num_input + sizes[segment];
    h_out_begins[segment] = num_items;
    num_input += sizes[segment] + input_gap;
    num_items += sizes[segment];
  }
  const c2h::device_vector<offset_t> d_begins     = h_begins;
  const c2h::device_vector<offset_t> d_ends       = h_ends;
  const c2h::device_vector<offset_t> d_out_begins = h_out_begins;
  const offset_t* d_begins_it                     = thrust::raw_pointer_cast(d_begins.data());
  const offset_t* d_ends_it                       = thrust::raw_pointer_cast(d_ends.data());
  const offset_t* d_out_begins_it                 = thrust::raw_pointer_cast(d_out_begins.data());

  c2h::device_vector<int> d_in(num_input);
  c2h::gen(C2H_SEED(1), d_in, -100, 100);
  const auto d_out = thrust::make_discard_iterator();

  // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
  const auto run = [&, num_segments](const auto& schedule_env) {
    const size_t sum_bytes = schedule_allocation_size<cub::ForceInclusive::No, true>(
      schedule_env,
      d_in.begin(),
      d_out,
      num_segments,
      d_begins_it,
      d_ends_it,
      d_begins_it,
      ::cuda::std::plus<>{},
      cub::NullType{});
    device_segmented_inclusive_sum(
      d_in.begin(),
      d_out,
      d_begins_it,
      d_ends_it,
      num_segments,
      stdexec::env{expected_allocation_size(sum_bytes), schedule_env});

    const size_t scan_bytes = schedule_allocation_size<cub::ForceInclusive::No, false>(
      schedule_env,
      d_in.begin(),
      d_out,
      num_segments,
      d_begins_it,
      d_ends_it,
      d_out_begins_it,
      ::cuda::std::plus<>{},
      cub::detail::InputValue<int>{init});
    device_segmented_exclusive_scan(
      d_in.begin(),
      d_out,
      d_begins_it,
      d_ends_it,
      d_out_begins_it,
      num_segments,
      ::cuda::std::plus<>{},
      init,
      stdexec::env{expected_allocation_size(scan_bytes), schedule_env});
  };
  run(stdexec::env{});
  run(stdexec::env{cub::segmented_scan_num_items(num_items)});
  run(stdexec::env{cub::segmented_scan_load_balancing});
  run(stdexec::env{cub::segmented_scan_num_items(num_items), cub::segmented_scan_load_balancing});
}

#if TEST_LAUNCH != 1

// A policy selector that forces a specific block size. We deliberately use direct block load/store so that the chosen
// block size is valid for any of the values exercised below.
template <unsigned int BlockThreads>
struct segmented_scan_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability) const -> cub::SegmentedScanPolicy
  {
    return cub::SegmentedScanPolicy{cub::SegmentedScanBlockPolicy{
      static_cast<int>(BlockThreads),
      1,
      cub::BLOCK_LOAD_DIRECT,
      cub::LOAD_DEFAULT,
      cub::BLOCK_STORE_DIRECT,
      cub::BLOCK_SCAN_WARP_SCANS,
      512}};
  }
};

template <unsigned int BlockThreads>
struct segmented_scan_load_balanced_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability) const
    -> cub::SegmentedScanLoadBalancedPolicy
  {
    return cub::SegmentedScanLoadBalancedPolicy{
      static_cast<int>(BlockThreads),
      1,
      cub::BLOCK_LOAD_DIRECT,
      cub::LOAD_DEFAULT,
      cub::BLOCK_STORE_DIRECT,
      cub::BLOCK_SCAN_WARP_SCANS};
  }
};

template <unsigned int BlockThreads>
struct segmented_scan_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability, cub::SegmentedScanPolicy policy) const
    -> cub::SegmentedScanPolicy
  {
    policy.block.threads_per_block = static_cast<int>(BlockThreads);
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

// The "Sum" APIs do not take a user operator, so we extract the launched block size through a custom input iterator
// (block_size_extracting_constant_iterator). The "Scan" APIs take a user scan operator, so we wrap a plus<> in
// block_size_extracting_op which both records the block size and computes the expected result.

CUB_TEST("Device segmented exclusive sum can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  ::cuda::std::int64_t num_segments        = 3;
  thrust::device_vector<int> d_offsets     = {0, 4, 7, 9};
  auto d_offsets_it                        = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_out(9);
  c2h::device_vector<unsigned int> d_block_size(1);
  auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  auto env  = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  device_segmented_exclusive_sum(d_in, d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device segmented inclusive sum can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  ::cuda::std::int64_t num_segments        = 3;
  thrust::device_vector<int> d_offsets     = {0, 4, 7, 9};
  auto d_offsets_it                        = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_out(9);
  c2h::device_vector<unsigned int> d_block_size(1);
  auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  auto env  = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  device_segmented_inclusive_sum(d_in, d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device segmented exclusive scan can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  ::cuda::std::int64_t num_segments        = 3;
  thrust::device_vector<int> d_offsets     = {0, 4, 7, 9};
  auto d_offsets_it                        = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());
  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_op<::cuda::std::plus<>> scan_op{thrust::raw_pointer_cast(d_block_size.data())};
  auto env = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  device_segmented_exclusive_scan(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, scan_op, 100, env);

  const thrust::device_vector<int> expected{100, 108, 114, 121, 100, 103, 103, 100, 101};
  REQUIRE(d_out == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device segmented inclusive scan can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  ::cuda::std::int64_t num_segments        = 3;
  thrust::device_vector<int> d_offsets     = {0, 4, 7, 9};
  auto d_offsets_it                        = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());
  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_op<::cuda::std::plus<>> scan_op{thrust::raw_pointer_cast(d_block_size.data())};
  auto env = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  device_segmented_inclusive_scan(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, scan_op, env);

  const thrust::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};
  REQUIRE(d_out == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device segmented inclusive scan tuning can be modified", "[segmented_scan][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  ::cuda::std::int64_t num_segments        = 3;
  thrust::device_vector<int> d_offsets     = {0, 4, 7, 9};
  auto d_offsets_it                        = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size(), thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_op<::cuda::std::plus<>> scan_op{thrust::raw_pointer_cast(d_block_size.data())};

  {
    device_segmented_inclusive_scan(
      d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, scan_op, stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  auto env = cuda::execution::tune(segmented_scan_tuning_transform<target_block_size>{});

  device_segmented_inclusive_scan(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, scan_op, env);

  const thrust::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};
  REQUIRE(d_out == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device segmented inclusive scan init can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  ::cuda::std::int64_t num_segments        = 3;
  thrust::device_vector<int> d_offsets     = {0, 4, 7, 9};
  auto d_offsets_it                        = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());
  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_op<::cuda::std::plus<>> scan_op{thrust::raw_pointer_cast(d_block_size.data())};
  auto env = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  device_segmented_inclusive_scan_init(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, scan_op, 100, env);

  const thrust::device_vector<int> expected{108, 114, 121, 126, 103, 103, 112, 101, 103};
  REQUIRE(d_out == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST(
  "Device segmented scan with schedule properties can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  constexpr unsigned int other_block_size  = target_block_size == 64 ? 128 : 64;
  ::cuda::std::int64_t num_segments        = 3;
  thrust::device_vector<int> d_offsets     = {0, 4, 7, 9};
  auto d_offsets_it                        = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());
  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_op<::cuda::std::plus<>> scan_op{thrust::raw_pointer_cast(d_block_size.data())};
  const thrust::device_vector<int> expected{100, 108, 114, 121, 100, 103, 103, 100, 101};

  SECTION("with both selectors")
  {
    const auto env = stdexec::env{
      cub::segmented_scan_load_balancing,
      cuda::execution::tune(segmented_scan_tuning<other_block_size>{},
                            segmented_scan_load_balanced_tuning<target_block_size>{})};
    device_segmented_exclusive_scan(
      d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, scan_op, 100, env);
    REQUIRE(d_out == expected);
    REQUIRE(d_block_size[0] == target_block_size);
  }

  SECTION("with only the load-balanced selector")
  {
    const auto env = stdexec::env{cub::segmented_scan_load_balancing,
                                  cuda::execution::tune(segmented_scan_load_balanced_tuning<target_block_size>{})};
    device_segmented_exclusive_scan(
      d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, scan_op, 100, env);
    REQUIRE(d_out == expected);
    REQUIRE(d_block_size[0] == target_block_size);
  }

  // The block selector does not tune load balancing; this checks that the combination is accepted.
  SECTION("with only the block selector")
  {
    const auto env = stdexec::env{
      cub::segmented_scan_load_balancing, cuda::execution::tune(segmented_scan_tuning<target_block_size>{})};
    device_segmented_exclusive_scan(
      d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, scan_op, 100, env);
    REQUIRE(d_out == expected);
  }

  SECTION("with num_items and the block selector")
  {
    const auto env =
      stdexec::env{cub::segmented_scan_num_items(9), cuda::execution::tune(segmented_scan_tuning<target_block_size>{})};
    device_segmented_exclusive_scan(
      d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, scan_op, 100, env);
    REQUIRE(d_out == expected);
    REQUIRE(d_block_size[0] == target_block_size);
  }
}

CUB_TEST("Device segmented scan with num_items scans several segments per block through transform iterators",
         "[segmented_scan][device]",
         CUB_SMALL)
{
  constexpr int segment_size                  = 25;
  constexpr ::cuda::std::int64_t num_segments = 40;
  constexpr ::cuda::std::int64_t num_items    = num_segments * segment_size;
  constexpr int init                          = 3;

  // The tuned tile is 128 threads of one item each, with at most 512 segments per block.
  REQUIRE(cub::detail::segmented_scan::segments_per_block_for_mean(128, 512, num_segments, num_items) == 10);

  c2h::host_vector<int> h_offsets(num_segments + 1);
  for (int segment = 0; segment <= num_segments; ++segment)
  {
    h_offsets[segment] = segment * segment_size;
  }
  const c2h::device_vector<int> d_offsets = h_offsets;
  const int* d_offsets_it                 = thrust::raw_pointer_cast(d_offsets.data());

  // Input item j is -j, and the output iterator negates each scanned value.
  const auto d_in = cuda::make_transform_iterator(cuda::counting_iterator<int>{0}, ::cuda::std::negate<>{});
  const auto env =
    stdexec::env{cub::segmented_scan_num_items(num_items), cuda::execution::tune(segmented_scan_tuning<128>{})};

  // Writes segment s of the expected output at h_out_offsets[s].
  const auto scan_expected = [&](c2h::host_vector<int>& expected, const c2h::host_vector<int>& h_out_offsets) {
    for (int segment = 0; segment < num_segments; ++segment)
    {
      int sum = init;
      for (int item = 0; item < segment_size; ++item)
      {
        sum -= h_offsets[segment] + item;
        expected[h_out_offsets[segment] + item] = -sum;
      }
    }
  };

  SECTION("segments back to back")
  {
    c2h::host_vector<int> expected(num_items);
    scan_expected(expected, h_offsets);
    c2h::device_vector<int> d_out(num_items);
    const auto d_out_it = cuda::make_transform_output_iterator(d_out.begin(), ::cuda::std::negate<>{});

    device_segmented_inclusive_scan_init(
      d_in, d_out_it, d_offsets_it, d_offsets_it + 1, d_offsets_it, num_segments, ::cuda::std::plus<>{}, init, env);
    REQUIRE(expected == c2h::host_vector<int>(d_out));
  }

  SECTION("gaps between output segments")
  {
    constexpr int canary                      = ::cuda::std::numeric_limits<int>::min();
    constexpr int output_stride               = segment_size + 3;
    constexpr ::cuda::std::int64_t num_output = num_segments * output_stride;
    c2h::host_vector<int> h_out_offsets(num_segments);
    for (int segment = 0; segment < num_segments; ++segment)
    {
      h_out_offsets[segment] = segment * output_stride;
    }
    const c2h::device_vector<int> d_out_offsets = h_out_offsets;
    const int* d_out_offsets_it                 = thrust::raw_pointer_cast(d_out_offsets.data());

    c2h::host_vector<int> expected(num_output, canary);
    scan_expected(expected, h_out_offsets);
    c2h::device_vector<int> d_out(num_output, canary);
    const auto d_out_it = cuda::make_transform_output_iterator(d_out.begin(), ::cuda::std::negate<>{});

    device_segmented_inclusive_scan_init(
      d_in, d_out_it, d_offsets_it, d_offsets_it + 1, d_out_offsets_it, num_segments, ::cuda::std::plus<>{}, init, env);
    REQUIRE(expected == c2h::host_vector<int>(d_out));
  }
}

#endif // TEST_LAUNCH != 1

#if TEST_LAUNCH == 0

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

// The launch wrappers copy their arguments, which the non-copyable streams of test_with_custom_streams do not allow
CUB_TEST_CASE("Device segmented exclusive sum two-phase works with custom streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const c2h::device_vector<int> expected{0, 8, 14, 21, 0, 3, 3, 0, 1};

  SECTION("common offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
          d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, env);
      });
      REQUIRE(d_out == expected);
    });
  }

  SECTION("separate output offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
          d_temp_storage,
          temp_storage_bytes,
          d_in.begin(),
          d_out.begin(),
          offsets,
          offsets + 1,
          offsets,
          num_segments,
          env);
      });
      REQUIRE(d_out == expected);
    });
  }
}

CUB_TEST_CASE("Device segmented exclusive scan two-phase works with custom streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const c2h::device_vector<int> expected{100, 108, 114, 121, 100, 103, 103, 100, 101};

  SECTION("common offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
          d_temp_storage,
          temp_storage_bytes,
          d_in.begin(),
          d_out.begin(),
          offsets,
          offsets + 1,
          num_segments,
          cuda::std::plus<>{},
          100,
          env);
      });
      REQUIRE(d_out == expected);
    });
  }

  SECTION("separate output offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
          d_temp_storage,
          temp_storage_bytes,
          d_in.begin(),
          d_out.begin(),
          offsets,
          offsets + 1,
          offsets,
          num_segments,
          cuda::std::plus<>{},
          100,
          env);
      });
      REQUIRE(d_out == expected);
    });
  }
}

CUB_TEST_CASE("Device segmented inclusive sum two-phase works with custom streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const c2h::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};

  SECTION("common offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::InclusiveSegmentedSum(
          d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, env);
      });
      REQUIRE(d_out == expected);
    });
  }

  SECTION("separate output offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::InclusiveSegmentedSum(
          d_temp_storage,
          temp_storage_bytes,
          d_in.begin(),
          d_out.begin(),
          offsets,
          offsets + 1,
          offsets,
          num_segments,
          env);
      });
      REQUIRE(d_out == expected);
    });
  }
}

CUB_TEST_CASE("Device segmented inclusive scan two-phase works with custom streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const c2h::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};

  SECTION("common offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::InclusiveSegmentedScan(
          d_temp_storage,
          temp_storage_bytes,
          d_in.begin(),
          d_out.begin(),
          offsets,
          offsets + 1,
          num_segments,
          cuda::std::plus<>{},
          env);
      });
      REQUIRE(d_out == expected);
    });
  }

  SECTION("separate output offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::InclusiveSegmentedScan(
          d_temp_storage,
          temp_storage_bytes,
          d_in.begin(),
          d_out.begin(),
          offsets,
          offsets + 1,
          offsets,
          num_segments,
          cuda::std::plus<>{},
          env);
      });
      REQUIRE(d_out == expected);
    });
  }
}

CUB_TEST_CASE("Device segmented inclusive scan init two-phase works with custom streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const c2h::device_vector<int> expected{108, 114, 121, 126, 103, 103, 112, 101, 103};

  SECTION("common offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
          d_temp_storage,
          temp_storage_bytes,
          d_in.begin(),
          d_out.begin(),
          offsets,
          offsets + 1,
          num_segments,
          cuda::std::plus<>{},
          100,
          env);
      });
      REQUIRE(d_out == expected);
    });
  }

  SECTION("separate output offsets")
  {
    test_with_custom_streams([&](const auto& env) {
      run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
        return cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
          d_temp_storage,
          temp_storage_bytes,
          d_in.begin(),
          d_out.begin(),
          offsets,
          offsets + 1,
          offsets,
          num_segments,
          cuda::std::plus<>{},
          100,
          env);
      });
      REQUIRE(d_out == expected);
    });
  }
}

// Input segments [4, 9), [0, 2) and the empty [3, 3), out of order with gaps; the scan writes only the segments
CUB_TEST_CASE("Device segmented scan two-phase accepts schedule properties", "[segmented_scan][device]", CUB_SMALL)
{
  constexpr int canary                    = -1;
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_begins{4, 0, 3};
  const c2h::device_vector<int> d_ends{9, 2, 3};
  const int* begins = thrust::raw_pointer_cast(d_begins.data());
  const int* ends   = thrust::raw_pointer_cast(d_ends.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2, 4};
  c2h::device_vector<int> d_out(d_in.size(), canary);
  const c2h::device_vector<int> inclusive{8, 14, canary, canary, 3, 3, 12, 13, 15, canary};
  const c2h::device_vector<int> exclusive{100, 108, canary, canary, 100, 103, 103, 112, 113, canary};

  // Explicit capture: gcc 7 can ICE when a generic lambda captures num_segments implicitly
  const auto run = [&, num_segments](const auto& env) {
    thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
    run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedScan::InclusiveSegmentedSum(
        d_temp_storage, temp_storage_bytes, d_in.begin(), d_out.begin(), begins, ends, num_segments, env);
    });
    REQUIRE(d_out == inclusive);

    thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
    run_two_phase(env, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
        d_temp_storage,
        temp_storage_bytes,
        d_in.begin(),
        d_out.begin(),
        begins,
        ends,
        num_segments,
        cuda::std::plus<>{},
        100,
        env);
    });
    REQUIRE(d_out == exclusive);
  };
  run(stdexec::env{cub::segmented_scan_load_balancing});
  run(stdexec::env{cub::segmented_scan_num_items(7), cub::segmented_scan_load_balancing});

  // A size query without load balancing reports less storage than the load-balanced execution needs
  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedScan::InclusiveSegmentedSum(
            nullptr, temp_storage_bytes, d_in.begin(), d_out.begin(), begins, ends, num_segments, stdexec::env{}));
  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  thrust::fill(c2h::device_policy, d_out.begin(), d_out.end(), canary);
  REQUIRE(
    cudaErrorInvalidValue
    == cub::DeviceSegmentedScan::InclusiveSegmentedSum(
      thrust::raw_pointer_cast(temp_storage.data()),
      temp_storage_bytes,
      d_in.begin(),
      d_out.begin(),
      begins,
      ends,
      num_segments,
      stdexec::env{cub::segmented_scan_load_balancing}));
  REQUIRE(d_out == c2h::device_vector<int>(d_in.size(), canary));
}

#endif // TEST_LAUNCH == 0

// The graph launch appends its own stream argument, which cannot be combined with an environment
#if TEST_LAUNCH != 2

CUB_TEST_CASE("Device segmented exclusive sum two-phase accepts legacy null streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_segmented_exclusive_sum_two_phase(d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, nullptr);
  }
  SECTION("literal 0")
  {
    device_segmented_exclusive_sum_two_phase(d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_segmented_exclusive_sum_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cudaStream_t{});
  }
  SECTION("nullptr with separate output offsets")
  {
    device_segmented_exclusive_sum_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, nullptr);
  }
  SECTION("literal 0 with separate output offsets")
  {
    device_segmented_exclusive_sum_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, 0);
  }
  SECTION("cudaStream_t{} with separate output offsets")
  {
    device_segmented_exclusive_sum_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cudaStream_t{});
  }

  const c2h::device_vector<int> expected{0, 8, 14, 21, 0, 3, 3, 0, 1};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented exclusive scan two-phase accepts legacy null streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_segmented_exclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, 100, nullptr);
  }
  SECTION("literal 0")
  {
    device_segmented_exclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, 100, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_segmented_exclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, 100, cudaStream_t{});
  }
  SECTION("nullptr with separate output offsets")
  {
    device_segmented_exclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, 100, nullptr);
  }
  SECTION("literal 0 with separate output offsets")
  {
    device_segmented_exclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, 100, 0);
  }
  SECTION("cudaStream_t{} with separate output offsets")
  {
    device_segmented_exclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, 100, cudaStream_t{});
  }

  const c2h::device_vector<int> expected{100, 108, 114, 121, 100, 103, 103, 100, 101};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented inclusive sum two-phase accepts legacy null streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_segmented_inclusive_sum_two_phase(d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, nullptr);
  }
  SECTION("literal 0")
  {
    device_segmented_inclusive_sum_two_phase(d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_segmented_inclusive_sum_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cudaStream_t{});
  }
  SECTION("nullptr with separate output offsets")
  {
    device_segmented_inclusive_sum_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, nullptr);
  }
  SECTION("literal 0 with separate output offsets")
  {
    device_segmented_inclusive_sum_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, 0);
  }
  SECTION("cudaStream_t{} with separate output offsets")
  {
    device_segmented_inclusive_sum_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cudaStream_t{});
  }

  const c2h::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented inclusive scan two-phase accepts legacy null streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_segmented_inclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, nullptr);
  }
  SECTION("literal 0")
  {
    device_segmented_inclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_segmented_inclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, cudaStream_t{});
  }
  SECTION("nullptr with separate output offsets")
  {
    device_segmented_inclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, nullptr);
  }
  SECTION("literal 0 with separate output offsets")
  {
    device_segmented_inclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, 0);
  }
  SECTION("cudaStream_t{} with separate output offsets")
  {
    device_segmented_inclusive_scan_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, cudaStream_t{});
  }

  const c2h::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};
  REQUIRE(d_out == expected);
}

CUB_TEST_CASE("Device segmented inclusive scan init two-phase accepts legacy null streams",
              "[segmented_scan][device]",
              CUB_SMALL)
{
  const ::cuda::std::int64_t num_segments = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  const c2h::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  c2h::device_vector<int> d_out(d_in.size(), thrust::no_init);
  const stream_scope scope{cudaStream_t{}};

  SECTION("nullptr")
  {
    device_segmented_inclusive_scan_init_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, 100, nullptr);
  }
  SECTION("literal 0")
  {
    device_segmented_inclusive_scan_init_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, 100, 0);
  }
  SECTION("cudaStream_t{}")
  {
    device_segmented_inclusive_scan_init_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, 100, cudaStream_t{});
  }
  SECTION("nullptr with separate output offsets")
  {
    device_segmented_inclusive_scan_init_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, 100, nullptr);
  }
  SECTION("literal 0 with separate output offsets")
  {
    device_segmented_inclusive_scan_init_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, 100, 0);
  }
  SECTION("cudaStream_t{} with separate output offsets")
  {
    device_segmented_inclusive_scan_init_two_phase(
      d_in.begin(), d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, 100, cudaStream_t{});
  }

  const c2h::device_vector<int> expected{108, 114, 121, 126, 103, 103, 112, 101, 103};
  REQUIRE(d_out == expected);
}

// The tuning environments are empty classes, which older CTKs (at least 12.9 and 13.0) cannot pass as kernel
// parameters, so these tests cannot use the device launch (TEST_LAUNCH == 1).
#  if TEST_LAUNCH == 0

CUB_TEST("Device segmented exclusive sum two-phase can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const ::cuda::std::int64_t num_segments  = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_out(9, thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  const auto env  = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  SECTION("common offsets")
  {
    device_segmented_exclusive_sum_two_phase(d_in, d_out.begin(), offsets, offsets + 1, num_segments, env);
  }
  SECTION("separate output offsets")
  {
    device_segmented_exclusive_sum_two_phase(d_in, d_out.begin(), offsets, offsets + 1, offsets, num_segments, env);
  }
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device segmented exclusive scan two-phase can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const ::cuda::std::int64_t num_segments  = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_out(9, thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  const auto env  = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  SECTION("common offsets")
  {
    device_segmented_exclusive_scan_two_phase(
      d_in, d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, 100, env);
  }
  SECTION("separate output offsets")
  {
    device_segmented_exclusive_scan_two_phase(
      d_in, d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, 100, env);
  }
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device segmented inclusive sum two-phase can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const ::cuda::std::int64_t num_segments  = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_out(9, thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  const auto env  = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  SECTION("common offsets")
  {
    device_segmented_inclusive_sum_two_phase(d_in, d_out.begin(), offsets, offsets + 1, num_segments, env);
  }
  SECTION("separate output offsets")
  {
    device_segmented_inclusive_sum_two_phase(d_in, d_out.begin(), offsets, offsets + 1, offsets, num_segments, env);
  }
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("Device segmented inclusive scan two-phase can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const ::cuda::std::int64_t num_segments  = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_out(9, thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  const auto env  = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  SECTION("common offsets")
  {
    device_segmented_inclusive_scan_two_phase(
      d_in, d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, env);
  }
  SECTION("separate output offsets")
  {
    device_segmented_inclusive_scan_two_phase(
      d_in, d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, env);
  }
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST(
  "Device segmented inclusive scan init two-phase can be tuned", "[segmented_scan][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const ::cuda::std::int64_t num_segments  = 3;
  const c2h::device_vector<int> d_offsets{0, 4, 7, 9};
  const int* offsets = thrust::raw_pointer_cast(d_offsets.data());
  c2h::device_vector<int> d_out(9, thrust::no_init);
  c2h::device_vector<unsigned int> d_block_size(1, 0u);
  const auto d_in = block_size_extracting_constant_iterator(1, thrust::raw_pointer_cast(d_block_size.data()));
  const auto env  = cuda::execution::tune(segmented_scan_tuning<target_block_size>{});

  SECTION("common offsets")
  {
    device_segmented_inclusive_scan_init_two_phase(
      d_in, d_out.begin(), offsets, offsets + 1, num_segments, cuda::std::plus<>{}, 100, env);
  }
  SECTION("separate output offsets")
  {
    device_segmented_inclusive_scan_init_two_phase(
      d_in, d_out.begin(), offsets, offsets + 1, offsets, num_segments, cuda::std::plus<>{}, 100, env);
  }
  REQUIRE(d_block_size[0] == target_block_size);
}

#  endif // TEST_LAUNCH == 0

#endif // TEST_LAUNCH != 2

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test SegmentedScanPolicy properties", "[segmented_scan][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::SegmentedScanPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::SegmentedScanPolicy>);
  STATIC_REQUIRE(::cuda::std::semiregular<cub::SegmentedScanBlockPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::SegmentedScanBlockPolicy>);

  // aggregate init
  constexpr auto block1 = cub::SegmentedScanBlockPolicy{
    128,
    9,
    cub::BLOCK_LOAD_WARP_TRANSPOSE,
    cub::LOAD_DEFAULT,
    cub::BLOCK_STORE_WARP_TRANSPOSE,
    cub::BLOCK_SCAN_WARP_SCANS,
    512};
  constexpr auto p1 = cub::SegmentedScanPolicy{block1};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto block2 = cub::SegmentedScanBlockPolicy{
    .threads_per_block = 128,
    .items_per_thread  = 9,
    .load_algorithm    = cub::BLOCK_LOAD_WARP_TRANSPOSE,
    .load_modifier     = cub::LOAD_DEFAULT,
    .store_algorithm   = cub::BLOCK_STORE_WARP_TRANSPOSE,
    .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
    .max_segments      = 512};
  constexpr auto p2 = cub::SegmentedScanPolicy{.block = block2};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto block2 = block1;
  constexpr auto p2     = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(block1 == block2);
  STATIC_REQUIRE_FALSE(block1 != block2);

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
  REQUIRE(to_string(block1)
          == "SegmentedScanBlockPolicy { .threads_per_block = 128, .items_per_thread = 9"
             ", .load_algorithm = BLOCK_LOAD_WARP_TRANSPOSE, .load_modifier = LOAD_DEFAULT"
             ", .store_algorithm = BLOCK_STORE_WARP_TRANSPOSE, .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
             ", .max_segments_per_block = 512 }");
  REQUIRE(to_string(p1)
          == "SegmentedScanPolicy { .block = SegmentedScanBlockPolicy { .threads_per_block = 128"
             ", .items_per_thread = 9, .load_algorithm = BLOCK_LOAD_WARP_TRANSPOSE"
             ", .load_modifier = LOAD_DEFAULT, .store_algorithm = BLOCK_STORE_WARP_TRANSPOSE"
             ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS, .max_segments_per_block = 512 } }");
}

CUB_TEST("Test SegmentedScanLoadBalancedPolicy properties", "[segmented_scan][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::SegmentedScanLoadBalancedPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::SegmentedScanLoadBalancedPolicy>);

  // aggregate init
  constexpr auto p1 = cub::SegmentedScanLoadBalancedPolicy{
    128,
    4,
    cub::BLOCK_LOAD_WARP_TRANSPOSE,
    cub::LOAD_DEFAULT,
    cub::BLOCK_STORE_WARP_TRANSPOSE,
    cub::BLOCK_SCAN_WARP_SCANS};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::SegmentedScanLoadBalancedPolicy{
    .threads_per_block = 128,
    .items_per_thread  = 4,
    .load_algorithm    = cub::BLOCK_LOAD_WARP_TRANSPOSE,
    .load_modifier     = cub::LOAD_DEFAULT,
    .store_algorithm   = cub::BLOCK_STORE_WARP_TRANSPOSE,
    .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2 = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  std::ostringstream os;
  os << p1;
  REQUIRE(os.str()
          == "SegmentedScanLoadBalancedPolicy { .threads_per_block = 128, .items_per_thread = 4"
             ", .load_algorithm = BLOCK_LOAD_WARP_TRANSPOSE, .load_modifier = LOAD_DEFAULT"
             ", .store_algorithm = BLOCK_STORE_WARP_TRANSPOSE, .scan_algorithm = BLOCK_SCAN_WARP_SCANS }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
