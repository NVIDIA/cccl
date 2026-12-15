// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_segmented_scan.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/argument>
#include <cuda/devices>
#include <cuda/functional>
#include <cuda/std/cstdint>
#include <cuda/stream>

#include <iostream>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

#if _CCCL_STD_VER >= 2020
#  include <cub/block/block_load.cuh>
#  include <cub/block/block_scan.cuh>
#  include <cub/block/block_store.cuh>
#  include <cub/device/dispatch/tuning/tuning_segmented_scan.cuh>
#  include <cub/thread/thread_load.cuh>

#  include <cuda/execution.tune.h>
#endif // _CCCL_STD_VER >= 2020

CUB_TEST("cub::DeviceSegmentedScan::ExclusiveSegmentedSum accepts stream", "[segmented_scan][env]", CUB_SMALL)
{
  // example-begin exclusive-segmented-sum-env
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::ExclusiveSegmentedSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{0, 8, 14, 21, 0, 3, 3, 0, 1};
  // example-end exclusive-segmented-sum-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::ExclusiveSegmentedScan accepts stream", "[segmented_scan][env]", CUB_SMALL)
{
  // example-begin exclusive-segmented-scan-env
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, cuda::maximum<>{}, 4, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::ExclusiveSegmentedScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{4, 8, 8, 8, 4, 4, 4, 4, 4};
  // example-end exclusive-segmented-scan-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::InclusiveSegmentedSum accepts stream", "[segmented_scan][env]", CUB_SMALL)
{
  // example-begin inclusive-segmented-sum-env
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::InclusiveSegmentedSum(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::InclusiveSegmentedSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 1, 3};
  // example-end inclusive-segmented-sum-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::InclusiveSegmentedScan accepts stream", "[segmented_scan][env]", CUB_SMALL)
{
  // example-begin inclusive-segmented-scan-env
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::InclusiveSegmentedScan(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, cuda::maximum<>{}, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::InclusiveSegmentedScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{8, 8, 8, 8, 3, 3, 9, 1, 2};
  // example-end inclusive-segmented-scan-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::InclusiveSegmentedScanInit accepts stream", "[segmented_scan][env]", CUB_SMALL)
{
  // example-begin inclusive-segmented-scan-init-env
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
    d_in.begin(), d_out.begin(), d_offsets_it, d_offsets_it + 1, num_segments, cuda::maximum<>{}, 4, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::InclusiveSegmentedScanInit failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{8, 8, 8, 8, 4, 4, 9, 4, 4};
  // example-end inclusive-segmented-scan-init-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::ExclusiveSegmentedSum (separate offsets) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin exclusive-segmented-sum-separate-env
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
    d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::ExclusiveSegmentedSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{0, 1, 3, sentinel, 0, 4, sentinel, 0, 6, 13};
  // example-end exclusive-segmented-sum-separate-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::ExclusiveSegmentedScan (separate offsets) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin exclusive-segmented-scan-separate-env
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{3, 1, 4, 1, 5, 9, 2, 6};
  thrust::device_vector<int> d_out(10, sentinel);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
    d_in.begin(),
    d_out.begin(),
    d_in_off_it,
    d_in_off_it + 1,
    d_out_off_it,
    num_segments,
    cuda::maximum<>{},
    2,
    stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::ExclusiveSegmentedScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{2, 3, 3, sentinel, 2, 2, sentinel, 2, 9, 9};
  // example-end exclusive-segmented-scan-separate-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::InclusiveSegmentedSum (separate offsets) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin inclusive-segmented-sum-separate-env
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{1, 2, 3, 4, 5, 6, 7, 8};
  thrust::device_vector<int> d_out(10, sentinel);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::InclusiveSegmentedSum(
    d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::InclusiveSegmentedSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{1, 3, 6, sentinel, 4, 9, sentinel, 6, 13, 21};
  // example-end inclusive-segmented-sum-separate-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::InclusiveSegmentedScan (separate offsets) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin inclusive-segmented-scan-separate-env
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{3, 1, 4, 1, 5, 9, 2, 6};
  thrust::device_vector<int> d_out(10, sentinel);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::InclusiveSegmentedScan(
    d_in.begin(), d_out.begin(), d_in_off_it, d_in_off_it + 1, d_out_off_it, num_segments, cuda::maximum<>{}, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::InclusiveSegmentedScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{3, 3, 4, sentinel, 1, 5, sentinel, 9, 9, 9};
  // example-end inclusive-segmented-scan-separate-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::InclusiveSegmentedScanInit (separate offsets) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin inclusive-segmented-scan-init-separate-env
  const auto sentinel               = -1;
  ::cuda::std::int64_t num_segments = 3;
  thrust::device_vector<int> d_in_offsets{0, 3, 5, 8};
  thrust::device_vector<int> d_out_offsets{0, 4, 7};
  auto d_in_off_it  = thrust::raw_pointer_cast(d_in_offsets.data());
  auto d_out_off_it = thrust::raw_pointer_cast(d_out_offsets.data());
  thrust::device_vector<int> d_in{3, 1, 4, 1, 5, 9, 2, 6};
  thrust::device_vector<int> d_out(10, sentinel);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
    d_in.begin(),
    d_out.begin(),
    d_in_off_it,
    d_in_off_it + 1,
    d_out_off_it,
    num_segments,
    cuda::maximum<>{},
    7,
    stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::InclusiveSegmentedScanInit failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{7, 7, 7, sentinel, 7, 7, sentinel, 9, 9, 9};
  // example-end inclusive-segmented-scan-init-separate-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::ExclusiveSegmentedSum (fixed size) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin exclusive-segmented-sum-fixed-size-env
  // Two segments of four items each: [8, 6, 7, 5] and [3, 0, 9, 1]
  ::cuda::std::int64_t num_segments = 2;
  const int segment_size            = 4;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1};
  thrust::device_vector<int> d_out(d_in.size(), thrust::no_init);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::ExclusiveSegmentedSum(
    d_in.begin(), d_out.begin(), num_segments, segment_size, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::ExclusiveSegmentedSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{0, 8, 14, 21, 0, 3, 3, 12};
  // example-end exclusive-segmented-sum-fixed-size-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::ExclusiveSegmentedScan (fixed size) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin exclusive-segmented-scan-fixed-size-env
  // Two segments of four items each: [8, 6, 7, 5] and [3, 0, 9, 1]
  ::cuda::std::int64_t num_segments = 2;
  const int segment_size            = 4;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1};
  thrust::device_vector<int> d_out(d_in.size(), thrust::no_init);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
    d_in.begin(), d_out.begin(), num_segments, segment_size, cuda::maximum<>{}, 4, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::ExclusiveSegmentedScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{4, 8, 8, 8, 4, 4, 4, 9};
  // example-end exclusive-segmented-scan-fixed-size-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::InclusiveSegmentedSum (fixed size) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin inclusive-segmented-sum-fixed-size-env
  // Two segments of four items each: [8, 6, 7, 5] and [3, 0, 9, 1]
  ::cuda::std::int64_t num_segments = 2;
  // The segment size can also be annotated, here as a compile-time constant
  constexpr auto segment_size = cuda::args::constant<4>{};
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1};
  thrust::device_vector<int> d_out(d_in.size(), thrust::no_init);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::InclusiveSegmentedSum(
    d_in.begin(), d_out.begin(), num_segments, segment_size, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::InclusiveSegmentedSum failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{8, 14, 21, 26, 3, 3, 12, 13};
  // example-end inclusive-segmented-sum-fixed-size-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::InclusiveSegmentedScan (fixed size) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin inclusive-segmented-scan-fixed-size-env
  // Two segments of four items each: [8, 6, 7, 5] and [3, 0, 9, 1]
  ::cuda::std::int64_t num_segments = 2;
  const int segment_size            = 4;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1};
  thrust::device_vector<int> d_out(d_in.size(), thrust::no_init);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::InclusiveSegmentedScan(
    d_in.begin(), d_out.begin(), num_segments, segment_size, cuda::maximum<>{}, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::InclusiveSegmentedScan failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{8, 8, 8, 8, 3, 3, 9, 9};
  // example-end inclusive-segmented-scan-fixed-size-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::InclusiveSegmentedScanInit (fixed size) accepts stream",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin inclusive-segmented-scan-init-fixed-size-env
  // Two segments of four items each: [8, 6, 7, 5] and [3, 0, 9, 1]
  ::cuda::std::int64_t num_segments = 2;
  const int segment_size            = 4;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1};
  thrust::device_vector<int> d_out(d_in.size(), thrust::no_init);

  const cuda::stream stream{cuda::devices[0]};
  const cuda::stream_ref stream_ref{stream};

  auto error = cub::DeviceSegmentedScan::InclusiveSegmentedScanInit(
    d_in.begin(), d_out.begin(), num_segments, segment_size, cuda::maximum<>{}, 4, stream_ref);
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::InclusiveSegmentedScanInit failed with status: " << error << '\n';
  }

  const thrust::device_vector<int> expected{8, 8, 8, 8, 4, 4, 9, 9};
  // example-end inclusive-segmented-scan-init-fixed-size-env
  stream.sync();

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

#if _CCCL_STD_VER >= 2020

// example-begin segmented-scan-policy-selector
struct SegmentedScanPolicySelector
{
  __host__ __device__ constexpr auto operator()(cuda::compute_capability cc) const -> cub::SegmentedScanPolicy
  {
    return {.block = {.threads_per_block = 128,
                      .items_per_thread  = cc > cuda::compute_capability{9, 0} ? 11 : 9,
                      .load_algorithm    = cub::BLOCK_LOAD_WARP_TRANSPOSE,
                      .load_modifier     = cub::LOAD_DEFAULT,
                      .store_algorithm   = cub::BLOCK_STORE_WARP_TRANSPOSE,
                      .scan_algorithm    = cub::BLOCK_SCAN_WARP_SCANS,
                      .max_segments      = 512}};
  }
};
// example-end segmented-scan-policy-selector

CUB_TEST("cub::DeviceSegmentedScan::ExclusiveSegmentedScan accepts a custom policy selector",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  // example-begin segmented-scan-tuning
  ::cuda::std::int64_t num_segments    = 3;
  thrust::device_vector<int> d_offsets = {0, 4, 7, 9};
  auto d_offsets_it                    = thrust::raw_pointer_cast(d_offsets.data());
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size());

  const auto error = cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
    d_in.begin(),
    d_out.begin(),
    d_offsets_it,
    d_offsets_it + 1,
    num_segments,
    ::cuda::std::plus<>{},
    0,
    cuda::execution::tune(SegmentedScanPolicySelector{}));
  if (error != cudaSuccess)
  {
    std::cerr << "cub::DeviceSegmentedScan::ExclusiveSegmentedScan failed with status: " << error << '\n';
  }

  thrust::device_vector<int> expected{0, 8, 14, 21, 0, 3, 3, 0, 1};
  // example-end segmented-scan-tuning

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

CUB_TEST("cub::DeviceSegmentedScan::ExclusiveSegmentedScan (fixed size) accepts a custom policy selector",
         "[segmented_scan][env]",
         CUB_SMALL)
{
  ::cuda::std::int64_t num_segments = 3;
  int segment_size                  = 3;
  thrust::device_vector<int> d_in{8, 6, 7, 5, 3, 0, 9, 1, 2};
  thrust::device_vector<int> d_out(d_in.size(), thrust::no_init);

  const auto error = cub::DeviceSegmentedScan::ExclusiveSegmentedScan(
    d_in.begin(),
    d_out.begin(),
    num_segments,
    segment_size,
    ::cuda::std::plus<>{},
    0,
    cuda::execution::tune(SegmentedScanPolicySelector{}));

  thrust::device_vector<int> expected{0, 8, 14, 0, 5, 8, 0, 9, 10};

  REQUIRE(error == cudaSuccess);
  REQUIRE(d_out == expected);
}

#endif // _CCCL_STD_VER >= 2020
