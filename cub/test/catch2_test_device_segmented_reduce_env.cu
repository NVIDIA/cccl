// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_reduce.cuh>
#include <cub/detail/key_value_pair.cuh>
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_segmented_reduce.cuh>
#include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_reduce.cuh>
#include <cub/thread/thread_load.cuh>

#include <thrust/sequence.h> // IWYU pragma: keep

#include <cuda/__cccl_config>
#include <cuda/__functional/call_or.h> // IWYU pragma: keep
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/initializer_list>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream> // IWYU pragma: keep

#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "stream_registry_factory.h" // IWYU pragma: keep
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

#if TEST_LAUNCH == 0
#  include <c2h/buffer_generators.cuh>
#  include <c2h/device_policy.h>
#endif // TEST_LAUNCH == 0

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedReduce::Reduce, device_segmented_reduce);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedReduce::Sum, device_segmented_reduce_sum);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedReduce::Min, device_segmented_reduce_min);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedReduce::Max, device_segmented_reduce_max);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedReduce::ArgMin, device_segmented_reduce_argmin);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSegmentedReduce::ArgMax, device_segmented_reduce_argmax);

DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Reduce, device_segmented_reduce_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Sum, device_segmented_reduce_sum_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Min, device_segmented_reduce_min_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Max, device_segmented_reduce_max_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::ArgMin, device_segmented_reduce_argmin_two_phase);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::ArgMax, device_segmented_reduce_argmax_two_phase);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include <cuda/execution.determinism.h> // IWYU pragma: keep
#include <cuda/execution.require.h> // IWYU pragma: keep

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

template <typename T>
void check_output(cuda::stream_ref stream, const cuda::device_buffer<T>& output, cuda::std::initializer_list<T> expected)
{
  const cuda::std::span<const T> reference{expected.begin(), expected.size()};
  REQUIRE_THAT(output, c2h::Equals(stream, reference));
}

// Test data: 3 segments: {8,6,7,5, 3,0,9, 1,2} with offsets {0,4,7,9}

#if TEST_LAUNCH == 0

CUB_TEST_CASE("Device segmented reduce works with default environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, device, 3, cuda::no_init);

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedReduce::Reduce(
            d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, ::cuda::std::plus<>{}, 0));

  check_output(stream, d_out, {26, 12, 3});
}

CUB_TEST_CASE("Device segmented sum works with default environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, device, 3, cuda::no_init);

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedReduce::Sum(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  check_output(stream, d_out, {26, 12, 3});
}

CUB_TEST_CASE("Device segmented min works with default environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, device, 3, cuda::no_init);

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedReduce::Min(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  check_output(stream, d_out, {5, 0, 1});
}

CUB_TEST_CASE("Device segmented max works with default environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, device, 3, cuda::no_init);

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedReduce::Max(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  check_output(stream, d_out, {8, 9, 2});
}

CUB_TEST_CASE("Device segmented argmin works with default environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, device, 3, cuda::no_init);

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::ArgMin(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  check_output(stream, d_out, {{3, 5}, {1, 0}, {0, 1}});
}

CUB_TEST_CASE("Device segmented argmax works with default environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, device, 3, cuda::no_init);

  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::ArgMax(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  check_output(stream, d_out, {{0, 8}, {2, 9}, {1, 2}});
}

CUB_TEST_CASE("Device fixed-size segmented reduce works with default environment",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 2;
  const int segment_size = 3;
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
  auto d_out             = c2h::make_device_buffer<int>(stream, device, 2, cuda::no_init);

  REQUIRE(cudaSuccess
          == cub::DeviceSegmentedReduce::Reduce(
            d_in.data(), d_out.data(), num_segments, segment_size, ::cuda::std::plus<>{}, 0));

  check_output(stream, d_out, {21, 8});
}

CUB_TEST_CASE("Device fixed-size segmented sum works with default environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 2;
  const int segment_size = 3;
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
  auto d_out             = c2h::make_device_buffer<int>(stream, device, 2, cuda::no_init);

  REQUIRE(cudaSuccess == cub::DeviceSegmentedReduce::Sum(d_in.data(), d_out.data(), num_segments, segment_size));

  check_output(stream, d_out, {21, 8});
}

CUB_TEST_CASE("Device fixed-size segmented min works with default environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 2;
  const int segment_size = 3;
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
  auto d_out             = c2h::make_device_buffer<int>(stream, device, 2, cuda::no_init);

  REQUIRE(cudaSuccess == cub::DeviceSegmentedReduce::Min(d_in.data(), d_out.data(), num_segments, segment_size));

  check_output(stream, d_out, {6, 0});
}

CUB_TEST_CASE("Device fixed-size segmented max works with default environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 2;
  const int segment_size = 3;
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
  auto d_out             = c2h::make_device_buffer<int>(stream, device, 2, cuda::no_init);

  REQUIRE(cudaSuccess == cub::DeviceSegmentedReduce::Max(d_in.data(), d_out.data(), num_segments, segment_size));

  check_output(stream, d_out, {8, 5});
}

CUB_TEST_CASE("Device fixed-size segmented argmin works with default environment",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 2;
  const int segment_size = 3;
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
  auto d_out             = c2h::make_device_buffer<cuda::std::pair<int, int>>(stream, device, 2, cuda::no_init);

  REQUIRE(cudaSuccess == cub::DeviceSegmentedReduce::ArgMin(d_in.data(), d_out.data(), num_segments, segment_size));

  check_output(stream, d_out, {{1, 6}, {2, 0}});
}

CUB_TEST_CASE("Device fixed-size segmented argmax works with default environment",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const auto stream = c2h::default_stream_ref();
  const auto device = c2h::current_device();

  const int num_segments = 2;
  const int segment_size = 3;
  const auto d_in        = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
  auto d_out             = c2h::make_device_buffer<cuda::std::pair<int, int>>(stream, device, 2, cuda::no_init);

  REQUIRE(cudaSuccess == cub::DeviceSegmentedReduce::ArgMax(d_in.data(), d_out.data(), num_segments, segment_size));

  check_output(stream, d_out, {{0, 8}, {0, 5}});
}

#endif

CUB_TEST("Device segmented reduce uses environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::Reduce(
      nullptr,
      expected_bytes_allocated,
      d_in.data(),
      d_out.data(),
      num_segments,
      d_offsets_it,
      d_offsets_it + 1,
      ::cuda::std::plus<>{},
      0));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_segmented_reduce(
    d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, ::cuda::std::plus<>{}, 0, env);

  check_output(stream, d_out, {26, 12, 3});
}

CUB_TEST("Device segmented sum uses environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::Sum(
      nullptr, expected_bytes_allocated, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_segmented_reduce_sum(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {26, 12, 3});
}

CUB_TEST("Device segmented min uses environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::Min(
      nullptr, expected_bytes_allocated, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_segmented_reduce_min(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {5, 0, 1});
}

CUB_TEST("Device segmented max uses environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::Max(
      nullptr, expected_bytes_allocated, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_segmented_reduce_max(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {8, 9, 2});
}

CUB_TEST("Device segmented argmin uses environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, 3, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::ArgMin(
      nullptr, expected_bytes_allocated, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_segmented_reduce_argmin(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {{3, 5}, {1, 0}, {0, 1}});
}

CUB_TEST("Device segmented argmax uses environment", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, 3, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSegmentedReduce::ArgMax(
      nullptr, expected_bytes_allocated, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_segmented_reduce_argmax(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {{0, 8}, {2, 9}, {1, 2}});
}

template <int ThreadsPerBlock>
struct segmented_reduce_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability) const -> cub::SegmentedReducePolicy
  {
    auto rp = cub::ReducePassPolicy{ThreadsPerBlock, 1, 1, cub::BLOCK_REDUCE_WARP_REDUCTIONS, cub::LOAD_DEFAULT};
    // need the repetition of the return type for GCC9
    return cub::SegmentedReducePolicy{
      rp,
      cub::SegmentedReduceWarpReducePolicy{ThreadsPerBlock, 32, 1, 1, cub::LOAD_DEFAULT},
      cub::SegmentedReduceWarpReducePolicy{ThreadsPerBlock, 1, 1, 1, cub::LOAD_DEFAULT}};
  }
};

template <int ThreadsPerBlock>
struct segmented_reduce_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability, cub::SegmentedReducePolicy policy) const
    -> cub::SegmentedReducePolicy
  {
    // the code path taken depends on the segment sizes, so change all sub-policies
    policy.large_reduce.threads_per_block  = ThreadsPerBlock;
    policy.medium_reduce.threads_per_block = ThreadsPerBlock;
    policy.small_reduce.threads_per_block  = ThreadsPerBlock;
    return policy;
  }
};

using block_sizes = c2h::type_list<cuda::std::integral_constant<int, 64>, cuda::std::integral_constant<int, 128>>;

#if TEST_LAUNCH != 1

CUB_TEST("DeviceSegmentedReduce::Reduce can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<::cuda::std::plus<>> reduce_op{d_block_size.data()};

  // We are expecting that `unrelated_tuning` is ignored
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, reduce_op, 0, env);

  check_output(stream, d_out, {26, 12, 3});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::Reduce tuning can be modified", "[segmented_reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<::cuda::std::plus<>> reduce_op{d_block_size.data()};

  {
    device_segmented_reduce(
      d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, reduce_op, 0, cuda::stream_ref{stream});
    const unsigned int default_block_size = c2h::read_single(stream, d_block_size);
    REQUIRE(default_block_size != target_block_size);
    cuda::fill_bytes(stream, d_block_size, 0);
  }

  auto env = stdexec::env{cuda::stream_ref{stream},
                          cuda::execution::tune(segmented_reduce_tuning_transform<target_block_size>{})};

  device_segmented_reduce(d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, reduce_op, 0, env);

  check_output(stream, d_out, {26, 12, 3});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("Fixed-size DeviceSegmentedReduce::Reduce can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0});
  auto d_out             = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<::cuda::std::plus<>> reduce_op{d_block_size.data()};

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce(d_in.data(), d_out.data(), num_segments, segment_size, reduce_op, 0, env);

  check_output(stream, d_out, {21, 8});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::Sum can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  // use block_size_recording_iterator to embed blockDim info in the input type and query after
  // since Sum can not take a custom reduction_op
  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_sum(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {4, 3, 2});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("Fixed-size DeviceSegmentedReduce::Sum can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  // use block_size_recording_iterator to embed blockDim info in the input type and query after
  // since Sum can not take a custom reduction_op
  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_sum(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {3, 3});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::Min can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_min(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {1, 1, 1});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("Fixed-size DeviceSegmentedReduce::Min can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_min(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {1, 1});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::Max can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_max(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {1, 1, 1});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("Fixed-size DeviceSegmentedReduce::Max can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_max(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {1, 1});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::ArgMin can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_argmin(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {{0, 1}, {0, 1}, {0, 1}});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("Fixed-size DeviceSegmentedReduce::ArgMin can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<cuda::std::pair<int, int>>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_argmin(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {{0, 1}, {0, 1}});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::ArgMax can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_argmax(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {{0, 1}, {0, 1}, {0, 1}});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("Fixed-size DeviceSegmentedReduce::ArgMax can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<cuda::std::pair<int, int>>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_argmax(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {{0, 1}, {0, 1}});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

#endif // TEST_LAUNCH != 1

#if TEST_LAUNCH == 0

// The launch wrappers copy their arguments, which the non-copyable stream types of test_with_custom_streams do not
// allow, so the two-phase overloads are called directly with custom streams. Test them with host launch only.

// Runs the two-phase overload wrapped by two_phase: queries the temporary storage size, executes with the allocated
// storage, and checks that all kernels are launched on the stream of env.
template <class TwoPhaseFn>
void run_two_phase(cuda::stream_ref stream, TwoPhaseFn two_phase)
{
  const stream_scope scope{stream.get()};

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess == two_phase(nullptr, temp_storage_bytes));

  auto temp_storage =
    c2h::make_device_buffer<cuda::std::uint8_t>(stream, c2h::current_device(), temp_storage_bytes, cuda::no_init);
  REQUIRE(cudaSuccess == two_phase(temp_storage.data(), temp_storage_bytes));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  stream.sync();
}

CUB_TEST_CASE("Device segmented reduce two-phase works with custom streams", "[segmented_reduce][device]", CUB_SMALL)
{
  const int num_segments = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream    = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device    = c2h::current_device();
    const auto d_offsets = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
    auto d_offsets_it    = d_offsets.data();
    const auto d_in      = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
    auto d_out           = c2h::make_device_buffer<int>(stream, device, 3, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::Reduce(
        d_temp_storage,
        temp_storage_bytes,
        d_in.data(),
        d_out.data(),
        num_segments,
        d_offsets_it,
        d_offsets_it + 1,
        ::cuda::std::plus<>{},
        0,
        env);
    });

    check_output(stream, d_out, {26, 12, 3});
  });
}

CUB_TEST_CASE("Device fixed-size segmented reduce two-phase works with custom streams",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const int num_segments = 2;
  const int segment_size = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device = c2h::current_device();
    const auto d_in   = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
    auto d_out        = c2h::make_device_buffer<int>(stream, device, 2, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::Reduce(
        d_temp_storage,
        temp_storage_bytes,
        d_in.data(),
        d_out.data(),
        num_segments,
        segment_size,
        ::cuda::std::plus<>{},
        0,
        env);
    });

    check_output(stream, d_out, {21, 8});
  });
}

CUB_TEST_CASE("Device segmented sum two-phase works with custom streams", "[segmented_reduce][device]", CUB_SMALL)
{
  const int num_segments = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream    = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device    = c2h::current_device();
    const auto d_offsets = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
    auto d_offsets_it    = d_offsets.data();
    const auto d_in      = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
    auto d_out           = c2h::make_device_buffer<int>(stream, device, 3, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::Sum(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);
    });

    check_output(stream, d_out, {26, 12, 3});
  });
}

CUB_TEST_CASE("Device fixed-size segmented sum two-phase works with custom streams",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const int num_segments = 2;
  const int segment_size = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device = c2h::current_device();
    const auto d_in   = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
    auto d_out        = c2h::make_device_buffer<int>(stream, device, 2, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::Sum(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, segment_size, env);
    });

    check_output(stream, d_out, {21, 8});
  });
}

CUB_TEST_CASE("Device segmented min two-phase works with custom streams", "[segmented_reduce][device]", CUB_SMALL)
{
  const int num_segments = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream    = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device    = c2h::current_device();
    const auto d_offsets = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
    auto d_offsets_it    = d_offsets.data();
    const auto d_in      = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
    auto d_out           = c2h::make_device_buffer<int>(stream, device, 3, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::Min(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);
    });

    check_output(stream, d_out, {5, 0, 1});
  });
}

CUB_TEST_CASE("Device fixed-size segmented min two-phase works with custom streams",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const int num_segments = 2;
  const int segment_size = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device = c2h::current_device();
    const auto d_in   = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
    auto d_out        = c2h::make_device_buffer<int>(stream, device, 2, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::Min(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, segment_size, env);
    });

    check_output(stream, d_out, {6, 0});
  });
}

CUB_TEST_CASE("Device segmented max two-phase works with custom streams", "[segmented_reduce][device]", CUB_SMALL)
{
  const int num_segments = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream    = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device    = c2h::current_device();
    const auto d_offsets = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
    auto d_offsets_it    = d_offsets.data();
    const auto d_in      = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
    auto d_out           = c2h::make_device_buffer<int>(stream, device, 3, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::Max(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);
    });

    check_output(stream, d_out, {8, 9, 2});
  });
}

CUB_TEST_CASE("Device fixed-size segmented max two-phase works with custom streams",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const int num_segments = 2;
  const int segment_size = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device = c2h::current_device();
    const auto d_in   = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
    auto d_out        = c2h::make_device_buffer<int>(stream, device, 2, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::Max(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, segment_size, env);
    });

    check_output(stream, d_out, {8, 5});
  });
}

CUB_TEST_CASE("Device segmented argmin two-phase works with custom streams", "[segmented_reduce][device]", CUB_SMALL)
{
  const int num_segments = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream    = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device    = c2h::current_device();
    const auto d_offsets = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
    auto d_offsets_it    = d_offsets.data();
    const auto d_in      = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
    auto d_out           = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, device, 3, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::ArgMin(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);
    });

    check_output(stream, d_out, {{3, 5}, {1, 0}, {0, 1}});
  });
}

CUB_TEST_CASE("Device fixed-size segmented argmin two-phase works with custom streams",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const int num_segments = 2;
  const int segment_size = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device = c2h::current_device();
    const auto d_in   = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
    auto d_out        = c2h::make_device_buffer<cuda::std::pair<int, int>>(stream, device, 2, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::ArgMin(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, segment_size, env);
    });

    check_output(stream, d_out, {{1, 6}, {2, 0}});
  });
}

CUB_TEST_CASE("Device segmented argmax two-phase works with custom streams", "[segmented_reduce][device]", CUB_SMALL)
{
  const int num_segments = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream    = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device    = c2h::current_device();
    const auto d_offsets = c2h::make_device_buffer<int>(stream, device, {0, 4, 7, 9});
    auto d_offsets_it    = d_offsets.data();
    const auto d_in      = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
    auto d_out           = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, device, 3, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::ArgMax(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);
    });

    check_output(stream, d_out, {{0, 8}, {2, 9}, {1, 2}});
  });
}

CUB_TEST_CASE("Device fixed-size segmented argmax two-phase works with custom streams",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const int num_segments = 2;
  const int segment_size = 3;

  test_with_custom_streams([&](const auto& env) {
    const auto stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);
    const auto device = c2h::current_device();
    const auto d_in   = c2h::make_device_buffer<int>(stream, device, {8, 6, 7, 5, 3, 0});
    auto d_out        = c2h::make_device_buffer<cuda::std::pair<int, int>>(stream, device, 2, cuda::no_init);

    run_two_phase(stream, [&](void* d_temp_storage, size_t& temp_storage_bytes) {
      return cub::DeviceSegmentedReduce::ArgMax(
        d_temp_storage, temp_storage_bytes, d_in.data(), d_out.data(), num_segments, segment_size, env);
    });

    check_output(stream, d_out, {{0, 8}, {0, 5}});
  });
}

// The tuning and determinism environments are empty classes, which older CTKs (at least 12.9 and 13.0) cannot pass as
// kernel parameters, so these tests cannot use the device launch (TEST_LAUNCH == 1).
CUB_TEST("DeviceSegmentedReduce::Reduce two-phase can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0, 9, 1, 2});
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<::cuda::std::plus<>> reduce_op{d_block_size.data()};

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_two_phase(
    d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, reduce_op, 0, env);

  check_output(stream, d_out, {26, 12, 3});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("Fixed-size DeviceSegmentedReduce::Reduce two-phase can be tuned",
         "[segmented_reduce][device]",
         CUB_SMALL,
         block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  const auto d_in        = c2h::make_device_buffer<int>(stream, {8, 6, 7, 5, 3, 0});
  auto d_out             = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<::cuda::std::plus<>> reduce_op{d_block_size.data()};

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_two_phase(d_in.data(), d_out.data(), num_segments, segment_size, reduce_op, 0, env);

  check_output(stream, d_out, {21, 8});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::Sum two-phase can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  // Sum can not take a custom reduction_op, so the input iterator records the block size
  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_sum_two_phase(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {4, 3, 2});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST(
  "Fixed-size DeviceSegmentedReduce::Sum two-phase can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  // Sum can not take a custom reduction_op, so the input iterator records the block size
  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_sum_two_phase(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {3, 3});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::Min two-phase can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_min_two_phase(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {1, 1, 1});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST(
  "Fixed-size DeviceSegmentedReduce::Min two-phase can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_min_two_phase(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {1, 1});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::Max two-phase can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<int>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_max_two_phase(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {1, 1, 1});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST(
  "Fixed-size DeviceSegmentedReduce::Max two-phase can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_max_two_phase(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {1, 1});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::ArgMin two-phase can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_argmin_two_phase(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {{0, 1}, {0, 1}, {0, 1}});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("Fixed-size DeviceSegmentedReduce::ArgMin two-phase can be tuned",
         "[segmented_reduce][device]",
         CUB_SMALL,
         block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<cuda::std::pair<int, int>>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_argmin_two_phase(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {{0, 1}, {0, 1}});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DeviceSegmentedReduce::ArgMax two-phase can be tuned", "[segmented_reduce][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 3;
  const auto d_offsets   = c2h::make_device_buffer<int>(stream, {0, 4, 7, 9});
  auto d_offsets_it      = d_offsets.data();
  auto d_out             = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(stream, 3, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_argmax_two_phase(d_in, d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);

  check_output(stream, d_out, {{0, 1}, {0, 1}, {0, 1}});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("Fixed-size DeviceSegmentedReduce::ArgMax two-phase can be tuned",
         "[segmented_reduce][device]",
         CUB_SMALL,
         block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;

  const int num_segments = 2;
  const int segment_size = 3;
  auto d_out             = c2h::make_device_buffer<cuda::std::pair<int, int>>(stream, 2, cuda::no_init);
  auto d_block_size      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  auto d_in = block_size_extracting_constant_iterator(1, d_block_size.data());
  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(segmented_reduce_tuning<target_block_size>{})};

  device_segmented_reduce_argmax_two_phase(d_in, d_out.data(), num_segments, segment_size, env);

  check_output(stream, d_out, {{0, 1}, {0, 1}});
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

// The two-phase overloads read the determinism requirement from the environment like the single-phase ones: both
// supported levels are accepted, and a run_to_run floating-point sum produces the same result as the single-phase
// overload.
CUB_TEST_CASE("Device segmented reduce two-phase honors determinism requirements",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_segments = 10;
  const int segment_size = 1'000;
  const int num_items    = num_segments * segment_size;
  auto d_in              = c2h::make_device_buffer<float>(stream, num_items, cuda::no_init);
  c2h::gen(C2H_SEED(1), d_in, -100.0f, 100.0f);
  auto d_offsets = c2h::make_device_buffer<int>(stream, num_segments + 1, cuda::no_init);
  thrust::sequence(
    c2h::device_policy.on(stream.get()), d_offsets.data(), d_offsets.data() + d_offsets.size(), 0, segment_size);
  auto d_offsets_it = d_offsets.data();

  const auto op = ::cuda::std::plus<float>{};

  auto d_reference = c2h::make_device_buffer<float>(stream, num_segments, cuda::no_init);
  auto d_out       = c2h::make_device_buffer<float>(stream, num_segments, cuda::no_init);

  SECTION("run_to_run")
  {
    auto reference = c2h::make_host_buffer<float>(stream, num_segments, cuda::no_init);
    const auto env =
      stdexec::env{cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::run_to_run)};

    REQUIRE(cudaSuccess
            == cub::DeviceSegmentedReduce::Reduce(
              d_in.data(), d_reference.data(), num_segments, d_offsets_it, d_offsets_it + 1, op, 0.0f, env));
    device_segmented_reduce_two_phase(
      d_in.data(), d_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, op, 0.0f, env);
    c2h::copy_to_host(stream, d_reference, reference);
    REQUIRE_THAT(d_out, c2h::Equals(stream, reference));

    REQUIRE(cudaSuccess
            == cub::DeviceSegmentedReduce::Reduce(
              d_in.data(), d_reference.data(), num_segments, segment_size, op, 0.0f, env));
    device_segmented_reduce_two_phase(d_in.data(), d_out.data(), num_segments, segment_size, op, 0.0f, env);
    c2h::copy_to_host(stream, d_reference, reference);
    REQUIRE_THAT(d_out, c2h::Equals(stream, reference));
  }

  SECTION("not_guaranteed")
  {
    const auto env =
      stdexec::env{cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::not_guaranteed)};

    // integer sums are exact regardless of the reduction order
    auto d_int_in  = c2h::make_device_buffer<int>(stream, num_items, 1);
    auto d_int_out = c2h::make_device_buffer<int>(stream, num_segments, cuda::no_init);
    auto expected  = c2h::make_host_buffer<int>(stream, num_segments, segment_size);

    device_segmented_reduce_sum_two_phase(
      d_int_in.data(), d_int_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, env);
    REQUIRE_THAT(d_int_out, c2h::Equals(stream, expected));

    device_segmented_reduce_sum_two_phase(d_int_in.data(), d_int_out.data(), num_segments, segment_size, env);
    REQUIRE_THAT(d_int_out, c2h::Equals(stream, expected));
  }
}

#endif // TEST_LAUNCH == 0

// The graph launch (TEST_LAUNCH == 2) appends its own stream argument, so it cannot be combined with an environment.
#if TEST_LAUNCH != 2

// Runs every two-phase overload with the given legacy stream argument
template <class StreamT>
void check_two_phase_overloads_with_legacy_stream(StreamT stream)
{
  const auto default_stream = c2h::default_stream_ref();
  const auto device         = c2h::current_device();

  // variable-size segments: {8,6,7,5, 3,0,9, 1,2}
  {
    const int num_segments = 3;
    const auto d_offsets   = c2h::make_device_buffer<int>(default_stream, device, {0, 4, 7, 9});
    auto d_offsets_it      = d_offsets.data();
    const auto d_in        = c2h::make_device_buffer<int>(default_stream, device, {8, 6, 7, 5, 3, 0, 9, 1, 2});
    auto d_reduce_out      = c2h::make_device_buffer<int>(default_stream, device, 3, cuda::no_init);
    auto d_sum_out         = c2h::make_device_buffer<int>(default_stream, device, 3, cuda::no_init);
    auto d_min_out         = c2h::make_device_buffer<int>(default_stream, device, 3, cuda::no_init);
    auto d_max_out         = c2h::make_device_buffer<int>(default_stream, device, 3, cuda::no_init);
    auto d_argmin_out = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(default_stream, device, 3, cuda::no_init);
    auto d_argmax_out = c2h::make_device_buffer<cub::KeyValuePair<int, int>>(default_stream, device, 3, cuda::no_init);

    {
      const stream_scope scope{cudaStream_t{}};
      device_segmented_reduce_two_phase(
        d_in.data(), d_reduce_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, ::cuda::std::plus<>{}, 0, stream);
      device_segmented_reduce_sum_two_phase(
        d_in.data(), d_sum_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, stream);
      device_segmented_reduce_min_two_phase(
        d_in.data(), d_min_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, stream);
      device_segmented_reduce_max_two_phase(
        d_in.data(), d_max_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, stream);
      device_segmented_reduce_argmin_two_phase(
        d_in.data(), d_argmin_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, stream);
      device_segmented_reduce_argmax_two_phase(
        d_in.data(), d_argmax_out.data(), num_segments, d_offsets_it, d_offsets_it + 1, stream);
    }

    check_output(default_stream, d_reduce_out, {26, 12, 3});
    check_output(default_stream, d_sum_out, {26, 12, 3});
    check_output(default_stream, d_min_out, {5, 0, 1});
    check_output(default_stream, d_max_out, {8, 9, 2});
    check_output(default_stream, d_argmin_out, {{3, 5}, {1, 0}, {0, 1}});
    check_output(default_stream, d_argmax_out, {{0, 8}, {2, 9}, {1, 2}});
  }

  // fixed-size segments: {8,6,7, 5,3,0}
  {
    const int num_segments = 2;
    const int segment_size = 3;
    const auto d_in        = c2h::make_device_buffer<int>(default_stream, device, {8, 6, 7, 5, 3, 0});
    auto d_reduce_out      = c2h::make_device_buffer<int>(default_stream, device, 2, cuda::no_init);
    auto d_sum_out         = c2h::make_device_buffer<int>(default_stream, device, 2, cuda::no_init);
    auto d_min_out         = c2h::make_device_buffer<int>(default_stream, device, 2, cuda::no_init);
    auto d_max_out         = c2h::make_device_buffer<int>(default_stream, device, 2, cuda::no_init);
    auto d_argmin_out = c2h::make_device_buffer<cuda::std::pair<int, int>>(default_stream, device, 2, cuda::no_init);
    auto d_argmax_out = c2h::make_device_buffer<cuda::std::pair<int, int>>(default_stream, device, 2, cuda::no_init);

    {
      const stream_scope scope{cudaStream_t{}};
      device_segmented_reduce_two_phase(
        d_in.data(), d_reduce_out.data(), num_segments, segment_size, ::cuda::std::plus<>{}, 0, stream);
      device_segmented_reduce_sum_two_phase(d_in.data(), d_sum_out.data(), num_segments, segment_size, stream);
      device_segmented_reduce_min_two_phase(d_in.data(), d_min_out.data(), num_segments, segment_size, stream);
      device_segmented_reduce_max_two_phase(d_in.data(), d_max_out.data(), num_segments, segment_size, stream);
      device_segmented_reduce_argmin_two_phase(d_in.data(), d_argmin_out.data(), num_segments, segment_size, stream);
      device_segmented_reduce_argmax_two_phase(d_in.data(), d_argmax_out.data(), num_segments, segment_size, stream);
    }

    check_output(default_stream, d_reduce_out, {21, 8});
    check_output(default_stream, d_sum_out, {21, 8});
    check_output(default_stream, d_min_out, {6, 0});
    check_output(default_stream, d_max_out, {8, 5});
    check_output(default_stream, d_argmin_out, {{1, 6}, {2, 0}});
    check_output(default_stream, d_argmax_out, {{0, 8}, {0, 5}});
  }
}

// Before the environment parameter, the two-phase overloads took `cudaStream_t stream = nullptr`, so callers passing
// nullptr, a literal 0 or a null cudaStream_t for the stream exist. They must keep compiling and keep running on the
// default stream.
CUB_TEST_CASE("Device segmented reduce two-phase overloads accept legacy null stream arguments",
              "[segmented_reduce][device]",
              CUB_SMALL)
{
  SECTION("nullptr")
  {
    check_two_phase_overloads_with_legacy_stream(nullptr);
  }

  SECTION("literal 0")
  {
    check_two_phase_overloads_with_legacy_stream(0);
  }

  SECTION("null cudaStream_t")
  {
    check_two_phase_overloads_with_legacy_stream(cudaStream_t{});
  }
}

#endif // TEST_LAUNCH != 2

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test SegmentedReducePolicy properties", "[segmented_reduce][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::SegmentedReducePolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::SegmentedReducePolicy>);

  STATIC_REQUIRE(::cuda::std::semiregular<cub::SegmentedReduceWarpReducePolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::SegmentedReduceWarpReducePolicy>);

  // aggregate init
  constexpr auto p1_large  = cub::ReducePassPolicy{256, 16, 4, cub::BLOCK_REDUCE_WARP_REDUCTIONS, cub::LOAD_LDG};
  constexpr auto p1_medium = cub::SegmentedReduceWarpReducePolicy{256, 32, 16, 4, cub::LOAD_LDG};
  constexpr auto p1_small  = cub::SegmentedReduceWarpReducePolicy{256, 1, 16, 4, cub::LOAD_LDG};
  constexpr auto p1        = cub::SegmentedReducePolicy{p1_large, p1_medium, p1_small};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2_large = cub::ReducePassPolicy{
    .threads_per_block = 256,
    .items_per_thread  = 16,
    .vec_size          = 4,
    .reduce_algorithm  = cub::BLOCK_REDUCE_WARP_REDUCTIONS,
    .load_modifier     = cub::LOAD_LDG};
  constexpr auto p2_medium = cub::SegmentedReduceWarpReducePolicy{
    .threads_per_block = 256,
    .threads_per_warp  = 32,
    .items_per_thread  = 16,
    .vec_size          = 4,
    .load_modifier     = cub::LOAD_LDG};
  constexpr auto p2_small = cub::SegmentedReduceWarpReducePolicy{
    .threads_per_block = 256,
    .threads_per_warp  = 1,
    .items_per_thread  = 16,
    .vec_size          = 4,
    .load_modifier     = cub::LOAD_LDG};
  constexpr auto p2 =
    cub::SegmentedReducePolicy{.large_reduce = p2_large, .medium_reduce = p2_medium, .small_reduce = p2_small};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2_large  = p1_large;
  constexpr auto p2_medium = p1_medium;
  constexpr auto p2_small  = p1_small;
  constexpr auto p2        = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1_large == p2_large);
  STATIC_REQUIRE_FALSE(p1_large != p2_large);

  STATIC_REQUIRE(p1_medium == p2_medium);
  STATIC_REQUIRE_FALSE(p1_medium != p2_medium);

  STATIC_REQUIRE(p1_small == p2_small);
  STATIC_REQUIRE_FALSE(p1_small != p2_small);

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
  REQUIRE(to_string(p1_large)
          == "ReducePassPolicy { .threads_per_block = 256, .items_per_thread = 16, .vec_size = 4"
             ", .reduce_algorithm = BLOCK_REDUCE_WARP_REDUCTIONS, .load_modifier = LOAD_LDG }");
  REQUIRE(to_string(p1_medium)
          == "SegmentedReduceWarpReducePolicy { .threads_per_block = 256, .threads_per_warp = 32"
             ", .items_per_thread = 16, .vec_size = 4, .load_modifier = LOAD_LDG }");
  REQUIRE(to_string(p1_small)
          == "SegmentedReduceWarpReducePolicy { .threads_per_block = 256, .threads_per_warp = 1"
             ", .items_per_thread = 16, .vec_size = 4, .load_modifier = LOAD_LDG }");
  REQUIRE(
    to_string(p1)
    == "SegmentedReducePolicy { .large_reduce = ReducePassPolicy { .threads_per_block = 256"
       ", .items_per_thread = 16, .vec_size = 4"
       ", .reduce_algorithm = BLOCK_REDUCE_WARP_REDUCTIONS, .load_modifier = LOAD_LDG }"
       ", .medium_reduce = SegmentedReduceWarpReducePolicy { .threads_per_block = 256"
       ", .threads_per_warp = 32, .items_per_thread = 16, .vec_size = 4, .load_modifier = LOAD_LDG }"
       ", .small_reduce = SegmentedReduceWarpReducePolicy { .threads_per_block = 256"
       ", .threads_per_warp = 1, .items_per_thread = 16, .vec_size = 4, .load_modifier = LOAD_LDG } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
