// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh> // IWYU pragma: keep
#include <cub/block/block_scan.cuh> // IWYU pragma: keep
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_partition.cuh>
#include <cub/device/dispatch/tuning/common.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_select_if.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_three_way_partition.cuh> // IWYU pragma: keep
#include <cub/thread/thread_load.cuh> // IWYU pragma: keep

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/std/concepts>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <array>
#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_device_select_common.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DevicePartition::If, device_partition_if);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DevicePartition::Flagged, device_partition_flagged);

// %PARAM% TEST_LAUNCH lid 0:1:2

namespace stdexec = cuda::std::execution;

template <typename T>
struct greater_than_t
{
  T compare;

  __host__ __device__ bool operator()(const T& a) const
  {
    return a > compare;
  }
};

void check_three_way_partition_output(
  cuda::stream_ref stream,
  const cuda::device_buffer<int>& d_num_selected,
  const cuda::device_buffer<int>& d_small_out,
  const cuda::device_buffer<int>& d_large_out,
  const cuda::device_buffer<int>& d_unselected_out)
{
  std::array<int, 2> counts{};
  c2h::copy_to_host(stream, d_num_selected, counts);
  REQUIRE(counts[0] == 5);
  REQUIRE(counts[1] == 1);

  const std::array<int, 5> expected_small{0, 2, 3, 5, 2};
  const std::array<int, 2> expected_unselected{9, 8};
  std::array<int, 5> h_small_out{};
  std::array<int, 2> unselected{};
  c2h::copy_to_host(stream, d_small_out.first(h_small_out.size()), h_small_out);
  c2h::copy_to_host(stream, d_unselected_out.first(unselected.size()), unselected);
  REQUIRE(h_small_out == expected_small);
  REQUIRE(c2h::read_single(stream, d_large_out.first(1)) == 81);
  REQUIRE(unselected == expected_unselected);
}

#if TEST_LAUNCH == 0

CUB_TEST_CASE("Device partition works with default environment", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto stream           = c2h::default_stream_ref();
  const auto device           = c2h::current_device();
  const auto d_in             = c2h::make_device_buffer<value_t>(stream, device, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_out                  = c2h::make_device_buffer<value_t>(stream, device, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<int>(stream, device, 1, cuda::no_init);

  const less_than_t<value_t> select_op{5};

  // launch wrapper always assumes the last argument is the environment
  REQUIRE(
    cudaSuccess == cub::DevicePartition::If(d_in.data(), d_out.data(), d_num_selected.data(), num_items, select_op));

  const std::array<value_t, num_items> expected_output{1, 2, 3, 4, 8, 7, 6, 5};
  REQUIRE(c2h::read_single(stream, d_num_selected) == 4);
  REQUIRE_THAT(d_out, c2h::Equals(stream, expected_output));
}

CUB_TEST_CASE("Device partition flagged works with default environment", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto stream           = c2h::default_stream_ref();
  const auto device           = c2h::current_device();
  const auto d_in             = c2h::make_device_buffer<value_t>(stream, device, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto d_flags          = c2h::make_device_buffer<char>(stream, device, {1, 0, 0, 1, 0, 1, 1, 0});
  auto d_out                  = c2h::make_device_buffer<value_t>(stream, device, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<int>(stream, device, 1, cuda::no_init);

  // launch wrapper always assumes the last argument is the environment
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::Flagged(d_in.data(), d_flags.data(), d_out.data(), d_num_selected.data(), num_items));

  const std::array<value_t, num_items> expected_output{1, 4, 6, 7, 8, 5, 3, 2};
  REQUIRE(c2h::read_single(stream, d_num_selected) == 4);
  REQUIRE_THAT(d_out, c2h::Equals(stream, expected_output));
}

CUB_TEST_CASE("Device partition three-way works with default environment", "[partition][device]", CUB_SMALL)
{
  const auto stream     = c2h::default_stream_ref();
  const auto device     = c2h::current_device();
  const auto d_in       = c2h::make_device_buffer<int>(stream, device, {0, 2, 3, 9, 5, 2, 81, 8});
  auto d_small_out      = c2h::make_device_buffer<int>(stream, device, d_in.size(), cuda::no_init);
  auto d_large_out      = c2h::make_device_buffer<int>(stream, device, d_in.size(), cuda::no_init);
  auto d_unselected_out = c2h::make_device_buffer<int>(stream, device, d_in.size(), cuda::no_init);
  auto d_num_selected   = c2h::make_device_buffer<int>(stream, device, 2, cuda::no_init);

  const less_than_t<int> small_selector{7};
  const greater_than_t<int> large_selector{50};

  auto error = cub::DevicePartition::If(
    d_in.data(),
    d_small_out.data(),
    d_large_out.data(),
    d_unselected_out.data(),
    d_num_selected.data(),
    static_cast<int>(d_in.size()),
    small_selector,
    large_selector);
  REQUIRE(error == cudaSuccess);

  check_three_way_partition_output(stream, d_num_selected, d_small_out, d_large_out, d_unselected_out);
}

#endif

CUB_TEST("Device partition uses environment", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  const auto stream           = c2h::make_current_device_stream();
  const auto d_in             = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  auto d_out                  = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  const less_than_t<value_t> select_op{6};

  size_t expected_bytes_allocated{};
  // calculate expected_bytes_allocated - call CUB API directly, not through wrapper
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::If(
      nullptr, expected_bytes_allocated, d_in.data(), d_out.data(), d_num_selected.data(), num_items, select_op, stream));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_partition_if(d_in.data(), d_out.data(), d_num_selected.data(), num_items, select_op, env);

  // Items < 6: {1, 2, 3, 4, 5} at front, items >= 6: {6, 7, 8, 9, 10} at back in reverse order
  const std::array<value_t, num_items> expected_output{1, 2, 3, 4, 5, 10, 9, 8, 7, 6};
  REQUIRE(c2h::read_single(stream, d_num_selected) == 5);
  REQUIRE_THAT(d_out, c2h::Equals(stream, expected_output));
}

CUB_TEST("Device partition flagged uses environment", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  const auto stream           = c2h::make_current_device_stream();
  const auto d_in             = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  const auto d_flags          = c2h::make_device_buffer<char>(stream, {1, 0, 1, 0, 1, 0, 1, 0, 1, 0});
  auto d_out                  = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::Flagged(
      nullptr,
      expected_bytes_allocated,
      d_in.data(),
      d_flags.data(),
      d_out.data(),
      d_num_selected.data(),
      num_items,
      stream));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_partition_flagged(d_in.data(), d_flags.data(), d_out.data(), d_num_selected.data(), num_items, env);

  // Flagged: {1, 3, 5, 7, 9} at front, unflagged: {2, 4, 6, 8, 10} at back in reverse order
  const std::array<value_t, num_items> expected_output{1, 3, 5, 7, 9, 10, 8, 6, 4, 2};
  REQUIRE(c2h::read_single(stream, d_num_selected) == 5);
  REQUIRE_THAT(d_out, c2h::Equals(stream, expected_output));
}

CUB_TEST("Device partition three-way uses environment", "[partition][device]", CUB_SMALL)
{
  const auto stream     = c2h::make_current_device_stream();
  const auto d_in       = c2h::make_device_buffer<int>(stream, {0, 2, 3, 9, 5, 2, 81, 8});
  auto d_small_out      = c2h::make_device_buffer<int>(stream, d_in.size(), cuda::no_init);
  auto d_large_out      = c2h::make_device_buffer<int>(stream, d_in.size(), cuda::no_init);
  auto d_unselected_out = c2h::make_device_buffer<int>(stream, d_in.size(), cuda::no_init);
  auto d_num_selected   = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);

  const less_than_t<int> small_selector{7};
  const greater_than_t<int> large_selector{50};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::If(
      nullptr,
      expected_bytes_allocated,
      d_in.data(),
      d_small_out.data(),
      d_large_out.data(),
      d_unselected_out.data(),
      d_num_selected.data(),
      static_cast<int>(d_in.size()),
      small_selector,
      large_selector,
      stream));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_partition_if(
    d_in.data(),
    d_small_out.data(),
    d_large_out.data(),
    d_unselected_out.data(),
    d_num_selected.data(),
    static_cast<int>(d_in.size()),
    small_selector,
    large_selector,
    env);

  check_three_way_partition_output(stream, d_num_selected, d_small_out, d_large_out, d_unselected_out);
}

CUB_TEST_CASE("Device partition uses custom stream", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto stream           = c2h::make_current_device_stream();
  const auto d_in             = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_out                  = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto d_num_selected         = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  const less_than_t<value_t> select_op{5};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::If(
      nullptr, expected_bytes_allocated, d_in.data(), d_out.data(), d_num_selected.data(), num_items, select_op, stream));

  auto env = stdexec::env{cuda::stream_ref{stream}, expected_allocation_size(expected_bytes_allocated)};

  device_partition_if(d_in.data(), d_out.data(), d_num_selected.data(), num_items, select_op, env);

  const std::array<value_t, num_items> expected_output{1, 2, 3, 4, 8, 7, 6, 5};
  REQUIRE(c2h::read_single(stream, d_num_selected) == 4);
  REQUIRE_THAT(d_out, c2h::Equals(stream, expected_output));
}

#if TEST_LAUNCH != 1

struct less_than_5_t
{
  __host__ __device__ bool operator()(int val) const
  {
    return val < 5;
  }
};

template <unsigned int BlockThreads>
struct partition_policy_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::PartitionPolicy
  {
    return {cub::PartitionAlgorithm::lookback,
            {static_cast<int>(BlockThreads),
             10,
             cub::BLOCK_LOAD_DIRECT,
             cub::LOAD_DEFAULT,
             cub::BLOCK_SCAN_WARP_SCANS,
             cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450}}};
  }
};

template <unsigned int BlockThreads>
struct three_way_partition_policy_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::ThreeWayPartitionPolicy
  {
    return {cub::ThreeWayPartitionAlgorithm::lookback,
            {static_cast<int>(BlockThreads),
             10,
             cub::BLOCK_LOAD_DIRECT,
             cub::LOAD_DEFAULT,
             cub::BLOCK_SCAN_WARP_SCANS,
             cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450}}};
  }
};

template <unsigned int BlockThreads>
struct partition_policy_transformer
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::PartitionPolicy policy) const
    -> cub::PartitionPolicy
  {
    policy.lookback.threads_per_block = static_cast<int>(BlockThreads);
    return policy;
  }
};

template <unsigned int BlockThreads>
struct three_way_partition_policy_transformer
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::ThreeWayPartitionPolicy policy) const
    -> cub::ThreeWayPartitionPolicy
  {
    policy.lookback.threads_per_block = static_cast<int>(BlockThreads);
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

CUB_TEST("DevicePartition::If can be tuned", "[partition][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto stream                        = c2h::make_current_device_stream();
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_out                               = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto d_num_selected                      = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<less_than_5_t> select_op{d_block_size.data()};

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(partition_policy_selector<target_block_size>{})};

  device_partition_if(d_in.data(), d_out.data(), d_num_selected.data(), 8, select_op, env);
  REQUIRE(c2h::read_single(stream, d_num_selected) == 4);
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST("DevicePartition::Flagged can be tuned", "[partition][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto stream                        = c2h::make_current_device_stream();
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_out                               = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto d_num_selected                      = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_constant_iterator flags_begin(1, d_block_size.data());

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(partition_policy_selector<target_block_size>{})};

  device_partition_flagged(d_in.data(), flags_begin, d_out.data(), d_num_selected.data(), 8, env);
  REQUIRE(c2h::read_single(stream, d_num_selected) == 8);
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST_CASE("DevicePartition::If tuning can be modified", "[partition][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  const auto stream                        = c2h::make_current_device_stream();
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto d_out                               = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto d_num_selected                      = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<less_than_5_t> select_op{d_block_size.data()};

  auto env =
    stdexec::env{cuda::stream_ref{stream}, cuda::execution::tune(partition_policy_transformer<target_block_size>{})};

  {
    device_partition_if(d_in.data(), d_out.data(), d_num_selected.data(), 8, select_op, cuda::stream_ref{stream});
    const unsigned int default_block_size = c2h::read_single(stream, d_block_size);
    REQUIRE(default_block_size != target_block_size);
    cuda::fill_bytes(stream, d_block_size, 0);
  }

  device_partition_if(d_in.data(), d_out.data(), d_num_selected.data(), 8, select_op, env);
  REQUIRE(c2h::read_single(stream, d_num_selected) == 4);
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

struct less_than_7_t
{
  __host__ __device__ bool operator()(int val) const
  {
    return val < 7;
  }
};

CUB_TEST("DevicePartition::If three-way can be tuned", "[partition][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto stream                        = c2h::make_current_device_stream();
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {0, 2, 3, 9, 5, 2, 81, 8});
  auto d_small_out                         = c2h::make_device_buffer<int>(stream, d_in.size(), cuda::no_init);
  auto d_large_out                         = c2h::make_device_buffer<int>(stream, d_in.size(), cuda::no_init);
  auto d_unselected_out                    = c2h::make_device_buffer<int>(stream, d_in.size(), cuda::no_init);
  auto d_num_selected                      = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<less_than_7_t> small_selector{d_block_size.data()};
  const greater_than_t<int> large_selector{50};

  auto env = stdexec::env{cuda::stream_ref{stream},
                          cuda::execution::tune(three_way_partition_policy_selector<target_block_size>{})};

  device_partition_if(
    d_in.data(),
    d_small_out.data(),
    d_large_out.data(),
    d_unselected_out.data(),
    d_num_selected.data(),
    static_cast<int>(d_in.size()),
    small_selector,
    large_selector,
    env);
  std::array<int, 2> counts{};
  c2h::copy_to_host(stream, d_num_selected, counts);
  REQUIRE(counts[0] == 5);
  REQUIRE(counts[1] == 1);
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

CUB_TEST_CASE("DevicePartition::If three-way tuning can be modified", "[partition][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  const auto stream                        = c2h::make_current_device_stream();
  const auto d_in                          = c2h::make_device_buffer<int>(stream, {0, 2, 3, 9, 5, 2, 81, 8});
  auto d_small_out                         = c2h::make_device_buffer<int>(stream, d_in.size(), cuda::no_init);
  auto d_large_out                         = c2h::make_device_buffer<int>(stream, d_in.size(), cuda::no_init);
  auto d_unselected_out                    = c2h::make_device_buffer<int>(stream, d_in.size(), cuda::no_init);
  auto d_num_selected                      = c2h::make_device_buffer<int>(stream, 2, cuda::no_init);
  auto d_block_size                        = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<less_than_7_t> small_selector{d_block_size.data()};
  const greater_than_t<int> large_selector{50};

  auto env = stdexec::env{cuda::stream_ref{stream},
                          cuda::execution::tune(three_way_partition_policy_transformer<target_block_size>{})};

  {
    device_partition_if(
      d_in.data(),
      d_small_out.data(),
      d_large_out.data(),
      d_unselected_out.data(),
      d_num_selected.data(),
      static_cast<int>(d_in.size()),
      small_selector,
      large_selector,
      cuda::stream_ref{stream});
    const auto default_block_size = c2h::read_single(stream, d_block_size);
    REQUIRE(default_block_size != target_block_size);
    cuda::fill_bytes(stream, d_block_size, 0);
  }

  device_partition_if(
    d_in.data(),
    d_small_out.data(),
    d_large_out.data(),
    d_unselected_out.data(),
    d_num_selected.data(),
    static_cast<int>(d_in.size()),
    small_selector,
    large_selector,
    env);
  std::array<int, 2> counts{};
  c2h::copy_to_host(stream, d_num_selected, counts);
  REQUIRE(counts[0] == 5);
  REQUIRE(counts[1] == 1);
  REQUIRE(c2h::read_single(stream, d_block_size) == target_block_size);
}

#endif // TEST_LAUNCH != 1

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test ThreeWayPartitionPolicy properties", "[partition][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::ThreeWayPartitionPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::ThreeWayPartitionPolicy>);

  // aggregate init
  constexpr auto p1 = cub::ThreeWayPartitionPolicy{
    cub::ThreeWayPartitionAlgorithm::lookback,
    {256,
     9,
     cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
     cub::CacheLoadModifier::LOAD_DEFAULT,
     cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
     cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450}}};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::ThreeWayPartitionPolicy{
    .algorithm = cub::ThreeWayPartitionAlgorithm::lookback,
    .lookback  = cub::ThreeWayPartitionLookbackPolicy{
      .threads_per_block = 256,
      .items_per_thread  = 9,
      .load_algorithm    = cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
      .load_modifier     = cub::CacheLoadModifier::LOAD_DEFAULT,
      .scan_algorithm    = cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
      .lookback_delay    = cub::LookbackDelayPolicy{
        .kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 350, .l2_write_latency = 450}}};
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
  REQUIRE(to_string(p1)
          == "ThreeWayPartitionPolicy { .algorithm = ThreeWayPartitionAlgorithm::lookback"
             ", .lookback = ThreeWayPartitionLookbackPolicy { .threads_per_block = 256, .items_per_thread = 9"
             ", .load_algorithm = BLOCK_LOAD_DIRECT, .load_modifier = LOAD_DEFAULT"
             ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
             ", .lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
             ", .delay = 350, .l2_write_latency = 450 } } }");
}

CUB_TEST("Test PartitionPolicy properties", "[partition][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::PartitionPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::PartitionPolicy>);

  // aggregate init
  constexpr auto p1 = cub::PartitionPolicy{
    cub::PartitionAlgorithm::lookback,
    {128,
     10,
     cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
     cub::CacheLoadModifier::LOAD_DEFAULT,
     cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
     cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450}}};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::PartitionPolicy{
    .algorithm = cub::PartitionAlgorithm::lookback,
    .lookback  = cub::PartitionLookbackPolicy{
      .threads_per_block = 128,
      .items_per_thread  = 10,
      .load_algorithm    = cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
      .load_modifier     = cub::CacheLoadModifier::LOAD_DEFAULT,
      .scan_algorithm    = cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
      .lookback_delay    = cub::LookbackDelayPolicy{
        .kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 350, .l2_write_latency = 450}}};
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
  REQUIRE(to_string(p1)
          == "PartitionPolicy { .algorithm = PartitionAlgorithm::lookback"
             ", .lookback = PartitionLookbackPolicy { .threads_per_block = 128, .items_per_thread = 10"
             ", .load_algorithm = BLOCK_LOAD_DIRECT, .load_modifier = LOAD_DEFAULT"
             ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
             ", .lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
             ", .delay = 350, .l2_write_latency = 450 } } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
