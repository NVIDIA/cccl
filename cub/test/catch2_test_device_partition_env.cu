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

#include <thrust/device_vector.h>
#include <thrust/memory.h> // IWYU pragma: keep

#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/iterator>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_device_select_common.cuh"
#include "catch2_test_launch_helper.h"
#include <c2h/catch2_test_helper.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DevicePartition::If, device_partition_if);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DevicePartition::Flagged, device_partition_flagged);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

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

#if TEST_LAUNCH == 0

CUB_TEST_CASE("Device partition works with default environment", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto d_in                   = c2h::device_vector<value_t>{1, 2, 3, 4, 5, 6, 7, 8};
  auto d_out                  = c2h::device_vector<value_t>(num_items);
  auto d_num_selected         = c2h::device_vector<int>(1);

  const less_than_t<value_t> select_op{5};

  // launch wrapper always assumes the last argument is the environment
  REQUIRE(
    cudaSuccess == cub::DevicePartition::If(d_in.begin(), d_out.begin(), d_num_selected.begin(), num_items, select_op));

  const c2h::device_vector<value_t> expected_output{1, 2, 3, 4, 8, 7, 6, 5};
  const c2h::device_vector<int> expected_num_selected{4};

  REQUIRE(d_num_selected == expected_num_selected);
  REQUIRE(d_out == expected_output);
}

CUB_TEST_CASE("Device partition flagged works with default environment", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto d_in                   = c2h::device_vector<value_t>{1, 2, 3, 4, 5, 6, 7, 8};
  auto d_flags                = c2h::device_vector<char>{1, 0, 0, 1, 0, 1, 1, 0};
  auto d_out                  = c2h::device_vector<value_t>(num_items);
  auto d_num_selected         = c2h::device_vector<int>(1);

  // launch wrapper always assumes the last argument is the environment
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::Flagged(d_in.begin(), d_flags.begin(), d_out.begin(), d_num_selected.begin(), num_items));

  const c2h::device_vector<value_t> expected_output{1, 4, 6, 7, 8, 5, 3, 2};
  const c2h::device_vector<int> expected_num_selected{4};

  REQUIRE(d_num_selected == expected_num_selected);
  REQUIRE(d_out == expected_output);
}

CUB_TEST_CASE("Device partition three-way works with default environment", "[partition][device]", CUB_SMALL)
{
  auto d_in             = c2h::device_vector<int>{0, 2, 3, 9, 5, 2, 81, 8};
  auto d_small_out      = c2h::device_vector<int>(8);
  auto d_large_out      = c2h::device_vector<int>(8);
  auto d_unselected_out = c2h::device_vector<int>(8);
  auto d_num_selected   = c2h::device_vector<int>(2);

  const less_than_t<int> small_selector{7};
  const greater_than_t<int> large_selector{50};

  const auto error = cub::DevicePartition::If(
    d_in.begin(),
    d_small_out.begin(),
    d_large_out.begin(),
    d_unselected_out.begin(),
    d_num_selected.begin(),
    static_cast<int>(d_in.size()),
    small_selector,
    large_selector);
  REQUIRE(error == cudaSuccess);

  REQUIRE(d_num_selected[0] == 5);
  REQUIRE(d_num_selected[1] == 1);
  d_small_out.resize(d_num_selected[0]);
  d_large_out.resize(d_num_selected[1]);
  const c2h::device_vector<int> expected_small{0, 2, 3, 5, 2};
  const c2h::device_vector<int> expected_large{81};
  REQUIRE(d_small_out == expected_small);
  REQUIRE(d_large_out == expected_large);
}

#endif

CUB_TEST("Device partition uses environment", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  auto d_in                   = c2h::device_vector<value_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  auto d_out                  = c2h::device_vector<value_t>(num_items);
  auto d_num_selected         = c2h::device_vector<int>(1);

  const less_than_t<value_t> select_op{6};

  size_t expected_bytes_allocated{};
  // calculate expected_bytes_allocated - call CUB API directly, not through wrapper
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::If(
      nullptr, expected_bytes_allocated, d_in.begin(), d_out.begin(), d_num_selected.begin(), num_items, select_op));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)}; // temp storage size

  device_partition_if(d_in.begin(), d_out.begin(), d_num_selected.begin(), num_items, select_op, env);

  // Items < 6: {1, 2, 3, 4, 5} at front, items >= 6: {6, 7, 8, 9, 10} at back in reverse order
  const c2h::device_vector<value_t> expected_output{1, 2, 3, 4, 5, 10, 9, 8, 7, 6};
  const c2h::device_vector<int> expected_num_selected{5};

  REQUIRE(d_num_selected == expected_num_selected);
  REQUIRE(d_out == expected_output);
}

CUB_TEST("Device partition flagged uses environment", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  auto d_in                   = c2h::device_vector<value_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  auto d_flags                = c2h::device_vector<char>{1, 0, 1, 0, 1, 0, 1, 0, 1, 0};
  auto d_out                  = c2h::device_vector<value_t>(num_items);
  auto d_num_selected         = c2h::device_vector<int>(1);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::Flagged(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_flags.begin(),
      d_out.begin(),
      d_num_selected.begin(),
      num_items));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)}; // temp storage size

  device_partition_flagged(d_in.begin(), d_flags.begin(), d_out.begin(), d_num_selected.begin(), num_items, env);

  // Flagged: {1, 3, 5, 7, 9} at front, unflagged: {2, 4, 6, 8, 10} at back in reverse order
  const c2h::device_vector<value_t> expected_output{1, 3, 5, 7, 9, 10, 8, 6, 4, 2};
  const c2h::device_vector<int> expected_num_selected{5};

  REQUIRE(d_num_selected == expected_num_selected);
  REQUIRE(d_out == expected_output);
}

CUB_TEST("Device partition three-way uses environment", "[partition][device]", CUB_SMALL)
{
  auto d_in             = c2h::device_vector<int>{0, 2, 3, 9, 5, 2, 81, 8};
  auto d_small_out      = c2h::device_vector<int>(8);
  auto d_large_out      = c2h::device_vector<int>(8);
  auto d_unselected_out = c2h::device_vector<int>(8);
  auto d_num_selected   = c2h::device_vector<int>(2);

  const less_than_t<int> small_selector{7};
  const greater_than_t<int> large_selector{50};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::If(
      nullptr,
      expected_bytes_allocated,
      d_in.begin(),
      d_small_out.begin(),
      d_large_out.begin(),
      d_unselected_out.begin(),
      d_num_selected.begin(),
      static_cast<int>(d_in.size()),
      small_selector,
      large_selector));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  device_partition_if(
    d_in.begin(),
    d_small_out.begin(),
    d_large_out.begin(),
    d_unselected_out.begin(),
    d_num_selected.begin(),
    static_cast<int>(d_in.size()),
    small_selector,
    large_selector,
    env);

  REQUIRE(d_num_selected[0] == 5);
  REQUIRE(d_num_selected[1] == 1);
  d_small_out.resize(d_num_selected[0]);
  d_large_out.resize(d_num_selected[1]);
  const c2h::device_vector<int> expected_small{0, 2, 3, 5, 2};
  const c2h::device_vector<int> expected_large{81};
  REQUIRE(d_small_out == expected_small);
  REQUIRE(d_large_out == expected_large);
}

CUB_TEST_CASE("Device partition uses custom stream", "[partition][device]", CUB_SMALL)
{
  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto d_in                   = c2h::device_vector<value_t>{1, 2, 3, 4, 5, 6, 7, 8};
  auto d_out                  = c2h::device_vector<value_t>(num_items);
  auto d_num_selected         = c2h::device_vector<int>(1);

  const less_than_t<value_t> select_op{5};

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::If(
      nullptr, expected_bytes_allocated, d_in.begin(), d_out.begin(), d_num_selected.begin(), num_items, select_op));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  device_partition_if(d_in.begin(), d_out.begin(), d_num_selected.begin(), num_items, select_op, env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<value_t> expected_output{1, 2, 3, 4, 8, 7, 6, 5};
  const c2h::device_vector<int> expected_num_selected{4};

  REQUIRE(d_num_selected == expected_num_selected);
  REQUIRE(d_out == expected_output);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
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
  auto d_in                                = c2h::device_vector<int>{1, 2, 3, 4, 5, 6, 7, 8};
  auto d_out                               = c2h::device_vector<int>(8);
  auto d_num_selected                      = c2h::device_vector<unsigned int>(1);
  auto d_block_size                        = c2h::device_vector<unsigned int>(1);

  const block_size_extracting_op<less_than_5_t> select_op{thrust::raw_pointer_cast(d_block_size.data())};

  const auto env = cuda::execution::tune(partition_policy_selector<target_block_size>{});

  device_partition_if(d_in.begin(), d_out.begin(), d_num_selected.begin(), 8, select_op, env);
  REQUIRE(d_num_selected[0] == 4);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DevicePartition::Flagged can be tuned", "[partition][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto d_in                                = c2h::device_vector<int>{1, 2, 3, 4, 5, 6, 7, 8};
  auto d_out                               = c2h::device_vector<int>(8);
  auto d_num_selected                      = c2h::device_vector<unsigned int>(1);
  auto d_block_size                        = c2h::device_vector<unsigned int>(1);

  const block_size_extracting_constant_iterator flags_begin(1, thrust::raw_pointer_cast(d_block_size.data()));

  const auto env = cuda::execution::tune(partition_policy_selector<target_block_size>{});

  device_partition_flagged(d_in.begin(), flags_begin, d_out.begin(), d_num_selected.begin(), 8, env);
  REQUIRE(d_num_selected[0] == 8);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST_CASE("DevicePartition::If tuning can be modified", "[partition][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  auto d_in                                = c2h::device_vector<int>{1, 2, 3, 4, 5, 6, 7, 8};
  auto d_out                               = c2h::device_vector<int>(8, thrust::no_init);
  auto d_num_selected                      = c2h::device_vector<unsigned int>(1, thrust::no_init);
  auto d_block_size                        = c2h::device_vector<unsigned int>(1);

  const block_size_extracting_op<less_than_5_t> select_op{thrust::raw_pointer_cast(d_block_size.data())};

  const auto env = cuda::execution::tune(partition_policy_transformer<target_block_size>{});

  {
    device_partition_if(d_in.begin(), d_out.begin(), d_num_selected.begin(), 8, select_op, stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  device_partition_if(d_in.begin(), d_out.begin(), d_num_selected.begin(), 8, select_op, env);
  REQUIRE(d_num_selected[0] == 4);
  REQUIRE(d_block_size[0] == target_block_size);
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
  auto d_in                                = c2h::device_vector<int>{0, 2, 3, 9, 5, 2, 81, 8};
  auto d_small_out                         = c2h::device_vector<int>(8);
  auto d_large_out                         = c2h::device_vector<int>(8);
  auto d_unselected_out                    = c2h::device_vector<int>(8);
  auto d_num_selected                      = c2h::device_vector<int>(2);
  auto d_block_size                        = c2h::device_vector<unsigned int>(1);

  const block_size_extracting_op<less_than_7_t> small_selector{thrust::raw_pointer_cast(d_block_size.data())};
  const greater_than_t<int> large_selector{50};

  const auto env = cuda::execution::tune(three_way_partition_policy_selector<target_block_size>{});

  device_partition_if(
    d_in.begin(),
    d_small_out.begin(),
    d_large_out.begin(),
    d_unselected_out.begin(),
    d_num_selected.begin(),
    static_cast<int>(d_in.size()),
    small_selector,
    large_selector,
    env);
  REQUIRE(d_num_selected[0] == 5);
  REQUIRE(d_num_selected[1] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST_CASE("DevicePartition::If three-way tuning can be modified", "[partition][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  auto d_in                                = c2h::device_vector<int>{0, 2, 3, 9, 5, 2, 81, 8};
  auto d_small_out                         = c2h::device_vector<int>(8);
  auto d_large_out                         = c2h::device_vector<int>(8);
  auto d_unselected_out                    = c2h::device_vector<int>(8);
  auto d_num_selected                      = c2h::device_vector<int>(2, thrust::no_init);
  auto d_block_size                        = c2h::device_vector<unsigned int>(1);

  const block_size_extracting_op<less_than_7_t> small_selector{thrust::raw_pointer_cast(d_block_size.data())};
  const greater_than_t<int> large_selector{50};

  const auto env = cuda::execution::tune(three_way_partition_policy_transformer<target_block_size>{});

  {
    device_partition_if(
      d_in.begin(),
      d_small_out.begin(),
      d_large_out.begin(),
      d_unselected_out.begin(),
      d_num_selected.begin(),
      static_cast<int>(d_in.size()),
      small_selector,
      large_selector,
      stdexec::env<>{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  device_partition_if(
    d_in.begin(),
    d_small_out.begin(),
    d_large_out.begin(),
    d_unselected_out.begin(),
    d_num_selected.begin(),
    static_cast<int>(d_in.size()),
    small_selector,
    large_selector,
    env);
  REQUIRE(d_num_selected[0] == 5);
  REQUIRE(d_num_selected[1] == 1);
  REQUIRE(d_block_size[0] == target_block_size);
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
