// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// TODO(bgruber): drop this test with CCCL 4.0 when we drop the three way partition dispatcher

#define CCCL_IGNORE_DEPRECATED_API

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_three_way_partition.cuh>
#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/dispatch/dispatch_three_way_partition.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>

#include <array>
#include <cstddef>

#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

using namespace cub;

// TODO(bgruber): drop this test with CCCL 4.0 when we drop the three way partition dispatcher after publishing the
// tuning API

template <class InputT, class OffsetT>
struct my_policy_hub
{
  // from Policy500 of the CUB three-way partition tunings
  struct MaxPolicy : cub::detail::chained_policy<500, MaxPolicy, MaxPolicy>
  {
    using ThreeWayPartitionPolicy =
      AgentThreeWayPartitionPolicy<256,
                                   Nominal4BItemsToItems<InputT>(9),
                                   BLOCK_LOAD_DIRECT,
                                   LOAD_DEFAULT,
                                   BLOCK_SCAN_WARP_SCANS,
                                   cub::detail::fixed_delay_constructor_t<350, 450>>;
  };
};

struct less_than_zero_t
{
  __host__ __device__ bool operator()(int value) const
  {
    return value < 0;
  }
};

struct equal_zero_t
{
  __host__ __device__ bool operator()(int value) const
  {
    return value == 0;
  }
};

CUB_TEST("DispatchThreeWayPartitionIf::Dispatch: custom policy hub", "[partition][device]", CUB_SMALL)
{
  using value_t  = int;
  using offset_t = int;

  const auto stream   = c2h::make_current_device_stream();
  const auto d_in     = c2h::make_device_buffer<value_t>(stream, {3, -1, 0, 2, -2, 5, 0, 4});
  auto d_first        = c2h::make_device_buffer<value_t>(stream, d_in.size(), cuda::no_init);
  auto d_second       = c2h::make_device_buffer<value_t>(stream, d_in.size(), cuda::no_init);
  auto d_unselected   = c2h::make_device_buffer<value_t>(stream, d_in.size(), cuda::no_init);
  auto d_num_selected = c2h::make_device_buffer<offset_t>(stream, 2, offset_t{-1});

  using policy_hub_t = my_policy_hub<value_t, offset_t>;
  using dispatch_t   = DispatchThreeWayPartitionIf<
    const value_t*,
    value_t*,
    value_t*,
    value_t*,
    offset_t*,
    less_than_zero_t,
    equal_zero_t,
    offset_t,
    policy_hub_t>;

  std::size_t temp_size = 0;
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      nullptr,
      temp_size,
      d_in.data(),
      d_first.data(),
      d_second.data(),
      d_unselected.data(),
      d_num_selected.data(),
      less_than_zero_t{},
      equal_zero_t{},
      static_cast<offset_t>(d_in.size()),
      stream.get()));
  auto temp_storage = c2h::make_device_buffer<unsigned char>(stream, temp_size, cuda::no_init);
  REQUIRE(
    cudaSuccess
    == dispatch_t::Dispatch(
      temp_storage.data(),
      temp_size,
      d_in.data(),
      d_first.data(),
      d_second.data(),
      d_unselected.data(),
      d_num_selected.data(),
      less_than_zero_t{},
      equal_zero_t{},
      static_cast<offset_t>(d_in.size()),
      stream.get()));

  std::array<offset_t, 2> counts{};
  c2h::copy_to_host(stream, d_num_selected, counts);

  const std::array<value_t, 2> expected_first{-1, -2};
  const std::array<value_t, 2> expected_second{0, 0};
  const std::array<value_t, 4> expected_unselected{3, 2, 5, 4};
  REQUIRE(counts[0] == static_cast<offset_t>(expected_first.size()));
  REQUIRE(counts[1] == static_cast<offset_t>(expected_second.size()));

  std::array<value_t, 2> first{};
  std::array<value_t, 2> second{};
  std::array<value_t, 4> unselected{};
  c2h::copy_to_host(stream, d_first.first(first.size()), first);
  c2h::copy_to_host(stream, d_second.first(second.size()), second);
  c2h::copy_to_host(stream, d_unselected.first(unselected.size()), unselected);
  REQUIRE(first == expected_first);
  REQUIRE(second == expected_second);
  REQUIRE(unselected == expected_unselected);
}
