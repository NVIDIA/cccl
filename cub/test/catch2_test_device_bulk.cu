// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_for.cuh>
#include <cub/device/dispatch/tuning/tuning_for.cuh>

#include <thrust/count.h>

#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#if TEST_LAUNCH == 0
#  include <cuda/std/execution>
#endif
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstdint>

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceFor::Bulk, device_bulk);

using offset_type = c2h::type_list<std::int32_t, std::uint32_t, std::uint64_t, std::int64_t>;

template <class T>
struct incrementer_t
{
  int* d_counts;

  template <class OffsetT>
  __device__ void operator()(OffsetT i)
  {
    static_assert(cuda::std::is_same_v<T, OffsetT>, "T and OffsetT must be the same type");
    atomicAdd(d_counts + i, 1); // Check if `i` was served more than once
  }
};

CUB_TEST("Device bulk works", "[bulk][device]", CUB_SMALL, offset_type)
{
  const auto stream = c2h::make_current_device_stream();

  using offset_t = c2h::get<0, TestType>;

  constexpr int max_items = 5000000;
  constexpr int min_items = 1;

  const auto num_items = static_cast<offset_t>(GENERATE_COPY(
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    })));

  auto counts = c2h::make_device_buffer<int>(stream, num_items, 0);

  device_bulk(num_items, incrementer_t<offset_t>{counts.data()}, stream);

  const auto num_of_once_marked_items =
    static_cast<offset_t>(thrust::count(c2h::device_policy.on(stream.get()), counts.begin(), counts.end(), 1));

  REQUIRE(num_of_once_marked_items == num_items);
}

// Counts how often each index is visited and checks that no index outside [0, num_items) is passed to op
struct bounds_checking_incrementer_t
{
  int* d_counts;
  long long num_items;

  template <class IndexT>
  __device__ void operator()(IndexT i)
  {
    const auto idx = static_cast<long long>(i);
    REQUIRE_DEVICE(idx >= 0);
    REQUIRE_DEVICE(idx < num_items);
    atomicAdd(d_counts + idx, 1);
  }
};

// Tile size of 65536 exceeds the range of all narrow integer types
struct large_tile_policy_selector
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::ForPolicy
  {
    return {1024, 64};
  }
};

using narrow_offset_type = c2h::type_list<std::int8_t, std::uint8_t, std::int16_t, std::uint16_t>;

template <class OffsetT, class LaunchT>
void check_narrow_bulk(OffsetT num_items, LaunchT launch)
{
  const auto stream = c2h::make_current_device_stream();
  auto counts       = c2h::make_device_buffer<int>(stream, num_items, 0);
  const bounds_checking_incrementer_t op{counts.data(), static_cast<long long>(num_items)};

  launch(num_items, op, cuda::stream_ref{stream});

  const auto num_of_once_marked_items =
    thrust::count(c2h::device_policy.on(stream.get()), counts.begin(), counts.end(), 1);
  REQUIRE(num_of_once_marked_items == static_cast<decltype(num_of_once_marked_items)>(num_items));
}

CUB_TEST("Device bulk works with narrow shape types", "[bulk][device]", CUB_SMALL, narrow_offset_type)
{
  using offset_t = c2h::get<0, TestType>;

  const auto num_items = GENERATE(offset_t{1}, offset_t{100}, cuda::std::numeric_limits<offset_t>::max());

  check_narrow_bulk(num_items, [](offset_t n, bounds_checking_incrementer_t op, cuda::stream_ref stream) {
    device_bulk(n, op, stream);
  });
}

#if TEST_LAUNCH == 0
CUB_TEST("Device bulk works with narrow shape types and tiles exceeding their range",
         "[bulk][device]",
         CUB_SMALL,
         narrow_offset_type)
{
  using offset_t = c2h::get<0, TestType>;

  const auto num_items = GENERATE(offset_t{1}, offset_t{100}, cuda::std::numeric_limits<offset_t>::max());

  check_narrow_bulk(num_items, [](offset_t n, bounds_checking_incrementer_t op, cuda::stream_ref stream) {
    REQUIRE(cudaSuccess
            == cub::DeviceFor::Bulk(
              n, op, cuda::std::execution::env{stream, cuda::execution::tune(large_tile_policy_selector{})}));
  });
}
#endif // TEST_LAUNCH == 0
