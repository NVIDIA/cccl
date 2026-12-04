// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_scan.cuh>
#include <cub/device/dispatch/tuning/tuning_scan.cuh>
#include <cub/util_device.cuh>

#include <thrust/copy.h>
#include <thrust/device_vector.h>

#include <cuda/devices>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

#include <cstddef>
#include <cstdint>
#include <numeric>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_device_scan.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/test_util_vec.h>

// %PARAM% TEST_LAUNCH lid 0

DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveScan, device_inclusive_scan);

// We cover types of various sizes smaller than 16 byte
using value_types = c2h::type_list<uint8_t, uint16_t, uint32_t, uint64_t>;

CUB_TEST("Device scan works with all device interfaces", "[scan][device]", CUB_SMALL, value_types)
{
  using input_t  = c2h::get<0, TestType>;
  using output_t = input_t;
  using offset_t = cuda::std::int32_t;
  using op_t     = cuda::std::plus<>;

  constexpr offset_t max_offset    = 64;
  constexpr offset_t max_num_items = 8192;

  const auto offset    = GENERATE_COPY(values({0, 1, 3, 4, 7, 8, 11, 12, 16}), take(3, random(0, max_offset)));
  const auto num_items = GENERATE_COPY(values({0, 1, max_num_items}), take(64, random(2, max_num_items - 1)));

  CAPTURE(num_items, offset);

  // Generate input data
  c2h::device_vector<input_t> in_items(num_items + offset + 1, thrust::no_init);
  c2h::gen(C2H_SEED(1), in_items);
  auto d_in_it = thrust::raw_pointer_cast(in_items.data());

  // Prepare verification data
  const c2h::host_vector<input_t> host_items(in_items);
  c2h::host_vector<output_t> expected_result(num_items, thrust::no_init);

  // Compute verification data
  compute_inclusive_scan_reference(
    host_items.cbegin() + offset, host_items.cbegin() + offset + num_items, expected_result.begin(), op_t{}, 0);

  // Run test
  constexpr output_t out_sentinel_value = 123;
  c2h::device_vector<output_t> out_result(num_items + offset + 1, out_sentinel_value);
  auto d_out_it = thrust::raw_pointer_cast(out_result.data());
  device_inclusive_scan(unwrap_it(d_in_it + offset), unwrap_it(d_out_it + offset), op_t{}, num_items);

  c2h::host_vector<output_t> out_result_vec(num_items);
  thrust::copy_n(out_result.begin() + offset, num_items, out_result_vec.begin());

  REQUIRE_THAT_QUIET(out_result_vec, Equals(expected_result));

  const output_t out_sentinel = out_result[offset + num_items]; // NOLINT(bugprone-misplaced-widening-cast)
  REQUIRE(out_sentinel == out_sentinel_value);
}

CUB_TEST("Lookahead scan reuses temporary storage across tile-state word boundaries", "[scan][device]", CUB_SMALL)
{
  using value_t    = uint4;
  using op_t       = cuda::std::plus<value_t>;
  using selector_t = cub::detail::scan::policy_selector_from_types<value_t*, value_t*, value_t, int, op_t>;

  cuda::compute_capability cc{};
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  const auto policy = selector_t{}(cc);
  if (policy.algorithm != cub::ScanAlgorithm::lookahead)
  {
    SKIP("The active scan policy uses lookback.");
  }

  const int num_tiles = GENERATE(31, 32, 33, 65);
  const int tile_size = policy.lookahead.tile_size();
  const int num_items = ((num_tiles - 1) * tile_size) + 1;
  CAPTURE(num_tiles, tile_size);

  c2h::device_vector<value_t> data(num_items, thrust::no_init);
  auto* d_data = thrust::raw_pointer_cast(data.data());
  std::size_t temp_bytes{};
  REQUIRE(cub::DeviceScan::InclusiveScan(nullptr, temp_bytes, d_data, d_data, op_t{}, num_items) == cudaSuccess);
  c2h::device_vector<std::uint8_t> temp(temp_bytes, thrust::no_init);

  for (int run = 0; run < 2; ++run)
  {
    CAPTURE(run);
    c2h::host_vector<value_t> input(num_items, value_t{});
    for (int tile = 0; tile < num_tiles; ++tile)
    {
      // Give each tile a different multiword aggregate on each launch.
      const auto x            = static_cast<unsigned int>(tile + run + 1);
      input[tile * tile_size] = value_t{x, x + 1, x + 2, x + 3};
    }
    thrust::copy(input.begin(), input.end(), data.begin());
    REQUIRE(cub::DeviceScan::InclusiveScan(
              thrust::raw_pointer_cast(temp.data()), temp_bytes, d_data, d_data, op_t{}, num_items)
            == cudaSuccess);
    std::inclusive_scan(input.begin(), input.end(), input.begin(), op_t{});
    REQUIRE_THAT_QUIET(input, Equals(data));
  }
}
