// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_reduce.cuh>

#include <cuda/buffer>
#include <cuda/std/functional>

#include <cstdint>
#include <tuple>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_launch_helper.h"
#include "catch2_test_reduce_by_key.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::ReduceByKey, device_reduce_by_key);

// %PARAM% TEST_LAUNCH lid 0:1:2

using large_type_list =
  c2h::type_list<c2h::custom_type_t<c2h::equal_comparable_t, c2h::less_comparable_t, c2h::huge_data<256>::type>,
                 c2h::custom_type_t<c2h::equal_comparable_t, c2h::less_comparable_t, c2h::huge_data<512>::type>>;

CUB_TEST("Device reduce-by-key works with huge keys", "[by_key][reduce][device]", CUB_SMALL, large_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t    = typename c2h::get<0, TestType>;
  using value_t  = std::uint32_t;
  using output_t = value_t;
  using offset_t = uint32_t;
  using op_t     = cuda::std::plus<>;

  // Prepare input
  const offset_t num_items = GENERATE_COPY(take(2, random(1, 10000)));

  // Range of segment sizes to generate (a segment is a series of consecutive equal keys)
  const std::tuple<offset_t, offset_t> seg_size_range =
    GENERATE_COPY(table<offset_t, offset_t>({{1, 1}, {1, num_items}, {num_items, num_items}}));
  INFO("Test seg_size_range: [" << std::get<0>(seg_size_range) << ", " << std::get<1>(seg_size_range) << "]");

  // Generate offsets and keys, retaining host copies for the reference computation.
  const auto offsets = c2h::gen_uniform_offsets_buffers<offset_t>(
    stream, C2H_SEED(1), num_items, std::get<0>(seg_size_range), std::get<1>(seg_size_range));
  const offset_t num_segments = static_cast<offset_t>(offsets.size() - 1);
  auto keys                   = make_reduce_by_key_keys<key_t>(stream, offsets.h_items);

  // Generate input data
  auto values = c2h::gen_buffers<value_t>(stream, C2H_SEED(2), num_items);

  // Binary reduction operator
  auto reduction_op = op_t{};

  // Prepare verification data
  using accum_t        = cuda::std::__accumulator_t<op_t, value_t, output_t>;
  auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
  compute_reduce_by_key_reference(
    values.h_items.cbegin(), offsets.h_items, reduction_op, accum_t{}, expected_result.begin());
  auto expected_keys  = c2h::make_host_buffer<key_t>(stream, num_segments, cuda::no_init);
  const auto keys_end = compute_unique_keys_reference(keys.h_items.cbegin(), keys.size(), expected_keys.begin());
  REQUIRE(keys_end == expected_keys.end());

  // Run test
  auto num_unique_keys = c2h::make_device_buffer<offset_t>(stream, 1, cuda::no_init);
  auto out_unique_keys = c2h::make_device_buffer<key_t>(stream, num_segments, cuda::no_init);
  auto out_result      = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
  device_reduce_by_key(
    keys.d_items.data(),
    out_unique_keys.data(),
    values.d_items.data(),
    out_result.data(),
    num_unique_keys.data(),
    reduction_op,
    num_items,
    stream);

  // Verify result
  REQUIRE(num_segments == c2h::read_single(stream, num_unique_keys));
  REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
  REQUIRE_THAT_QUIET(out_unique_keys, c2h::Equals(stream, expected_keys));
}
