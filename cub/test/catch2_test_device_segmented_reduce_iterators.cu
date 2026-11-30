// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_segmented_reduce.cuh>

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>

#include <cstdint>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Reduce, device_segmented_reduce);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Sum, device_segmented_sum);

// %PARAM% TEST_LAUNCH lid 0:1

// List of types to test
using custom_t           = c2h::custom_type_t<c2h::accumulateable_t, c2h::equal_comparable_t>;
using iterator_type_list = c2h::type_list<type_pair<custom_t>, type_pair<std::int64_t>>;
using offsets            = c2h::type_list<std::int32_t, std::uint32_t>;

CUB_TEST("Device segmented reduce works with fancy input iterators",
         "[reduce][device]",
         CUB_SMALL,
         iterator_type_list,
         offsets)
{
  using type_pair_t = typename c2h::get<0, TestType>;
  using item_t      = typename type_pair_t::input_t;
  using output_t    = typename type_pair_t::output_t;
  using offset_t    = typename c2h::get<1, TestType>;

  constexpr int min_items = 1;
  constexpr int max_items = 1000000;

  // Number of items
  const int num_items = GENERATE_COPY(
    take(2, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));
  INFO("Test num_items: " << num_items);

  // Range of segment sizes to generate
  const std::tuple<offset_t, offset_t> seg_size_range =
    GENERATE_COPY(table<offset_t, offset_t>({{1, 1}, {1, num_items}, {num_items, num_items}}));
  INFO("Test seg_size_range: [" << std::get<0>(seg_size_range) << ", " << std::get<1>(seg_size_range) << "]");

  const auto stream = c2h::make_current_device_stream();

  // Generate input segments
  auto segment_offsets = c2h::gen_uniform_offsets_buffers<offset_t>(
    stream, C2H_SEED(1), num_items, std::get<0>(seg_size_range), std::get<1>(seg_size_range));
  const offset_t num_segments = static_cast<offset_t>(segment_offsets.size() - 1);
  auto d_offsets_it           = segment_offsets.d_items.data();

  // Prepare input data
  item_t default_constant{};
  init_default_constant(default_constant);
  auto in_it = cuda::constant_iterator(default_constant);

  using op_t         = cuda::std::plus<>;
  using init_value_t = output_t;

  // Binary reduction operator
  auto reduction_op = op_t{};

  // Prepare verification data
  using accum_t        = cuda::std::__accumulator_t<op_t, item_t, init_value_t>;
  auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
  compute_segmented_problem_reference(in_it, segment_offsets.h_items, reduction_op, accum_t{}, expected_result.begin());

  // Run test
  auto out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
  cuda::fill_bytes(stream, out_result, 0x5a);
  auto d_out_it = out_result.data();
  device_segmented_reduce(
    in_it, d_out_it, num_segments, d_offsets_it, d_offsets_it + 1, reduction_op, init_value_t{}, stream);

  // Verify result
  REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
}
