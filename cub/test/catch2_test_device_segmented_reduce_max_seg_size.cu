// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/dispatch/tuning/tuning_segmented_reduce.cuh>
#include <cub/util_device.cuh>

#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>

#include "catch2_test_device_reduce.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

// only lid 0 is enabled, as this test only tests max_segment_size functionality through dispatch directly

// %PARAM% TEST_LAUNCH lid 0

using full_type_list = c2h::type_list<uint8_t, int16_t, uint32_t, int64_t>;
using offsets        = c2h::type_list<std::int32_t, std::uint64_t>;

CUB_TEST("Device segmented reduce works with dynamic max segment sizes",
         "[segmented][reduce][device]",
         CUB_SMALL,
         full_type_list,
         offsets)
{
  using input_t  = typename c2h::get<0, TestType>;
  using output_t = input_t;
  using offset_t = typename c2h::get<1, TestType>;

  using op_t         = cuda::std::plus<>;
  using accum_t      = cuda::std::__accumulator_t<op_t, input_t, output_t>;
  using init_value_t = input_t;

  cuda::compute_capability cc{};
  REQUIRE(cudaSuccess == cub::detail::ptx_compute_cap(cc));
  auto full_policy = cub::detail::segmented_reduce::policy_selector_from_types<accum_t, offset_t, op_t>{}(cc);

  const int small_segment_size  = full_policy.small_reduce.items_per_tile();
  const int medium_segment_size = full_policy.medium_reduce.items_per_tile();
  const int large_segment_size = full_policy.large_reduce.threads_per_block * full_policy.large_reduce.items_per_thread;

  constexpr int min_items = 1;
  constexpr int max_items = 10000;

  // Number of items
  // Use c2h::adjust_seed_count to reduce runtime on sanitizers.
  const int num_items = GENERATE_COPY(
    take(c2h::adjust_seed_count(2), random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));

  // Take one random segment size from each of the segment sizes
  const offset_t guaranteed_max_seg_size = GENERATE_COPY(
    values({0}),
    take(2, random(1, small_segment_size)),
    take(2, random(small_segment_size, medium_segment_size)),
    take(2, random(medium_segment_size, large_segment_size)),
    take(2, random(large_segment_size, max_items)));

  // Range of segment sizes to generate
  // Note that the segment range [0, 1] may also include one last segment with more than 1 items
  const auto [seg_size_min, seg_size_max] = GENERATE_COPY(table<offset_t, offset_t>(
    {{0, 1}, {1, guaranteed_max_seg_size}, {guaranteed_max_seg_size, guaranteed_max_seg_size}}));

  CAPTURE(num_items, seg_size_min, seg_size_max);

  const auto stream = c2h::make_current_device_stream();

  // Generate input segments
  auto segment_offsets =
    c2h::gen_uniform_offsets_buffers<offset_t>(stream, C2H_SEED(1), num_items, seg_size_min, seg_size_max);
  const offset_t num_segments = static_cast<offset_t>(segment_offsets.size() - 1);
  auto d_offsets_it           = segment_offsets.d_items.data();

  // Generate input data
  auto input             = c2h::gen_buffers<input_t>(stream, C2H_SEED(2), num_items);
  const auto& host_items = input.h_items;
  auto d_in_it           = input.d_items.data();

  // Prepare verification data
  auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
  compute_segmented_problem_reference(
    host_items.cbegin(), segment_offsets.h_items, op_t{}, accum_t{}, expected_result.begin());

  // Run test
  auto out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
  auto d_out_it   = unwrap_it(out_result.data());

  // Allocate temporary storage
  std::size_t temp_size{};

  REQUIRE(
    cudaSuccess
    == cub::detail::segmented_reduce::dispatch<accum_t>(
      nullptr,
      temp_size,
      d_in_it,
      d_out_it,
      static_cast<::cuda::std::int64_t>(num_segments),
      d_offsets_it,
      d_offsets_it + 1,
      op_t{},
      init_value_t{},
      guaranteed_max_seg_size,
      stream.get(),
      cub::detail::segmented_reduce::policy_selector_from_types<accum_t, offset_t, op_t>{}));

  auto temp_storage = c2h::make_device_buffer<cuda::std::uint8_t>(stream, temp_size, cuda::no_init);

  REQUIRE(
    cudaSuccess
    == cub::detail::segmented_reduce::dispatch<accum_t>(
      temp_storage.data(),
      temp_size,
      d_in_it,
      d_out_it,
      static_cast<::cuda::std::int64_t>(num_segments),
      d_offsets_it,
      d_offsets_it + 1,
      op_t{},
      init_value_t{},
      guaranteed_max_seg_size,
      stream.get(),
      cub::detail::segmented_reduce::policy_selector_from_types<accum_t, offset_t, op_t>{}));

  // Verify result
  REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
}
