// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/dispatch/tuning/tuning_segmented_reduce.cuh>
#include <cub/util_device.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/devices>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

#include <cstddef>
#include <cstdint>

#include "catch2_test_device_reduce.cuh"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

// only lid 0 is enabled, as this test only tests max_segment_size functionality through dispatch directly

// %PARAM% TEST_LAUNCH lid 0

using full_type_list = c2h::type_list<uint8_t, int16_t, uint32_t, int64_t>;
using offsets        = c2h::type_list<std::int32_t, std::uint64_t>;

// Reduces the segments with the dispatch. The segments are generated with sizes in [seg_size_min, seg_size_max].
// dispatch_max_seg_size is the max segment size guarantee that is given to the dispatch (0: none), and
// offsets_csr tells whether the dispatch is told that the offsets are CSR offsets (non-decreasing, and the first is
// zero), which allows the variable-size kernel.
template <typename input_t, typename offset_t>
void test_segmented_reduce_dispatch(
  int num_items, offset_t seg_size_min, offset_t seg_size_max, offset_t dispatch_max_seg_size, bool offsets_csr)
{
  using output_t = input_t;

  using op_t         = cuda::std::plus<>;
  using accum_t      = cuda::std::__accumulator_t<op_t, input_t, output_t>;
  using init_value_t = input_t;

  CAPTURE(num_items, seg_size_min, seg_size_max, dispatch_max_seg_size, offsets_csr);

  // Generate input segments
  c2h::device_vector<offset_t> segment_offsets =
    c2h::gen_uniform_offsets<offset_t>(C2H_SEED(1), num_items, seg_size_min, seg_size_max);
  const offset_t num_segments = static_cast<offset_t>(segment_offsets.size() - 1);
  auto d_offsets_it           = thrust::raw_pointer_cast(segment_offsets.data());

  // Generate input data
  c2h::device_vector<input_t> in_items(num_items);
  c2h::gen(C2H_SEED(2), in_items);
  auto d_in_it = thrust::raw_pointer_cast(in_items.data());

  // Prepare verification data
  c2h::host_vector<output_t> expected_result(num_segments);
  compute_segmented_problem_reference(in_items, segment_offsets, op_t{}, accum_t{}, expected_result.begin());

  // Run test
  c2h::device_vector<output_t> out_result(num_segments);
  auto d_out_it = unwrap_it(thrust::raw_pointer_cast(out_result.data()));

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
      dispatch_max_seg_size,
      offsets_csr,
      nullptr,
      cub::detail::segmented_reduce::policy_selector_from_types<accum_t, offset_t, op_t>{}));

  c2h::device_vector<::cuda::std::uint8_t> temp(temp_size, thrust::no_init);
  auto* temp_storage = thrust::raw_pointer_cast(temp.data());

  REQUIRE(
    cudaSuccess
    == cub::detail::segmented_reduce::dispatch<accum_t>(
      temp_storage,
      temp_size,
      d_in_it,
      d_out_it,
      static_cast<::cuda::std::int64_t>(num_segments),
      d_offsets_it,
      d_offsets_it + 1,
      op_t{},
      init_value_t{},
      dispatch_max_seg_size,
      offsets_csr,
      nullptr,
      cub::detail::segmented_reduce::policy_selector_from_types<accum_t, offset_t, op_t>{}));

  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  // Verify result
  REQUIRE(expected_result == out_result);
}

// With offsets_csr = false, the dispatch uses the old kernel, which uses the max segment size guarantee
CUB_TEST("Device segmented reduce works with dynamic max segment sizes",
         "[segmented][reduce][device]",
         CUB_SMALL,
         full_type_list,
         offsets)
{
  using input_t  = typename c2h::get<0, TestType>;
  using offset_t = typename c2h::get<1, TestType>;

  using op_t    = cuda::std::plus<>;
  using accum_t = cuda::std::__accumulator_t<op_t, input_t, input_t>;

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

  test_segmented_reduce_dispatch<input_t, offset_t>(
    num_items, seg_size_min, seg_size_max, guaranteed_max_seg_size, /* offsets_csr */ false);
}

// With offsets_csr = true, the dispatch uses the variable-size kernel, which has no use for a max segment size
// guarantee, so there is none: the segment sizes cover the same ranges
CUB_TEST(
  "Device segmented reduce works with CSR offsets", "[segmented][reduce][device]", CUB_SMALL, full_type_list, offsets)
{
  using input_t  = typename c2h::get<0, TestType>;
  using offset_t = typename c2h::get<1, TestType>;

  using op_t    = cuda::std::plus<>;
  using accum_t = cuda::std::__accumulator_t<op_t, input_t, input_t>;

  cuda::compute_capability cc{};
  REQUIRE(cudaSuccess == cub::detail::ptx_compute_cap(cc));
  auto full_policy = cub::detail::segmented_reduce::policy_selector_from_types<accum_t, offset_t, op_t>{}(cc);

  const int small_segment_size  = full_policy.small_reduce.items_per_tile();
  const int medium_segment_size = full_policy.medium_reduce.items_per_tile();
  const int large_segment_size = full_policy.large_reduce.threads_per_block * full_policy.large_reduce.items_per_thread;

  constexpr int min_items = 1;
  constexpr int max_items = 10000;

  const int num_items = GENERATE_COPY(
    take(c2h::adjust_seed_count(2), random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));

  const offset_t max_seg_size = GENERATE_COPY(
    values({1}),
    take(2, random(1, small_segment_size)),
    take(2, random(small_segment_size, medium_segment_size)),
    take(2, random(medium_segment_size, large_segment_size)),
    take(2, random(large_segment_size, max_items)));

  const auto [seg_size_min, seg_size_max] =
    GENERATE_COPY(table<offset_t, offset_t>({{0, 1}, {1, max_seg_size}, {max_seg_size, max_seg_size}}));

  test_segmented_reduce_dispatch<input_t, offset_t>(
    num_items, seg_size_min, seg_size_max, /* dispatch_max_seg_size */ 0, /* offsets_csr */ true);
}

// The host pass evaluates the launch bounds of the kernels with an empty compute capability, so the policy must not
// need a valid one. This test case is not a template, to instantiate the dispatch in the host pass of such a function.
CUB_TEST_CASE("Device segmented reduce dispatches the variable-size kernel from a function that is not a template",
              "[segmented][reduce][device]",
              CUB_SMALL)
{
  const c2h::device_vector<int> in(40, 1);
  const c2h::device_vector<int> offsets{0, 3, 3, 10, 40};
  c2h::device_vector<int> out(4);
  const auto* d_in      = thrust::raw_pointer_cast(in.data());
  const auto* d_offsets = thrust::raw_pointer_cast(offsets.data());
  auto* d_out           = thrust::raw_pointer_cast(out.data());

  std::size_t temp_size{};
  REQUIRE(
    cudaSuccess
    == cub::detail::segmented_reduce::dispatch<int>(
      nullptr,
      temp_size,
      d_in,
      d_out,
      ::cuda::std::int64_t{4},
      d_offsets,
      d_offsets + 1,
      cuda::std::plus<>{},
      0,
      std::size_t{0},
      /* offsets_csr */ true,
      nullptr));
  c2h::device_vector<::cuda::std::uint8_t> temp(temp_size, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::detail::segmented_reduce::dispatch<int>(
      thrust::raw_pointer_cast(temp.data()),
      temp_size,
      d_in,
      d_out,
      ::cuda::std::int64_t{4},
      d_offsets,
      d_offsets + 1,
      cuda::std::plus<>{},
      0,
      std::size_t{0},
      /* offsets_csr */ true,
      nullptr));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  const c2h::host_vector<int> expected{3, 0, 7, 30};
  REQUIRE(expected == out);
}

// offsets_csr = true is a guarantee about the values of the offsets: the begin and end offsets need not be consecutive
// in memory, or have the same type
template <typename begin_offset_t, typename end_offset_t>
void test_csr_offsets_in_separate_arrays()
{
  const c2h::device_vector<int> in(40, 1);
  const c2h::device_vector<begin_offset_t> begin_offsets{0, 3, 3, 10};
  const c2h::device_vector<end_offset_t> end_offsets{3, 3, 10, 40};
  c2h::device_vector<int> out(4);
  const auto* d_in            = thrust::raw_pointer_cast(in.data());
  auto* d_out                 = thrust::raw_pointer_cast(out.data());
  const auto* d_begin_offsets = thrust::raw_pointer_cast(begin_offsets.data());
  const auto* d_end_offsets   = thrust::raw_pointer_cast(end_offsets.data());

  auto run = [&](void* d_temp, std::size_t& temp_size) {
    return cub::detail::segmented_reduce::dispatch<int>(
      d_temp,
      temp_size,
      d_in,
      d_out,
      ::cuda::std::int64_t{4},
      d_begin_offsets,
      d_end_offsets,
      cuda::std::plus<>{},
      0,
      std::size_t{0},
      /* offsets_csr */ true,
      nullptr);
  };
  std::size_t temp_size{};
  REQUIRE(cudaSuccess == run(nullptr, temp_size));
  c2h::device_vector<::cuda::std::uint8_t> temp(temp_size, thrust::no_init);
  REQUIRE(cudaSuccess == run(thrust::raw_pointer_cast(temp.data()), temp_size));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  const c2h::host_vector<int> expected{3, 0, 7, 30};
  REQUIRE(expected == out);
}

CUB_TEST_CASE("Device segmented reduce accepts CSR offsets in separate arrays", "[segmented][reduce][device]", CUB_SMALL)
{
  test_csr_offsets_in_separate_arrays<int, int>();
  test_csr_offsets_in_separate_arrays<int, unsigned int>();
}
