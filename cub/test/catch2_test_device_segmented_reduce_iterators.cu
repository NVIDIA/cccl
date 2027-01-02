// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_segmented_reduce.cuh>

#include <thrust/device_vector.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/memory.h>

#include <cuda/iterator>
#include <cuda/std/functional>

#include <cstdint>
#include <tuple>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/custom_type.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Reduce, device_segmented_reduce);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Sum, device_segmented_sum);

// %PARAM% TEST_LAUNCH lid 0:1

// List of types to test
using custom_t           = c2h::custom_type_t<c2h::accumulateable_t, c2h::equal_comparable_t>;
using iterator_type_list = c2h::type_list<type_pair<custom_t>, type_pair<std::int64_t>>;
using offsets            = c2h::type_list<std::int32_t, std::uint32_t>;

CUB_TEST("Device segmented sum accepts Thrust iterators for segment offsets", "[segmented][reduce][device]", CUB_SMALL)
{
  thrust::device_vector<int> segment_offsets{0, 0, 1, 4, 6};
  constexpr int num_segments = 4;
  c2h::device_vector<int> output(num_segments, -1);
  auto first = segment_offsets.begin();
  device_segmented_sum(cuda::counting_iterator<int>{1}, output.data(), num_segments, first, first + 1);

  const c2h::host_vector<int> expected{0, 1, 9, 11};
  REQUIRE(expected == output);
}

struct segment_value
{
  int value;

  __host__ __device__ segment_value(int i)
      : value(i)
  {}

  __host__ __device__ virtual ~segment_value();

  __host__ __device__ virtual operator int() const
  {
    return value;
  }
};

// NVCC 12 warns about execution space annotations on a destructor defaulted on its first declaration.
__host__ __device__ inline segment_value::~segment_value() = default;

struct indexed_value final : segment_value
{
  using segment_value::segment_value;

  __host__ __device__ operator int() const override
  {
    return value + 1;
  }
};

struct make_indexed_value
{
  __host__ __device__ indexed_value operator()(int i) const
  {
    return indexed_value{i};
  }
};

CUB_TEST("Device segmented reduce avoids slicing derived values in partial tiles",
         "[segmented][reduce][device]",
         CUB_SMALL)
{
  // Slicing an indexed value to segment_value loses the +1 for every affected item.
  using iterator =
    thrust::transform_iterator<make_indexed_value, cuda::counting_iterator<int>, indexed_value, segment_value>;
  const iterator first{cuda::counting_iterator<int>{0}, make_indexed_value{}};
  const int size        = GENERATE(2, 33, 257, 1025, 4609);
  const bool fixed_size = GENERATE(false, true);
  CAPTURE(size, fixed_size);
  constexpr int init         = 5;
  constexpr int num_segments = 3;
  c2h::device_vector<int> segment_offsets;
  c2h::device_vector<int> output(num_segments, -1);

  if (fixed_size)
  {
    segment_offsets = {0, size, 2 * size, 3 * size};
    device_segmented_reduce(first, output.data(), num_segments, size, cuda::std::plus<int>{}, init);
  }
  else
  {
    segment_offsets = {1, 1, 18, 18 + size};
    auto ptr        = thrust::raw_pointer_cast(segment_offsets.data());
    device_segmented_reduce(first, output.data(), num_segments, ptr, ptr + 1, cuda::std::plus<int>{}, init);
  }

  c2h::host_vector<int> expected(num_segments);
  compute_segmented_problem_reference(
    cuda::counting_iterator<int>{1}, segment_offsets, cuda::std::plus<int>{}, init, expected.begin());
  REQUIRE(expected == output);
}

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

  // Generate input segments
  c2h::device_vector<offset_t> segment_offsets = c2h::gen_uniform_offsets<offset_t>(
    C2H_SEED(1), num_items, std::get<0>(seg_size_range), std::get<1>(seg_size_range));
  const offset_t num_segments = static_cast<offset_t>(segment_offsets.size() - 1);
  auto d_offsets_it           = thrust::raw_pointer_cast(segment_offsets.data());

  // Prepare input data
  item_t default_constant{};
  init_default_constant(default_constant);
  auto in_it = cuda::constant_iterator(default_constant);

  using op_t         = cuda::std::plus<>;
  using init_value_t = output_t;

  // Binary reduction operator
  auto reduction_op = op_t{};

  // Prepare verification data
  using accum_t = cuda::std::__accumulator_t<op_t, item_t, init_value_t>;
  c2h::host_vector<output_t> expected_result(num_segments);
  compute_segmented_problem_reference(in_it, segment_offsets, reduction_op, accum_t{}, expected_result.begin());

  // Run test
  c2h::device_vector<output_t> out_result(num_segments);
  auto d_out_it = thrust::raw_pointer_cast(out_result.data());
  device_segmented_reduce(in_it, d_out_it, num_segments, d_offsets_it, d_offsets_it + 1, reduction_op, init_value_t{});

  // Verify result
  REQUIRE(expected_result == out_result);
}
