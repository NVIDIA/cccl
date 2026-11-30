// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_partition.cuh>

#include <thrust/count.h>
#include <thrust/equal.h>
#include <thrust/fill.h>
#include <thrust/partition.h>
#include <thrust/random.h>
#include <thrust/sequence.h>
#include <thrust/shuffle.h>
#include <thrust/tabulate.h>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/iterator>
#include <cuda/std/utility>
#include <cuda/stream>

#include <array>
#include <cstdint>

#include "catch2_large_problem_helper.cuh"
#include "catch2_test_device_select_common.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_allocation_failure.h>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <c2h/device_policy.h>

DECLARE_LAUNCH_WRAPPER(cub::DevicePartition::If, partition);

// %PARAM% TEST_LAUNCH lid 0:1:2

using types = c2h::type_list<std::int32_t, std::int64_t>;

// List of offset types to be used for testing large number of items
using offset_types = c2h::type_list<std::int32_t, std::uint32_t, std::uint64_t>;

template <typename T>
struct greater_or_equal_t
{
  T compare;

  explicit __host__ greater_or_equal_t(T compare)
      : compare(compare)
  {}

  __device__ bool operator()(const T& a) const
  {
    return a >= compare;
  }
};

template <typename ValueT>
struct count_to_pair_t
{
  template <typename OffsetT>
  __device__ __host__ cuda::std::pair<ValueT, std::uint32_t> operator()(OffsetT id)
  {
    return cuda::std::make_pair(static_cast<ValueT>(id), id);
  }
};

template <typename T>
struct mod_equal_to
{
  T mod;
  T val;
  __host__ __device__ bool operator()(T x) const
  {
    return x % mod == val;
  }
};

template <typename T>
struct multiply_and_add
{
  T mul;
  T add;

  __host__ __device__ T operator()(T x) const
  {
    return x * mul + add;
  }
};

CUB_TEST("Device three-way partition can handle empty problems", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  constexpr int num_items = 0;

  type* in{};
  type* d_first_part_out{};
  type* d_second_part_out{};
  type* d_unselected_out{};
  const auto stream     = c2h::make_current_device_stream();
  auto num_selected_out = c2h::make_device_buffer<type>(stream, {42, 42});

  const less_than_t<type> le(type{0});
  const greater_or_equal_t<type> ge(type{1});

  partition(
    in, d_first_part_out, d_second_part_out, d_unselected_out, num_selected_out.data(), num_items, le, ge, stream);

  std::array<type, 2> counts{};
  c2h::copy_to_host(stream, num_selected_out, counts);
  REQUIRE(counts[0] == 0);
  REQUIRE(counts[1] == 0);
}

template <typename FirstPartSelectionOp, typename SecondPartSelectionOp, typename T>
std::array<int, 2> check_partition(
  cuda::stream_ref stream,
  FirstPartSelectionOp first_selector,
  SecondPartSelectionOp second_selector,
  const cuda::device_buffer<T>& in)
{
  const int num_items   = static_cast<int>(in.size());
  auto first_out        = c2h::make_device_buffer<T>(stream, in.size(), T{});
  auto second_out       = c2h::make_device_buffer<T>(stream, in.size(), T{});
  auto unselected_out   = c2h::make_device_buffer<T>(stream, in.size(), T{});
  auto num_selected_out = c2h::make_device_buffer<int>(stream, 2, -1);

  partition(
    in.data(),
    first_out.data(),
    second_out.data(),
    unselected_out.data(),
    num_selected_out.data(),
    num_items,
    first_selector,
    second_selector,
    stream);

  std::array<int, 2> counts{};
  c2h::copy_to_host(stream, num_selected_out, counts);

  // Both sets of outputs are value-initialized so these comparisons also check the unwritten tails.
  const auto policy        = c2h::device_policy.on(stream.get());
  auto expected_first      = c2h::make_device_buffer<T>(stream, in.size(), T{});
  auto expected_second     = c2h::make_device_buffer<T>(stream, in.size(), T{});
  auto expected_unselected = c2h::make_device_buffer<T>(stream, in.size(), T{});
  auto remaining           = c2h::make_device_buffer<T>(stream, in.size(), cuda::no_init);

  const auto first_result = thrust::partition_copy(
    policy, in.data(), in.data() + num_items, expected_first.data(), remaining.data(), first_selector);
  const auto second_result = thrust::partition_copy(
    policy, remaining.data(), first_result.second, expected_second.data(), expected_unselected.data(), second_selector);

  REQUIRE(counts[0] == first_result.first - expected_first.data());
  REQUIRE(counts[1] == second_result.first - expected_second.data());
  REQUIRE(num_items - counts[0] - counts[1] == second_result.second - expected_unselected.data());
  REQUIRE(thrust::equal(policy, first_out.data(), first_out.data() + num_items, expected_first.data()));
  REQUIRE(thrust::equal(policy, second_out.data(), second_out.data() + num_items, expected_second.data()));
  REQUIRE(thrust::equal(policy, unselected_out.data(), unselected_out.data() + num_items, expected_unselected.data()));
  return counts;
}

CUB_TEST("Device three-way partition is stable", "[partition][device]", CUB_SMALL, types)
{
  using type      = typename c2h::get<0, TestType>;
  using pair_type = cuda::std::pair<type, std::uint32_t>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto in             = c2h::make_device_buffer<pair_type>(stream, num_items, cuda::no_init);
  thrust::tabulate(c2h::device_policy.on(stream.get()), in.data(), in.data() + num_items, count_to_pair_t<type>{});

  pair_type first_unselected_val = cuda::std::make_pair(static_cast<type>(num_items / 3), std::uint32_t{});

  pair_type first_val_of_second_part = cuda::std::make_pair(static_cast<type>(2 * num_items / 3), std::uint32_t{});

  const less_than_t<pair_type> le(first_unselected_val);
  const greater_or_equal_t<pair_type> ge(first_val_of_second_part);

  check_partition(stream, le, ge, in);
}

CUB_TEST("Device three-way partition handles empty first part", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto in             = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  thrust::sequence(c2h::device_policy.on(stream.get()), in.data(), in.data() + num_items);

  const type first_unselected_val     = type{0};
  const type first_val_of_second_part = static_cast<type>(num_items / 2);

  const less_than_t<type> le(first_unselected_val);
  const greater_or_equal_t<type> ge(first_val_of_second_part);

  const auto counts = check_partition(stream, le, ge, in);
  REQUIRE(counts[0] == 0);
}

CUB_TEST("Device three-way partition handles empty second part", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto in             = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  thrust::sequence(c2h::device_policy.on(stream.get()), in.data(), in.data() + num_items);

  const type first_unselected_val     = static_cast<type>(num_items / 2);
  const type first_val_of_second_part = type{0}; // empty set for unsigned types

  const less_than_t<type> le(first_unselected_val);
  const greater_or_equal_t<type> ge(first_val_of_second_part);

  const auto counts = check_partition(stream, ge, le, in);
  REQUIRE(counts[1] == 0);
}

CUB_TEST("Device three-way partition handles empty unselected part", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto in             = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  thrust::sequence(c2h::device_policy.on(stream.get()), in.data(), in.data() + num_items);

  const type first_unselected_val = static_cast<type>(num_items / 2);

  const less_than_t<type> le(first_unselected_val);
  const greater_or_equal_t<type> ge(first_unselected_val);

  const auto counts = check_partition(stream, le, ge, in);
  REQUIRE(counts[0] + counts[1] == num_items);
}

CUB_TEST("Device three-way partition handles only unselected items", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  const auto stream   = c2h::make_current_device_stream();
  auto in             = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  thrust::sequence(c2h::device_policy.on(stream.get()), in.data(), in.data() + num_items);

  const type first_unselected_val = type{0};

  const less_than_t<type> le(first_unselected_val);

  const auto counts = check_partition(stream, le, le, in);
  REQUIRE(counts[0] == 0);
  REQUIRE(counts[1] == 0);
}

CUB_TEST("Device three-way partition handles reverse iterator", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items               = GENERATE_COPY(take(10, random(1, 1000000)));
  const int num_items_in_first_part = num_items / 3;
  const int num_unselected_items    = 2 * num_items / 3;

  const type first_part_val{0};
  const type second_part_val{1};
  const type unselected_part_val{2};

  const auto stream = c2h::make_current_device_stream();
  const auto policy = c2h::device_policy.on(stream.get());
  auto in           = c2h::make_device_buffer<type>(stream, num_items, second_part_val);
  thrust::fill_n(policy, in.data(), num_items_in_first_part, first_part_val);
  thrust::fill_n(policy, in.data() + num_items_in_first_part, num_unselected_items, unselected_part_val);

  thrust::shuffle(policy, in.data(), in.data() + num_items, thrust::default_random_engine{});

  auto output        = c2h::make_device_buffer<type>(stream, num_items, type{-1});
  auto output_begin  = output.data();
  auto output_rbegin = cuda::std::make_reverse_iterator(output_begin + num_items);

  const cuda::equal_to_value<type> first_selector{first_part_val};
  const cuda::equal_to_value<type> second_selector{second_part_val};

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 2, -1);

  partition(
    in.data(),
    output_begin,
    cuda::discard_iterator(),
    output_rbegin,
    num_selected_out.data(),
    num_items,
    first_selector,
    second_selector,
    stream);

  std::array<int, 2> counts{};
  c2h::copy_to_host(stream, num_selected_out, counts);

  REQUIRE(counts[0] == num_items_in_first_part);
  REQUIRE(counts[1] == num_items - num_items_in_first_part - num_unselected_items);

  const auto actual_num_unselected_items =
    thrust::count(policy, output_rbegin, output_rbegin + num_unselected_items, unselected_part_val);

  REQUIRE(actual_num_unselected_items == num_unselected_items);

  const auto actual_num_items_in_first_part =
    thrust::count(policy, output_begin, output_begin + num_items_in_first_part, first_part_val);

  REQUIRE(actual_num_items_in_first_part == num_items_in_first_part);
}

CUB_TEST("Device three-way partition handles single output", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items                = GENERATE_COPY(take(10, random(1, 1000000)));
  const int num_items_in_first_part  = num_items / 3;
  const int num_unselected_items     = 2 * num_items / 3;
  const int num_items_in_second_part = num_items - num_items_in_first_part - num_unselected_items;

  const type first_part_val{0};
  const type second_part_val{1};
  const type unselected_part_val{2};

  const auto stream = c2h::make_current_device_stream();
  const auto policy = c2h::device_policy.on(stream.get());
  auto in           = c2h::make_device_buffer<type>(stream, num_items, second_part_val);
  thrust::fill_n(policy, in.data(), num_items_in_first_part, first_part_val);
  thrust::fill_n(policy, in.data() + num_items_in_first_part, num_unselected_items, unselected_part_val);

  thrust::shuffle(policy, in.data(), in.data() + num_items, thrust::default_random_engine{});

  auto output        = c2h::make_device_buffer<type>(stream, num_items, type{-1});
  auto output_begin  = output.data();
  auto output_rbegin = cuda::std::make_reverse_iterator(output_begin + num_items);

  const cuda::equal_to_value<type> first_selector{first_part_val};
  const cuda::equal_to_value<type> second_selector{second_part_val};

  auto num_selected_out = c2h::make_device_buffer<int>(stream, 2, -1);

  partition(
    in.data(),
    output_begin,
    output_begin + num_items_in_first_part,
    output_rbegin,
    num_selected_out.data(),
    num_items,
    first_selector,
    second_selector,
    stream);

  std::array<int, 2> counts{};
  c2h::copy_to_host(stream, num_selected_out, counts);

  REQUIRE(counts[0] == num_items_in_first_part);
  REQUIRE(counts[1] == num_items_in_second_part);

  const auto actual_num_unselected_items =
    thrust::count(policy, output_rbegin, output_rbegin + num_unselected_items, unselected_part_val);
  REQUIRE(actual_num_unselected_items == num_unselected_items);

  const auto actual_num_items_in_first_part =
    thrust::count(policy, output_begin, output_begin + num_items_in_first_part, first_part_val);
  REQUIRE(actual_num_items_in_first_part == num_items_in_first_part);

  const auto actual_num_items_in_second_part = thrust::count(
    policy,
    output_begin + num_items_in_first_part,
    output_begin + num_items_in_first_part + num_items_in_second_part,
    second_part_val);
  REQUIRE(actual_num_items_in_second_part == num_items_in_second_part);
}

CUB_TEST("Device three-way partition works for very large number of items",
         "[device][partition][skip-cs-initcheck][skip-cs-racecheck][skip-cs-synccheck]",
         CUB_SMALL,
         offset_types)
try
{
  using offset_t = typename c2h::get<0, TestType>;

  const offset_t num_items_max = detail::make_large_offset<offset_t>();
  const offset_t num_items_min = num_items_max > 10000 ? num_items_max - 10000ULL : offset_t{0};
  const offset_t num_items     = GENERATE_COPY(
    values(
      {num_items_max, static_cast<offset_t>(num_items_max - 1), static_cast<offset_t>(1), static_cast<offset_t>(3)}),
    take(2, random(num_items_min, num_items_max)));

  auto in = cuda::counting_iterator(offset_t{0});

  auto first_selector  = mod_equal_to<offset_t>{3, 0};
  auto second_selector = mod_equal_to<offset_t>{3, 1};

  const offset_t expected_first  = num_items / offset_t{3} + (num_items % offset_t{3} >= 1);
  const offset_t expected_second = num_items / offset_t{3} + (num_items % offset_t{3} >= 2);
  const offset_t expected_third  = num_items / offset_t{3};

  auto expected_first_it  = cuda::transform_iterator(in, multiply_and_add<offset_t>{3, 0});
  auto expected_second_it = cuda::transform_iterator(in, multiply_and_add<offset_t>{3, 1});
  auto expected_third_it  = cuda::transform_iterator(in, multiply_and_add<offset_t>{3, 2});

  const auto stream = c2h::make_current_device_stream();

  // Prepare tabulate output iterators to verify results in a memory-efficient way
  auto check_first_partition_helper  = detail::large_problem_test_helper(stream, expected_first);
  auto check_first_it                = check_first_partition_helper.get_flagging_output_iterator(expected_first_it);
  auto check_second_partition_helper = detail::large_problem_test_helper(stream, expected_second);
  auto check_second_it               = check_second_partition_helper.get_flagging_output_iterator(expected_second_it);
  auto check_third_partition_helper  = detail::large_problem_test_helper(stream, expected_third);
  auto check_third_it                = check_third_partition_helper.get_flagging_output_iterator(expected_third_it);

  auto num_selected_out = c2h::make_device_buffer<offset_t>(stream, {0, 0});

  // Run test
  partition(
    in,
    check_first_it,
    check_second_it,
    check_third_it,
    num_selected_out.data(),
    num_items,
    first_selector,
    second_selector,
    stream);

  // Ensure that we created the correct output
  std::array<offset_t, 2> counts{};
  c2h::copy_to_host(stream, num_selected_out, counts);
  REQUIRE(counts[0] == expected_first);
  REQUIRE(counts[1] == expected_second);
  check_first_partition_helper.check_all_results_correct();
  check_second_partition_helper.check_all_results_correct();
  check_third_partition_helper.check_all_results_correct();
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}
