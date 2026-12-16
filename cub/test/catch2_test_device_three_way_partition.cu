// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_partition.cuh>

#include <thrust/memory.h>
#include <thrust/partition.h>
#include <thrust/random.h>
#include <thrust/sequence.h>
#include <thrust/shuffle.h>
#include <thrust/tabulate.h>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/utility>

#include <cstdint>

#include "catch2_large_problem_helper.cuh"
#include "catch2_test_device_select_common.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_allocation_failure.h>
#include <c2h/catch2_test_helper.h>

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
  c2h::device_vector<type> num_selected_out{42, 42};
  type* d_num_selected_out = thrust::raw_pointer_cast(num_selected_out.data());

  const less_than_t<type> le(type{0});
  const greater_or_equal_t<type> ge(type{1});

  partition(in, d_first_part_out, d_second_part_out, d_unselected_out, d_num_selected_out, num_items, le, ge);
  REQUIRE(num_selected_out[0] == 0);
  REQUIRE(num_selected_out[1] == 0);
}

template <typename T>
struct three_way_partition_result_t
{
  three_way_partition_result_t() = delete;
  three_way_partition_result_t(int num_items)
      : first_part(num_items)
      , second_part(num_items)
      , unselected(num_items)
  {}

  c2h::device_vector<T> first_part;
  c2h::device_vector<T> second_part;
  c2h::device_vector<T> unselected;

  int num_items_in_first_part{};
  int num_items_in_second_part{};
  int num_unselected_items{};

  bool operator==(const three_way_partition_result_t<T>& other) const
  {
    return std::tie(num_items_in_first_part,
                    num_items_in_second_part,
                    num_unselected_items,
                    first_part,
                    second_part,
                    unselected)
        == std::tie(other.num_items_in_first_part,
                    other.num_items_in_second_part,
                    other.num_unselected_items,
                    other.first_part,
                    other.second_part,
                    other.unselected);
  }
};

template <typename FirstPartSelectionOp, typename SecondPartSelectionOp, typename T>
three_way_partition_result_t<T>
cub_partition(FirstPartSelectionOp first_selector, SecondPartSelectionOp second_selector, c2h::device_vector<T>& in)
{
  const int num_items = static_cast<int>(in.size());
  three_way_partition_result_t<T> result(num_items);

  T* d_in              = thrust::raw_pointer_cast(in.data());
  T* d_first_part_out  = thrust::raw_pointer_cast(result.first_part.data());
  T* d_second_part_out = thrust::raw_pointer_cast(result.second_part.data());
  T* d_unselected_out  = thrust::raw_pointer_cast(result.unselected.data());

  c2h::device_vector<int> num_selected_out(2);
  int* d_num_selected_out = thrust::raw_pointer_cast(num_selected_out.data());

  partition(
    d_in,
    d_first_part_out,
    d_second_part_out,
    d_unselected_out,
    d_num_selected_out,
    num_items,
    first_selector,
    second_selector);

  c2h::host_vector<int> h_num_selected_out(num_selected_out);

  result.num_items_in_first_part  = h_num_selected_out[0];
  result.num_items_in_second_part = h_num_selected_out[1];

  result.num_unselected_items = num_items - h_num_selected_out[0] - h_num_selected_out[1];

  return result;
}

template <typename FirstPartSelectionOp, typename SecondPartSelectionOp, typename T>
three_way_partition_result_t<T>
thrust_partition(FirstPartSelectionOp first_selector, SecondPartSelectionOp second_selector, c2h::device_vector<T>& in)
{
  const int num_items = static_cast<int>(in.size());
  three_way_partition_result_t<T> result(num_items);

  c2h::device_vector<T> intermediate_result(num_items);

  const auto intermediate_iterators = thrust::partition_copy(
    c2h::device_policy, in.begin(), in.end(), result.first_part.begin(), intermediate_result.begin(), first_selector);

  result.num_items_in_first_part =
    static_cast<int>(cuda::std::distance(result.first_part.begin(), intermediate_iterators.first));

  const auto final_iterators = thrust::partition_copy(
    c2h::device_policy,
    intermediate_result.begin(),
    intermediate_result.begin() + (num_items - result.num_items_in_first_part),
    result.second_part.begin(),
    result.unselected.begin(),
    second_selector);

  result.num_items_in_second_part =
    static_cast<int>(cuda::std::distance(result.second_part.begin(), final_iterators.first));

  result.num_unselected_items =
    static_cast<int>(cuda::std::distance(result.unselected.begin(), final_iterators.second));

  return result;
}

CUB_TEST("Device three-way partition is stable", "[partition][device]", CUB_SMALL, types)
{
  using type      = typename c2h::get<0, TestType>;
  using pair_type = cuda::std::pair<type, std::uint32_t>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  c2h::device_vector<pair_type> in(num_items);

  thrust::tabulate(c2h::device_policy, in.begin(), in.end(), count_to_pair_t<type>{});

  pair_type first_unselected_val = cuda::std::make_pair(static_cast<type>(num_items / 3), std::uint32_t{});

  pair_type first_val_of_second_part = cuda::std::make_pair(static_cast<type>(2 * num_items / 3), std::uint32_t{});

  const less_than_t<pair_type> le(first_unselected_val);
  const greater_or_equal_t<pair_type> ge(first_val_of_second_part);

  const auto cub_result    = cub_partition(le, ge, in);
  const auto thrust_result = thrust_partition(le, ge, in);

  REQUIRE(cub_result == thrust_result);
}

CUB_TEST("Device three-way partition handles empty first part", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  thrust::sequence(c2h::device_policy, in.begin(), in.end());

  const type first_unselected_val     = type{0};
  const type first_val_of_second_part = static_cast<type>(num_items / 2);

  const less_than_t<type> le(first_unselected_val);
  const greater_or_equal_t<type> ge(first_val_of_second_part);

  const auto cub_result    = cub_partition(le, ge, in);
  const auto thrust_result = thrust_partition(le, ge, in);

  REQUIRE(cub_result == thrust_result);
  REQUIRE(cub_result.num_items_in_first_part == 0);
}

CUB_TEST("Device three-way partition handles empty second part", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  thrust::sequence(c2h::device_policy, in.begin(), in.end());

  const type first_unselected_val     = static_cast<type>(num_items / 2);
  const type first_val_of_second_part = type{0}; // empty set for unsigned types

  const less_than_t<type> le(first_unselected_val);
  const greater_or_equal_t<type> ge(first_val_of_second_part);

  const auto cub_result    = cub_partition(ge, le, in);
  const auto thrust_result = thrust_partition(ge, le, in);

  REQUIRE(cub_result == thrust_result);
  REQUIRE(cub_result.num_items_in_second_part == 0);
}

CUB_TEST("Device three-way partition handles empty unselected part", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  thrust::sequence(c2h::device_policy, in.begin(), in.end());

  const type first_unselected_val = static_cast<type>(num_items / 2);

  const less_than_t<type> le(first_unselected_val);
  const greater_or_equal_t<type> ge(first_unselected_val);

  const auto cub_result    = cub_partition(le, ge, in);
  const auto thrust_result = thrust_partition(le, ge, in);

  REQUIRE(cub_result == thrust_result);
  REQUIRE(cub_result.num_unselected_items == 0);
}

CUB_TEST("Device three-way partition handles only unselected items", "[partition][device]", CUB_SMALL, types)
{
  using type = typename c2h::get<0, TestType>;

  const int num_items = GENERATE_COPY(take(10, random(1, 1000000)));
  c2h::device_vector<type> in(num_items);
  thrust::sequence(c2h::device_policy, in.begin(), in.end());

  const type first_unselected_val = type{0};

  const less_than_t<type> le(first_unselected_val);

  const auto cub_result    = cub_partition(le, le, in);
  const auto thrust_result = thrust_partition(le, le, in);

  REQUIRE(cub_result == thrust_result);
  REQUIRE(cub_result.num_unselected_items == num_items);
  REQUIRE(cub_result.num_items_in_first_part == 0);
  REQUIRE(cub_result.num_items_in_second_part == 0);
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

  c2h::device_vector<type> in(num_items, second_part_val);
  thrust::fill_n(c2h::device_policy, in.begin(), num_items_in_first_part, first_part_val);
  thrust::fill_n(c2h::device_policy, in.begin() + num_items_in_first_part, num_unselected_items, unselected_part_val);

  thrust::shuffle(c2h::device_policy, in.begin(), in.end(), thrust::default_random_engine{});

  c2h::device_vector<type> first_and_unselected_part(num_items);

  const cuda::equal_to_value<type> first_selector{first_part_val};
  const cuda::equal_to_value<type> second_selector{second_part_val};

  c2h::device_vector<int> num_selected_out(2);

  partition(
    in.cbegin(),
    first_and_unselected_part.begin(),
    cuda::discard_iterator(),
    first_and_unselected_part.rbegin(),
    num_selected_out.begin(),
    num_items,
    first_selector,
    second_selector);

  c2h::device_vector<int> h_num_selected_out = num_selected_out;

  REQUIRE(h_num_selected_out[0] == num_items_in_first_part);

  const auto actual_num_unselected_items = thrust::count(
    c2h::device_policy,
    first_and_unselected_part.rbegin(),
    first_and_unselected_part.rbegin() + num_unselected_items,
    unselected_part_val);

  REQUIRE(actual_num_unselected_items == num_unselected_items);

  const auto actual_num_items_in_first_part = thrust::count(
    c2h::device_policy,
    first_and_unselected_part.begin(),
    first_and_unselected_part.begin() + num_items_in_first_part,
    first_part_val);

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

  c2h::device_vector<type> in(num_items, second_part_val);
  thrust::fill_n(c2h::device_policy, in.begin(), num_items_in_first_part, first_part_val);
  thrust::fill_n(c2h::device_policy, in.begin() + num_items_in_first_part, num_unselected_items, unselected_part_val);

  thrust::shuffle(c2h::device_policy, in.begin(), in.end(), thrust::default_random_engine{});

  c2h::device_vector<type> output(num_items);

  const cuda::equal_to_value<type> first_selector{first_part_val};
  const cuda::equal_to_value<type> second_selector{second_part_val};

  c2h::device_vector<int> num_selected_out(2);

  partition(
    in.cbegin(),
    output.begin(),
    output.begin() + num_items_in_first_part,
    output.rbegin(),
    num_selected_out.begin(),
    num_items,
    first_selector,
    second_selector);

  c2h::device_vector<int> h_num_selected_out(num_selected_out);

  REQUIRE(h_num_selected_out[0] == num_items_in_first_part);
  REQUIRE(h_num_selected_out[1] == num_items_in_second_part);

  const auto actual_num_unselected_items =
    thrust::count(c2h::device_policy, output.rbegin(), output.rbegin() + num_unselected_items, unselected_part_val);
  REQUIRE(actual_num_unselected_items == num_unselected_items);

  const auto actual_num_items_in_first_part =
    thrust::count(c2h::device_policy, output.begin(), output.begin() + num_items_in_first_part, first_part_val);
  REQUIRE(actual_num_items_in_first_part == num_items_in_first_part);

  const auto actual_num_items_in_second_part = thrust::count(
    c2h::device_policy,
    output.begin() + num_items_in_first_part,
    output.begin() + num_items_in_first_part + num_items_in_second_part,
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

  const auto in = cuda::counting_iterator(offset_t{0});

  const auto first_selector  = mod_equal_to<offset_t>{3, 0};
  const auto second_selector = mod_equal_to<offset_t>{3, 1};

  const offset_t expected_first  = num_items / offset_t{3} + (num_items % offset_t{3} >= 1);
  const offset_t expected_second = num_items / offset_t{3} + (num_items % offset_t{3} >= 2);
  const offset_t expected_third  = num_items / offset_t{3};

  const auto expected_first_it  = cuda::transform_iterator(in, multiply_and_add<offset_t>{3, 0});
  const auto expected_second_it = cuda::transform_iterator(in, multiply_and_add<offset_t>{3, 1});
  const auto expected_third_it  = cuda::transform_iterator(in, multiply_and_add<offset_t>{3, 2});

  // Prepare tabulate output iterators to verify results in a memory-efficient way
  auto check_first_partition_helper  = detail::large_problem_test_helper(expected_first);
  const auto check_first_it          = check_first_partition_helper.get_flagging_output_iterator(expected_first_it);
  auto check_second_partition_helper = detail::large_problem_test_helper(expected_second);
  const auto check_second_it         = check_second_partition_helper.get_flagging_output_iterator(expected_second_it);
  auto check_third_partition_helper  = detail::large_problem_test_helper(expected_third);
  const auto check_third_it          = check_third_partition_helper.get_flagging_output_iterator(expected_third_it);

  // Needs to be device accessible
  c2h::device_vector<offset_t> num_selected_out{0, 0};
  offset_t* d_num_selected_out = thrust::raw_pointer_cast(num_selected_out.data());

  // Run test
  partition(
    in, check_first_it, check_second_it, check_third_it, d_num_selected_out, num_items, first_selector, second_selector);

  // Ensure that we created the correct output
  REQUIRE(num_selected_out[0] == expected_first);
  REQUIRE(num_selected_out[1] == expected_second);
  check_first_partition_helper.check_all_results_correct();
  check_second_partition_helper.check_all_results_correct();
  check_third_partition_helper.check_all_results_correct();
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}
