// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_find.cuh>

#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/memory.h>
#include <thrust/sort.h>
#include <thrust/tabulate.h>

#include <cuda/cmath>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include <cstddef>
#include <cstdint>

#include "catch2_large_problem_helper.cuh"
#include "catch2_test_device_reduce.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_allocation_failure.h>
#include <c2h/catch2_test_helper.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceFind::FindIf, find_if);
DECLARE_LAUNCH_WRAPPER(cub::DeviceFind::LowerBound, lower_bound);
DECLARE_LAUNCH_WRAPPER(cub::DeviceFind::UpperBound, upper_bound);

// List of types to test
using custom_t = c2h::custom_type_t<c2h::equal_comparable_t>;
using value_types =
  c2h::type_list<std::int8_t,
                 std::int16_t,
                 std::int32_t,
                 std::int64_t,
#if TEST_INT128()
                 __int128_t,
#endif // TEST_INT128()
                 custom_t>;
using offset_types = c2h::type_list<int32_t, int64_t>;

enum class gen_data_t
{
  GEN_TYPE_RANDOM, /// Uniform random data generation
  GEN_TYPE_CONST, /// Constant value as input data
};

template <typename OffsetT, typename InputIt, typename Predicate>
auto compute_find_if_reference(InputIt first, InputIt last, Predicate predicate) -> OffsetT
{
  const auto it = cuda::std::find_if(first, last, predicate); // not thrust::find_if because it will rely on cub::FindIf
  return static_cast<OffsetT>(cuda::std::distance(first, it));
}

CUB_TEST("Device find_if handles empty input", "[device][find_if]", CUB_SMALL)
{
  const auto input     = cuda::make_counting_iterator(0);
  const auto predicate = cuda::equal_to_value<int>{0};
  c2h::device_vector<int> output(1, -1);

  SECTION("contiguous output")
  {
    find_if(input, thrust::raw_pointer_cast(output.data()), predicate, 0);
    REQUIRE(output[0] == 0);
  }
  SECTION("contiguous input")
  {
    c2h::device_vector<int> device_input(1, 0);
    find_if(device_input.begin(), thrust::raw_pointer_cast(output.data()), predicate, 0);
    REQUIRE(output[0] == 0);
  }
  SECTION("transformed output")
  {
    const auto transformed = cuda::make_transform_output_iterator(output.begin(), cuda::std::negate{});
    find_if(input, transformed, predicate, 0);
    REQUIRE(output[0] == 0);
  }
}

CUB_TEST("Device find_if works", "[device][find_if]", CUB_SMALL, value_types, offset_types)
{
  using input_t  = c2h::get<0, TestType>;
  using offset_t = c2h::get<1, TestType>;

  constexpr offset_t min_items = 1;
  constexpr offset_t max_items = 10'000'000; // 10M items for reasonable test time
  // TODO(bgruber): test a value larger than UINT32

  // Generate the input sizes to test for
  const offset_t num_items =
    GENERATE_COPY(offset_t{1}, offset_t{100}, offset_t{5324}, max_items, take(5, random(min_items, max_items)));

  const gen_data_t data_gen_mode = GENERATE(gen_data_t::GEN_TYPE_RANDOM, gen_data_t::GEN_TYPE_CONST);
  const bool value_exists        = GENERATE(false, true);

  CAPTURE(c2h::type_name<input_t>(), c2h::type_name<offset_t>(), num_items, data_gen_mode, value_exists);

  constexpr bool is_custom_t = cuda::std::is_same_v<input_t, custom_t>;
  if constexpr (is_custom_t)
  {
    if (data_gen_mode == gen_data_t::GEN_TYPE_RANDOM && !value_exists)
    {
      //  min/max handling is not implemented for c2h::gen and custom_t, so we cannot pick a value that does not exist
      //  in the input sequence
      return;
    }
  }

  // Generate input data
  c2h::device_vector<input_t> in_items(num_items, thrust::default_init);
  if (data_gen_mode == gen_data_t::GEN_TYPE_RANDOM)
  {
    if constexpr (is_custom_t)
    {
      c2h::gen(C2H_SEED(1), in_items);
    }
    else
    {
      // omit the largest value from the random values so we have a value to that does not occur
      c2h::gen(C2H_SEED(1), in_items, input_t{0}, static_cast<input_t>(cuda::std::numeric_limits<input_t>::max() - 1));
    }
  }
  else
  {
    // fill with 1s
    input_t default_constant;
    init_default_constant(default_constant, 1);
    thrust::fill(c2h::device_policy, in_items.begin(), in_items.end(), default_constant);
  }
  auto d_in_it = thrust::raw_pointer_cast(in_items.data());

  using predice_t = cuda::equal_to_value<input_t>;
  input_t val_to_find{};

  // Generate test cases for both "found" and "not found" scenarios
  if (value_exists)
  {
    // take a random value from the input sequence
    val_to_find = in_items[GENERATE_COPY(take(1, random(offset_t{0}, num_items - 1)))];
  }
  else
  {
    // max value is neither in the random input and nor in the constant
    val_to_find = cuda::std::numeric_limits<input_t>::max();
  }

  const auto predicate = predice_t{val_to_find};

  SECTION("Generic find if case")
  {
    // Prepare verification data
    c2h::host_vector<input_t> host_items(in_items);
    const auto expected_result = compute_find_if_reference<offset_t>(host_items.begin(), host_items.end(), predicate);

    // Run test
    c2h::device_vector<offset_t> out_result(1, thrust::no_init);
    find_if(d_in_it, thrust::raw_pointer_cast(out_result.data()), predicate, num_items);
    REQUIRE(expected_result == out_result[0]);
  }

  SECTION("find_if works with thrust contiguous iterator")
  {
    // Prepare verification data
    c2h::host_vector<input_t> host_items(in_items);
    const auto expected = compute_find_if_reference<offset_t>(host_items.begin(), host_items.end(), predicate);

    // Run test
    c2h::device_vector<offset_t> out_result(1);
    find_if(in_items.begin(), out_result.begin(), predicate, num_items);
    REQUIRE(expected == out_result[0]);
  }

  SECTION("find_if works for unaligned input")
  {
    for (int offset = 1; offset < 4; ++offset)
    {
      if (num_items > offset)
      {
        // Prepare verification data
        c2h::host_vector<input_t> host_items(in_items);
        const auto expected =
          compute_find_if_reference<offset_t>(host_items.begin() + offset, host_items.end(), predicate);

        // Run test
        c2h::device_vector<offset_t> out_result(1, thrust::no_init);
        find_if(d_in_it + offset, thrust::raw_pointer_cast(out_result.data()), predicate, num_items - offset);
        REQUIRE(expected == out_result[0]);
      }
    }
  }
}

CUB_TEST("Device find_if works with non primitive iterator", "[device][find_if]", CUB_SMALL)
{
  using input_t  = int32_t;
  using offset_t = int32_t;

  constexpr offset_t min_items = 1;
  constexpr offset_t max_items = 10000000; // 10M items for reasonable test time

  const input_t val_to_find = static_cast<input_t>(GENERATE_COPY(take(1, random(min_items, max_items))));
  // Generate the input sizes to test for
  const offset_t num_items = GENERATE_COPY(
    take(1, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));

  CAPTURE(num_items, val_to_find);

  const auto expected_if_found = cuda::std::min(static_cast<offset_t>(val_to_find), num_items);

  // counting_iterator input
  const auto c_it = cuda::make_counting_iterator(input_t{0});
  {
    c2h::device_vector<offset_t> out_result(1, thrust::no_init);
    const auto predicate = cuda::equal_to_value<input_t>{val_to_find};
    find_if(c_it, thrust::raw_pointer_cast(out_result.data()), predicate, num_items);
    REQUIRE(expected_if_found == out_result[0]);
  }

  { // transform_iterator of counting_iterator input and thrust device_ptr output
    const auto t_it = cuda::make_transform_iterator(c_it, cuda::std::negate{});
    c2h::device_vector<offset_t> out_result(1, thrust::no_init);
    const auto predicate = cuda::equal_to_value<input_t>{-val_to_find};
    find_if(t_it, out_result.data(), predicate, num_items);
    REQUIRE(expected_if_found == out_result[0]);
  }

  { // counting_iterator input and transform_output_iterator output
    c2h::device_vector<offset_t> out_result(1, thrust::no_init);
    const auto predicate = cuda::equal_to_value<input_t>{val_to_find};
    const auto out_it    = cuda::make_transform_output_iterator(out_result.begin(), cuda::std::negate{});
    find_if(c_it, out_it, predicate, num_items);
    REQUIRE(-expected_if_found == out_result[0]);
  }
}

struct NotDefaultConstructible
{
  int value_;

  __host__ __device__ constexpr explicit NotDefaultConstructible(int value)
      : value_(value)
  {}

  __host__ __device__ friend constexpr bool
  operator==(const NotDefaultConstructible& lhs, const NotDefaultConstructible& rhs)
  {
    return lhs.value_ == rhs.value_;
  }
  __host__ __device__ friend constexpr bool
  operator!=(const NotDefaultConstructible& lhs, const NotDefaultConstructible& rhs)
  {
    return lhs.value_ != rhs.value_;
  }

  __host__ __device__ constexpr operator int() const noexcept
  {
    return value_;
  }
};

struct index_to_value
{
  __host__ __device__ NotDefaultConstructible operator()(int i)
  {
    return NotDefaultConstructible{i};
  }
};

static_assert(!cuda::std::is_default_constructible_v<NotDefaultConstructible>,
              "NotDefaultConstructible should not be default constructible");

CUB_TEST("Device find_if works with non default constructible types", "[device][find_if]", CUB_SMALL)
{
  using input_t  = NotDefaultConstructible;
  using offset_t = int;

  constexpr offset_t min_items = 1;
  constexpr offset_t max_items = 10'000; // 10k items for reasonable test time

  // Generate the input sizes to test for
  const offset_t num_items = GENERATE_COPY(
    take(1, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));
  const auto val_to_find = num_items - 1;

  CAPTURE(num_items, val_to_find);

  // raw device iterator to some device vector so that vectorized path is taken
  c2h::device_vector<input_t> d_vec(num_items, NotDefaultConstructible(0));

  // fill with arbitrary values dont use c2h gen because NotDefaultConstructible is not default constructible
  thrust::tabulate(c2h::device_policy, d_vec.begin(), d_vec.end(), index_to_value{});

  auto it = thrust::raw_pointer_cast(d_vec.data());
  c2h::device_vector<offset_t> out_result(1, thrust::no_init);
  const auto predicate = cuda::equal_to_value<NotDefaultConstructible>{NotDefaultConstructible{val_to_find}};
  find_if(it, thrust::raw_pointer_cast(out_result.data()), predicate, num_items);
  REQUIRE(val_to_find == out_result[0]);
}

// LowerBound / UpperBound tests (formerly in catch2_test_device_binary_search.cu)

using binary_search_types = c2h::type_list<std::uint8_t, std::int16_t, std::uint32_t, double>;

struct std_lower_bound_t
{
  template <typename RangeIteratorT, typename T, typename CompareOpT>
  RangeIteratorT operator()(RangeIteratorT first, RangeIteratorT last, const T& value, CompareOpT comp) const
  {
    return cuda::std::lower_bound(first, last, value, comp);
  }
} std_lower_bound;

struct std_upper_bound_t
{
  template <typename RangeIteratorT, typename T, typename CompareOpT>
  RangeIteratorT operator()(RangeIteratorT first, RangeIteratorT last, const T& value, CompareOpT comp) const
  {
    return cuda::std::upper_bound(first, last, value, comp);
  }
} std_upper_bound;

template <typename Value, typename Variant, typename HostVariant, typename CompareOp = cuda::std::less<Value>>
void test_vectorized(Variant variant, HostVariant host_variant, std::size_t num_items = 7492, CompareOp compare_op = {})
{
  c2h::device_vector<Value> target_values_d(num_items / 100, thrust::default_init);
  c2h::gen(C2H_SEED(1), target_values_d);

  c2h::device_vector<Value> values_d(num_items + target_values_d.size(), thrust::default_init);
  c2h::gen(C2H_SEED(1), values_d);

  thrust::copy(c2h::device_policy, target_values_d.begin(), target_values_d.end(), values_d.begin());
  thrust::sort(c2h::device_policy, values_d.begin(), values_d.end(), compare_op);

  using Result = std::ptrdiff_t;
  c2h::device_vector<Result> offsets_d(target_values_d.size(), thrust::default_init);
  variant(thrust::raw_pointer_cast(values_d.data()),
          num_items,
          thrust::raw_pointer_cast(target_values_d.data()),
          target_values_d.size(),
          thrust::raw_pointer_cast(offsets_d.data()),
          compare_op);

  c2h::host_vector<Value> target_values_h = target_values_d;
  c2h::host_vector<Value> values_h        = values_d;

  const c2h::host_vector<Result> offsets_h = offsets_d;

  c2h::host_vector<std::ptrdiff_t> offsets_ref(offsets_h.size(), thrust::default_init);

  for (auto i = 0u; i < target_values_h.size(); ++i)
  {
    offsets_ref[i] =
      host_variant(values_h.data(), values_h.data() + num_items, target_values_h[i], compare_op) - values_h.data();
  }

  CHECK(offsets_ref == offsets_h);
}

CUB_TEST("DeviceFind::LowerBound works", "[find][device][binary-search]", CUB_SMALL, binary_search_types)
{
  using value_type = c2h::get<0, TestType>;
  test_vectorized<value_type>(lower_bound, std_lower_bound);
}

CUB_TEST("DeviceFind::UpperBound works", "[find][device][binary-search]", CUB_SMALL, binary_search_types)
{
  using value_type = c2h::get<0, TestType>;
  test_vectorized<value_type>(upper_bound, std_upper_bound);
}

// The large tests compute the range and the searched values from the index, so the expected offsets are known and
// the device can check them. A host reference needs a host copy of the range and one host search per searched value.

// Item `i` of the sorted range: the values 0 to 127 in runs of equal length
struct index_to_sorted_value_op
{
  std::int64_t num_items;

  __host__ __device__ auto operator()(std::int64_t i) const -> char
  {
    return static_cast<char>(i * 128 / num_items);
  }
};

// Searched value `i`: the values 0 to 127, repeated
struct index_to_searched_value_op
{
  __host__ __device__ auto operator()(std::int64_t i) const -> char
  {
    return static_cast<char>(i % 128);
  }
};

// Bound of searched value `i`: the number of range items below it (lower bound) or not above it (upper bound)
struct index_to_expected_bound_op
{
  std::int64_t num_items;
  bool is_upper;

  __host__ __device__ auto operator()(std::int64_t i) const -> std::ptrdiff_t
  {
    const std::int64_t num_values = (i % 128) + (is_upper ? 1 : 0);
    return static_cast<std::ptrdiff_t>(cuda::ceil_div(num_values * num_items, 128));
  }
};

template <typename Variant>
void test_large(Variant variant, std::int64_t num_items, bool is_upper)
{
  CAPTURE(num_items);

  const auto values_it = detail::make_counting_transform_iterator(std::int64_t{0}, index_to_sorted_value_op{num_items});
  const auto target_values_it = detail::make_counting_transform_iterator(std::int64_t{0}, index_to_searched_value_op{});
  const c2h::device_vector<char> values_d(values_it, values_it + num_items);
  const c2h::device_vector<char> target_values_d(target_values_it, target_values_it + (num_items / 100));

  c2h::device_vector<std::ptrdiff_t> offsets_d(target_values_d.size(), thrust::no_init);
  variant(thrust::raw_pointer_cast(values_d.data()),
          static_cast<std::size_t>(num_items),
          thrust::raw_pointer_cast(target_values_d.data()),
          target_values_d.size(),
          thrust::raw_pointer_cast(offsets_d.data()),
          cuda::std::less<char>{});

  const auto expected_offsets =
    detail::make_counting_transform_iterator(std::int64_t{0}, index_to_expected_bound_op{num_items, is_upper});
  CHECK(thrust::equal(c2h::device_policy, offsets_d.begin(), offsets_d.end(), expected_offsets));
}

// this test exceeds 4GiB of memory and the range of 32-bit integers
CUB_TEST("DeviceFind::LowerBound really large input",
         "[find][device][binary-search][skip-cs-racecheck][skip-cs-initcheck][skip-cs-synccheck]",
         CUB_LARGE)
{
  try
  {
    constexpr bool is_upper = false;
    test_large(lower_bound, std::int64_t{1} << GENERATE(30, 31, 32, 33), is_upper);
  }
  catch (...)
  {
    c2h::skip_if_allocation_failure();
  }
}

// this test exceeds 4GiB of memory and the range of 32-bit integers
CUB_TEST("DeviceFind::UpperBound really large input",
         "[find][device][binary-search][skip-cs-racecheck][skip-cs-initcheck][skip-cs-synccheck]",
         CUB_LARGE)
{
  try
  {
    constexpr bool is_upper = true;
    test_large(upper_bound, std::int64_t{1} << GENERATE(30, 31, 32, 33), is_upper);
  }
  catch (...)
  {
    c2h::skip_if_allocation_failure();
  }
}
