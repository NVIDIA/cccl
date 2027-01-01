// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_reduce.cuh>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/utility>

#include <cstdint>
#include <tuple>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_launch_helper.h"
#include "catch2_test_numeric_helpers.cuh"
#include "catch2_test_reduce_by_key.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <c2h/extended_types.h> // IWYU pragma: keep

DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::ReduceByKey, device_reduce_by_key);

// %PARAM% TEST_LAUNCH lid 0:1:2
// %PARAM% TEST_TYPES types 0:1:2:3

#if TEST_TYPES == 0
#  include <device_atomic_functions.h>
#endif // TEST_TYPES == 0

#if TEST_TYPES == 2
#  include <cuda/__cccl_config>

#  include <vector_types.h>
#endif // TEST_TYPES == 2

// List of types to test
using custom_t =
  c2h::custom_type_t<c2h::accumulateable_t,
                     c2h::equal_comparable_t,
                     c2h::lexicographical_less_comparable_t,
                     c2h::lexicographical_greater_comparable_t>;

#if TEST_TYPES == 0
using full_type_list = c2h::type_list<type_triple<std::uint8_t>, type_triple<std::int8_t, std::int32_t, custom_t>>;
#elif TEST_TYPES == 1
using full_type_list = c2h::type_list<type_triple<std::int32_t>, type_triple<std::int64_t>>;
#elif TEST_TYPES == 2
using full_type_list =
  c2h::type_list<type_triple<uchar3, uchar3, custom_t>,
                 type_triple<
#  if _CCCL_CTK_AT_LEAST(13, 0)
                   ulonglong4_16a
#  else // _CCCL_CTK_AT_LEAST(13, 0)
                   ulonglong4
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
                   >>;
#elif TEST_TYPES == 3
// clang-format off
using full_type_list = c2h::type_list<
type_triple<custom_t>
#if TEST_HALF_T()
, type_triple<half_t> // testing half
#endif // TEST_HALF_T()
#if TEST_BF_T()
, type_triple<bfloat16_t> // testing bf16
#endif // TEST_BF_T()
>;
// clang-format on
#endif

CUB_TEST("Device reduce-by-key works", "[by_key][reduce][device]", CUB_SMALL, full_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using params   = params_t<TestType>;
  using value_t  = typename params::item_t;
  using output_t = typename params::output_t;
  using key_t    = typename params::type_pair_t::key_t;
  using offset_t = uint32_t;

  constexpr offset_t min_items = 1;
  constexpr offset_t max_items = 1000000;

  // Number of items
  const offset_t num_items = GENERATE_COPY(
    take(2, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));
  INFO("Test num_items: " << num_items);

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

  SECTION("sum")
  {
    using op_t = cuda::std::plus<>;

    // Binary reduction operator
    auto reduction_op = unwrap_op(reference_extended_fp(values.d_items.data()), op_t{});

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
      unwrap_it(values.d_items.data()),
      unwrap_it(out_result.data()),
      num_unique_keys.data(),
      reduction_op,
      num_items,
      stream);

    // Verify result
    REQUIRE(num_segments == c2h::read_single(stream, num_unique_keys));
    REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
    REQUIRE_THAT_QUIET(out_unique_keys, c2h::Equals(stream, expected_keys));
  }

  SECTION("min")
  {
    using op_t = cuda::minimum<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
    compute_reduce_by_key_reference(
      values.h_items.cbegin(),
      offsets.h_items,
      op_t{},
      cuda::std::numeric_limits<value_t>::max(),
      expected_result.begin());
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
      unwrap_it(values.d_items.data()),
      unwrap_it(out_result.data()),
      num_unique_keys.data(),
      op_t{},
      num_items,
      stream);

    // Verify result
    REQUIRE(num_segments == c2h::read_single(stream, num_unique_keys));
    REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
    REQUIRE_THAT_QUIET(out_unique_keys, c2h::Equals(stream, expected_keys));
  }
}

// Keys must be compared as the input key type, not after a (lossy) conversion to the output key type
CUB_TEST_CASE("Device reduce-by-key compares keys before converting them to the output key type",
              "[by_key][reduce][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  // 1, 257 and 513 are all 1 when truncated to uint8_t, but differ as int
  const auto keys_in   = c2h::make_device_buffer<int>(stream, {1, 257, 513, 2, 2});
  const auto values_in = c2h::make_device_buffer<int>(stream, {1, 1, 1, 1, 1});
  const int num_items  = static_cast<int>(keys_in.size());

  auto keys_out        = c2h::make_device_buffer<std::uint8_t>(stream, num_items, cuda::no_init);
  auto values_out      = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
  auto num_unique_keys = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);
  device_reduce_by_key(
    keys_in.data(),
    keys_out.data(),
    values_in.data(),
    values_out.data(),
    num_unique_keys.data(),
    cuda::std::plus<>{},
    num_items,
    stream);

  REQUIRE(c2h::read_single(stream, num_unique_keys) == 4);
  const auto expected_keys   = c2h::make_host_buffer<std::uint8_t>(stream, {1, 1, 1, 2});
  const auto expected_values = c2h::make_host_buffer<int>(stream, {1, 1, 1, 2});
  check_reduce_by_key_prefix(stream, keys_out, expected_keys);
  check_reduce_by_key_prefix(stream, values_out, expected_values);
}

#if TEST_TYPES == 0
struct checked_argmin_op
{
  const int* data;
  std::int64_t num_items;
  unsigned int* oob_calls;

  __device__ std::int64_t operator()(std::int64_t a, std::int64_t b) const
  {
    if (a < 0 || a >= num_items || b < 0 || b >= num_items)
    {
      atomicAdd(oob_calls, 1u);
      return 0;
    }
    return data[a] <= data[b] ? a : b;
  }
};

struct argmin_op
{
  const int* data;

  __host__ __device__ std::int64_t operator()(std::int64_t a, std::int64_t b) const
  {
    return data[a] <= data[b] ? a : b;
  }
};

// Partial last tiles must initialize out-of-bounds value slots so the user reduction operator
// is never invoked on uninitialized values.
CUB_TEST_CASE("Device reduce-by-key does not invoke reduction op on uninitialized partial-tile values",
              "[by_key][reduce][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  const int num_items = GENERATE(1, 37, 1000, 5000);
  INFO("Test num_items: " << num_items);

  auto h_keys   = c2h::make_host_buffer<int>(stream, num_items, cuda::no_init);
  auto h_data   = c2h::make_host_buffer<int>(stream, num_items, cuda::no_init);
  auto h_values = c2h::make_host_buffer<std::int64_t>(stream, num_items, cuda::no_init);
  for (int i = 0; i < num_items; ++i)
  {
    h_keys[i]   = i / 7;
    h_data[i]   = (i * 7919) % 1000;
    h_values[i] = i;
  }

  const int expected_num_runs = (num_items + 6) / 7;
  auto expected_keys          = c2h::make_host_buffer<int>(stream, expected_num_runs, cuda::no_init);
  auto expected_aggregates    = c2h::make_host_buffer<std::int64_t>(stream, expected_num_runs, cuda::no_init);
  int run                     = 0;
  for (int i = 0; i < num_items;)
  {
    std::int64_t best = i;
    int j             = i + 1;
    for (; j < num_items && h_keys[j] == h_keys[i]; ++j)
    {
      if (h_data[j] < h_data[best])
      {
        best = j;
      }
    }
    expected_keys[run]       = h_keys[i];
    expected_aggregates[run] = best;
    ++run;
    i = j;
  }
  REQUIRE(run == expected_num_runs);

  const auto keys_in = c2h::make_device_buffer<int>(stream, cuda::std::as_const(h_keys));
  const auto data    = c2h::make_device_buffer<int>(stream, cuda::std::as_const(h_data));
  const auto vals_in = c2h::make_device_buffer<std::int64_t>(stream, cuda::std::as_const(h_values));

  auto keys_out        = c2h::make_device_buffer<int>(stream, num_items, cuda::no_init);
  auto aggs_out        = c2h::make_device_buffer<std::int64_t>(stream, num_items, cuda::no_init);
  auto num_unique_keys = c2h::make_device_buffer<int>(stream, 1, cuda::no_init);

  SECTION("checked bounds")
  {
    auto oob_calls = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
    device_reduce_by_key(
      keys_in.data(),
      keys_out.data(),
      vals_in.data(),
      aggs_out.data(),
      num_unique_keys.data(),
      checked_argmin_op{data.data(), static_cast<std::int64_t>(num_items), oob_calls.data()},
      num_items,
      stream);

    REQUIRE(c2h::read_single(stream, oob_calls) == 0u);
    REQUIRE(c2h::read_single(stream, num_unique_keys) == expected_num_runs);
    check_reduce_by_key_prefix(stream, keys_out, expected_keys);
    check_reduce_by_key_prefix(stream, aggs_out, expected_aggregates);
  }

  SECTION("direct indexing")
  {
    device_reduce_by_key(
      keys_in.data(),
      keys_out.data(),
      vals_in.data(),
      aggs_out.data(),
      num_unique_keys.data(),
      argmin_op{data.data()},
      num_items,
      stream);

    REQUIRE(c2h::read_single(stream, num_unique_keys) == expected_num_runs);
    check_reduce_by_key_prefix(stream, keys_out, expected_keys);
    check_reduce_by_key_prefix(stream, aggs_out, expected_aggregates);
  }
}
#endif // TEST_TYPES == 0
