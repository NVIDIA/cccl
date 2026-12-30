// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_reduce.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/__cccl_config>
#include <cuda/functional>
#include <cuda/std/__bit/bit_cast.h> // IWYU pragma: keep
#include <cuda/std/functional>
#include <cuda/std/limits>

#include <cstddef> // IWYU pragma: keep
#include <cstdint>
#include <tuple>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/custom_type.h>
#include <c2h/extended_types.h> // IWYU pragma: keep
#include <c2h/vector_generators.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::ReduceByKey, device_reduce_by_key);

// %PARAM% TEST_LAUNCH lid 0:1:2
// %PARAM% TEST_TYPES types 0:1:2:3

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

  // Generate input segments
  const c2h::device_vector<offset_t> segment_offsets = c2h::gen_uniform_offsets<offset_t>(
    C2H_SEED(1), num_items, std::get<0>(seg_size_range), std::get<1>(seg_size_range));

  // Get array of keys from segment offsets
  const offset_t num_segments = static_cast<offset_t>(segment_offsets.size() - 1);
  c2h::device_vector<key_t> segment_keys(num_items);
  c2h::init_key_segments(segment_offsets, segment_keys);
  auto d_keys_it = thrust::raw_pointer_cast(segment_keys.data());

  // Generate input data
  c2h::device_vector<value_t> in_values(num_items);
  c2h::gen(C2H_SEED(2), in_values);
  auto d_values_it = thrust::raw_pointer_cast(in_values.data());

  SECTION("sum")
  {
    using op_t = cuda::std::plus<>;

    // Binary reduction operator
    auto reduction_op = unwrap_op(reference_extended_fp(d_values_it), op_t{});

    // Prepare verification data
    using accum_t = cuda::std::__accumulator_t<op_t, value_t, output_t>;
    c2h::host_vector<output_t> expected_result(num_segments);
    compute_segmented_problem_reference(in_values, segment_offsets, reduction_op, accum_t{}, expected_result.begin());
    const c2h::host_vector<key_t> expected_keys = compute_unique_keys_reference(segment_keys);

    // Run test
    c2h::device_vector<offset_t> num_unique_keys(1);
    c2h::device_vector<key_t> out_unique_keys(num_segments);
    c2h::device_vector<output_t> out_result(num_segments);
    auto d_out_it      = thrust::raw_pointer_cast(out_result.data());
    auto d_keys_out_it = thrust::raw_pointer_cast(out_unique_keys.data());
    device_reduce_by_key(
      d_keys_it,
      d_keys_out_it,
      unwrap_it(d_values_it),
      unwrap_it(d_out_it),
      thrust::raw_pointer_cast(num_unique_keys.data()),
      reduction_op,
      num_items);

    // Verify result
    REQUIRE(num_segments == num_unique_keys[0]);
    REQUIRE(expected_result == out_result);
    REQUIRE(expected_keys == out_unique_keys);
  }

  SECTION("min")
  {
    using op_t = cuda::minimum<>;

    // Prepare verification data
    c2h::host_vector<output_t> expected_result(num_segments);
    compute_segmented_problem_reference(
      in_values, segment_offsets, op_t{}, cuda::std::numeric_limits<value_t>::max(), expected_result.begin());
    const c2h::host_vector<key_t> expected_keys = compute_unique_keys_reference(segment_keys);

    // Run test
    c2h::device_vector<offset_t> num_unique_keys(1);
    c2h::device_vector<key_t> out_unique_keys(num_segments);
    c2h::device_vector<output_t> out_result(num_segments);
    auto d_result_out_it = thrust::raw_pointer_cast(out_result.data());
    auto d_keys_out_it   = thrust::raw_pointer_cast(out_unique_keys.data());
    device_reduce_by_key(
      d_keys_it,
      d_keys_out_it,
      unwrap_it(d_values_it),
      unwrap_it(d_result_out_it),
      thrust::raw_pointer_cast(num_unique_keys.data()),
      op_t{},
      num_items);

    // Verify result
    REQUIRE(num_segments == num_unique_keys[0]);
    REQUIRE(expected_result == out_result);
    REQUIRE(expected_keys == out_unique_keys);
  }
}

// Keys must be compared as the input key type, not after a (lossy) conversion to the output key type
CUB_TEST_CASE("Device reduce-by-key compares keys before converting them to the output key type",
              "[by_key][reduce][device]",
              CUB_SMALL)
{
  // 1, 257 and 513 are all 1 when truncated to uint8_t, but differ as int
  const c2h::device_vector<int> keys_in{1, 257, 513, 2, 2};
  const c2h::device_vector<int> values_in{1, 1, 1, 1, 1};
  const int num_items = static_cast<int>(keys_in.size());

  c2h::device_vector<std::uint8_t> keys_out(num_items, thrust::no_init);
  c2h::device_vector<int> values_out(num_items, thrust::no_init);
  c2h::device_vector<int> num_unique_keys(1);
  device_reduce_by_key(
    thrust::raw_pointer_cast(keys_in.data()),
    thrust::raw_pointer_cast(keys_out.data()),
    thrust::raw_pointer_cast(values_in.data()),
    thrust::raw_pointer_cast(values_out.data()),
    thrust::raw_pointer_cast(num_unique_keys.data()),
    cuda::std::plus<>{},
    num_items);

  REQUIRE(num_unique_keys[0] == 4);
  keys_out.resize(4);
  values_out.resize(4);
  REQUIRE(keys_out == c2h::device_vector<std::uint8_t>{1, 1, 1, 2});
  REQUIRE(values_out == c2h::device_vector<int>{1, 1, 1, 2});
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
  const int num_items = GENERATE(1, 37, 1000, 5000);
  INFO("Test num_items: " << num_items);

  c2h::host_vector<int> h_keys(num_items, thrust::no_init);
  c2h::host_vector<int> h_data(num_items, thrust::no_init);
  c2h::host_vector<std::int64_t> h_values(num_items, thrust::no_init);
  for (int i = 0; i < num_items; ++i)
  {
    h_keys[i]   = i / 7;
    h_data[i]   = (i * 7919) % 1000;
    h_values[i] = i;
  }

  c2h::host_vector<int> expected_keys;
  c2h::host_vector<std::int64_t> expected_aggregates;
  expected_keys.reserve((num_items + 6) / 7);
  expected_aggregates.reserve((num_items + 6) / 7);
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
    expected_keys.push_back(h_keys[i]);
    expected_aggregates.push_back(best);
    i = j;
  }
  const int expected_num_runs = static_cast<int>(expected_keys.size());

  const c2h::device_vector<int> keys_in          = h_keys;
  const c2h::device_vector<int> data             = h_data;
  const c2h::device_vector<std::int64_t> vals_in = h_values;

  c2h::device_vector<int> keys_out(num_items, thrust::no_init);
  c2h::device_vector<std::int64_t> aggs_out(num_items, thrust::no_init);
  c2h::device_vector<int> num_unique_keys(1);

  SECTION("checked bounds")
  {
    c2h::device_vector<unsigned int> oob_calls(1, 0u);
    device_reduce_by_key(
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      thrust::raw_pointer_cast(vals_in.data()),
      thrust::raw_pointer_cast(aggs_out.data()),
      thrust::raw_pointer_cast(num_unique_keys.data()),
      checked_argmin_op{thrust::raw_pointer_cast(data.data()),
                        static_cast<std::int64_t>(num_items),
                        thrust::raw_pointer_cast(oob_calls.data())},
      num_items);

    REQUIRE(oob_calls[0] == 0u);
    REQUIRE(num_unique_keys[0] == expected_num_runs);
    keys_out.resize(expected_num_runs);
    aggs_out.resize(expected_num_runs);
    REQUIRE(keys_out == expected_keys);
    REQUIRE(aggs_out == expected_aggregates);
  }

  SECTION("direct indexing")
  {
    device_reduce_by_key(
      thrust::raw_pointer_cast(keys_in.data()),
      thrust::raw_pointer_cast(keys_out.data()),
      thrust::raw_pointer_cast(vals_in.data()),
      thrust::raw_pointer_cast(aggs_out.data()),
      thrust::raw_pointer_cast(num_unique_keys.data()),
      argmin_op{thrust::raw_pointer_cast(data.data())},
      num_items);

    REQUIRE(num_unique_keys[0] == expected_num_runs);
    keys_out.resize(expected_num_runs);
    aggs_out.resize(expected_num_runs);
    REQUIRE(keys_out == expected_keys);
    REQUIRE(aggs_out == expected_aggregates);
  }
}
#endif // TEST_TYPES == 0

#if TEST_LAUNCH == 0 && TEST_TYPES == 0
CUB_TEST_CASE("Device reduce-by-key is run-to-run deterministic for fp64 sums", "[by_key][reduce][device]", CUB_SMALL)
{
  // Span several waves of tiles so that the unfixed lookback grouping can vary on large GPUs.
  constexpr int num_items       = 262'144;
  constexpr int long_run        = 200'000;
  constexpr int short_run       = 64;
  constexpr int num_repetitions = 10;
  constexpr int num_runs        = 1 + ((num_items - long_run + short_run - 1) / short_run);

  c2h::host_vector<std::uint64_t> keys(num_items);

  for (int i = 0; i < num_items; ++i)
  {
    keys[i] = i < long_run ? 0 : 1 + ((i - long_run) / short_run);
  }

  c2h::device_vector<std::uint64_t> keys_in = keys;
  c2h::device_vector<double> values_in(num_items);
  c2h::gen(C2H_SEED(2), values_in, -1e-2, 1e-2);
  c2h::device_vector<std::uint64_t> unique_out(num_runs);
  c2h::device_vector<double> aggregates_out(num_runs);
  c2h::device_vector<int> num_runs_out(1);

  const auto d_keys_in        = thrust::raw_pointer_cast(keys_in.data());
  const auto d_values_in      = thrust::raw_pointer_cast(values_in.data());
  const auto d_unique_out     = thrust::raw_pointer_cast(unique_out.data());
  const auto d_aggregates_out = thrust::raw_pointer_cast(aggregates_out.data());
  const auto d_num_runs_out   = thrust::raw_pointer_cast(num_runs_out.data());

  std::size_t temp_storage_bytes{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceReduce::ReduceByKey(
      nullptr,
      temp_storage_bytes,
      d_keys_in,
      d_unique_out,
      d_values_in,
      d_aggregates_out,
      d_num_runs_out,
      cuda::std::plus{},
      num_items));
  c2h::device_vector<std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  const auto d_temp_storage = thrust::raw_pointer_cast(temp_storage.data());

  c2h::host_vector<std::uint64_t> expected_keys;
  c2h::host_vector<std::uint64_t> expected_aggregates;
  for (int repetition = 0; repetition < num_repetitions; ++repetition)
  {
    REQUIRE(cudaSuccess == cudaMemset(d_aggregates_out, 0xee, num_runs * sizeof(double)));
    REQUIRE(
      cudaSuccess
      == cub::DeviceReduce::ReduceByKey(
        d_temp_storage,
        temp_storage_bytes,
        d_keys_in,
        d_unique_out,
        d_values_in,
        d_aggregates_out,
        d_num_runs_out,
        cuda::std::plus{},
        num_items));

    REQUIRE(num_runs_out[0] == num_runs);
    const c2h::host_vector<std::uint64_t> result_keys = unique_out;
    const c2h::host_vector<double> result_aggregates  = aggregates_out;
    c2h::host_vector<std::uint64_t> result_bits(num_runs);
    for (int run = 0; run < num_runs; ++run)
    {
      result_bits[run] = cuda::std::bit_cast<std::uint64_t>(result_aggregates[run]);
    }
    if (repetition == 0)
    {
      expected_keys       = result_keys;
      expected_aggregates = result_bits;
    }
    else
    {
      REQUIRE(result_keys == expected_keys);
      REQUIRE(result_bits == expected_aggregates);
    }
  }
}
#endif // TEST_LAUNCH == 0 && TEST_TYPES == 0
