// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_scan.cuh>

#include <cuda/__algorithm/copy.h>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/std/functional>
#include <cuda/std/limits>

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_device_scan.cuh"
#include "catch2_test_launch_helper.h"
#include "catch2_test_numeric_helpers.cuh"
#include "catch2_test_scan_by_key.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <c2h/extended_types.h> // IWYU pragma: keep

DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::ExclusiveSumByKey, device_exclusive_sum_by_key);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::ExclusiveScanByKey, device_exclusive_scan_by_key);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveSumByKey, device_inclusive_sum_by_key);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveScanByKey, device_inclusive_scan_by_key);

// %PARAM% TEST_LAUNCH lid 0:1:2
// %PARAM% TEST_TYPES types 0:1:2:3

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

// type_quad's parameters and defaults:
// type_quad<value_in_t, value_out_t=value_in_t, key_t=int32_t, equality_op_t=cuda::std::equal_to<>>
#if TEST_TYPES == 0
using full_type_list = c2h::type_list<type_quad<std::uint8_t, std::int32_t, float>,
                                      type_quad<std::int8_t, std::int8_t, std::int32_t, Mod2Equality>>;
#elif TEST_TYPES == 1
using full_type_list = c2h::type_list<type_quad<std::int32_t>, type_quad<std::uint64_t>>;
#elif TEST_TYPES == 2
using full_type_list =
  c2h::type_list<type_quad<uchar3, uchar3, custom_t>,
                 type_quad<
#  if _CCCL_CTK_AT_LEAST(13, 0)
                   ulonglong4_16a,
                   ulonglong4_16a,
#  else // _CCCL_CTK_AT_LEAST(13, 0)
                   ulonglong4,
                   ulonglong4,
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
                   std::uint8_t,
                   Mod2Equality>>;
#elif TEST_TYPES == 3
// clang-format off
using full_type_list = c2h::type_list<
type_quad<custom_t, custom_t, custom_t>
#if TEST_HALF_T()
, type_quad<half_t> // testing half
#endif // TEST_HALF_T()
#if TEST_BF_T()
, type_quad<bfloat16_t> // testing bf16
#endif // TEST_BF_T()
>;
// clang-format on
#endif

CUB_TEST("Device scan works with all device interfaces", "[by_key][scan][device]", CUB_SMALL, full_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using params   = params_t<TestType>;
  using key_t    = typename params::type_pair_t::key_t;
  using value_t  = typename params::item_t;
  using output_t = typename params::output_t;
  using offset_t = std::uint32_t;
  using eq_op_t  = typename params::type_pair_t::eq_op_t;

  constexpr offset_t min_items = 1;
  constexpr offset_t max_items = 1000000;

  // Generate the input sizes to test for
  // Use c2h::adjust_seed_count to reduce runtime on sanitizers.
  const offset_t num_items = GENERATE_COPY(
    take(c2h::adjust_seed_count(2), random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));
  INFO("Test num_items: " << num_items);

  // Range of segment sizes to generate (a segment is a series of consecutive equal keys)
  const std::tuple<offset_t, offset_t> seg_size_range =
    GENERATE_COPY(table<offset_t, offset_t>({{1, 1}, {1, num_items}, {num_items, num_items}}));
  INFO("Test seg_size_range: [" << std::get<0>(seg_size_range) << ", " << std::get<1>(seg_size_range) << "]");

  // Generate segment keys and retain their host copy for the reference computation.
  auto keys = make_scan_by_key_keys<key_t>(
    stream, C2H_SEED(1), num_items, std::get<0>(seg_size_range), std::get<1>(seg_size_range));
  auto d_keys_it = keys.d_items.data();

  // Generate input data
  auto values = c2h::gen_buffers<value_t>(stream, C2H_SEED(2), num_items, cuda::std::numeric_limits<value_t>::min());
  auto d_values_it = values.d_items.data();

// Skip DeviceScan::InclusiveSum and DeviceScan::ExclusiveSum tests for extended floating-point
// types because of unbounded epsilon due to pseudo associativity of the addition operation over
// floating point numbers
#if TEST_TYPES != 3
  SECTION("inclusive sum")
  {
    using op_t = cuda::std::plus<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_inclusive_scan_by_key_reference(
      values.h_items.cbegin(), keys.h_items.cbegin(), expected_result.begin(), op_t{}, eq_op_t{}, num_items);

    // Run test
    auto out_values = c2h::make_device_buffer<output_t>(stream, num_items, cuda::no_init);
    device_inclusive_sum_by_key(d_keys_it, d_values_it, out_values.data(), num_items, eq_op_t{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));

    // Run test in-place
    if constexpr (std::is_same_v<value_t, output_t>)
    {
      // Copy the input to the output buffer to preserve the original values for subsequent checks.
      cuda::copy_bytes(stream, values.d_items, out_values);
      auto values_in_out_it = out_values.data();
      device_inclusive_sum_by_key(d_keys_it, values_in_out_it, values_in_out_it, num_items, eq_op_t{}, stream);

      // Verify result
      REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));
    }
  }

  SECTION("exclusive sum")
  {
    using op_t = cuda::std::plus<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_exclusive_scan_by_key_reference(
      values.h_items.cbegin(), keys.h_items.cbegin(), expected_result.begin(), op_t{}, eq_op_t{}, output_t{}, num_items);

    // Run test
    auto out_values = c2h::make_device_buffer<output_t>(stream, num_items, cuda::no_init);
    device_exclusive_sum_by_key(d_keys_it, d_values_it, out_values.data(), num_items, eq_op_t{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));

    // Run test in-place
    if constexpr (std::is_same_v<value_t, output_t>)
    {
      // Copy the input to the output buffer to preserve the original values for subsequent checks.
      cuda::copy_bytes(stream, values.d_items, out_values);
      device_exclusive_sum_by_key(d_keys_it, out_values.data(), out_values.data(), num_items, eq_op_t{}, stream);

      // Verify result
      REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));
    }
  }
#endif

  SECTION("inclusive scan")
  {
    using op_t = cuda::minimum<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_inclusive_scan_by_key_reference(
      values.h_items.cbegin(), keys.h_items.cbegin(), expected_result.begin(), op_t{}, eq_op_t{}, num_items);

    // Run test
    auto out_values = c2h::make_device_buffer<output_t>(stream, num_items, cuda::no_init);
    device_inclusive_scan_by_key(
      d_keys_it, unwrap_it(d_values_it), unwrap_it(out_values.data()), op_t{}, num_items, eq_op_t{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));

    // Run test in-place
    if constexpr (std::is_same_v<value_t, output_t>)
    {
      // Copy the input to the output buffer to preserve the original values for subsequent checks.
      cuda::copy_bytes(stream, values.d_items, out_values);
      auto values_in_out_it = unwrap_it(out_values.data());
      device_inclusive_scan_by_key(d_keys_it, values_in_out_it, values_in_out_it, op_t{}, num_items, eq_op_t{}, stream);

      // Verify result
      REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));
    }
  }

  SECTION("exclusive scan")
  {
    using op_t = cuda::std::plus<>;

    // Scan operator
    auto scan_op = unwrap_op(reference_extended_fp(d_values_it), op_t{});

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_exclusive_scan_by_key_reference(
      values.h_items.cbegin(),
      keys.h_items.cbegin(),
      expected_result.begin(),
      scan_op,
      eq_op_t{},
      output_t{},
      num_items);

    // Run test
    auto out_values    = c2h::make_device_buffer<output_t>(stream, num_items, cuda::no_init);
    using init_value_t = unwrap_value_t<output_t>;
    device_exclusive_scan_by_key(
      d_keys_it,
      unwrap_it(d_values_it),
      unwrap_it(out_values.data()),
      scan_op,
      init_value_t{},
      num_items,
      eq_op_t{},
      stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));

    // Run test in-place
    if constexpr (std::is_same_v<value_t, output_t>)
    {
      // Copy the input to the output buffer to preserve the original values for subsequent checks.
      cuda::copy_bytes(stream, values.d_items, out_values);
      auto values_in_out_it = unwrap_it(out_values.data());
      device_exclusive_scan_by_key(
        d_keys_it, values_in_out_it, values_in_out_it, scan_op, init_value_t{}, num_items, eq_op_t{}, stream);

      // Verify result
      REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));
    }
  }
}

#if TEST_TYPES == 0
using key_alias_type_list = c2h::type_list<std::uint8_t>;
#elif TEST_TYPES == 1
using key_alias_type_list = c2h::type_list<std::int32_t>;
#elif TEST_TYPES == 2
using key_alias_type_list = c2h::type_list<float>;
#elif TEST_TYPES == 3
using key_alias_type_list = c2h::type_list<custom_t>;
#endif

CUB_TEST("Device scan works when memory for keys and results alias one another",
         "[by_key][scan][device]",
         CUB_SMALL,
         key_alias_type_list)
{
  const auto stream = c2h::make_current_device_stream();

  using key_t    = typename c2h::get<0, TestType>;
  using value_t  = key_t;
  using output_t = key_t;
  using offset_t = std::uint32_t;

  constexpr offset_t min_items = 1;
  constexpr offset_t max_items = 1000000;

  // Generate the input sizes to test for
  // Use c2h::adjust_seed_count to reduce runtime on sanitizers.
  const offset_t num_items = GENERATE_COPY(
    take(c2h::adjust_seed_count(2), random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));
  INFO("Test num_items: " << num_items);

  // Range of segment sizes to generate (a segment is a series of consecutive equal keys)
  const std::tuple<offset_t, offset_t> seg_size_range =
    GENERATE_COPY(table<offset_t, offset_t>({{1, 1}, {1, num_items}, {num_items, num_items}}));
  INFO("Test seg_size_range: [" << std::get<0>(seg_size_range) << ", " << std::get<1>(seg_size_range) << "]");

  // Generate segment keys and retain their host copy for the reference computation.
  auto keys = make_scan_by_key_keys<key_t>(
    stream, C2H_SEED(1), num_items, std::get<0>(seg_size_range), std::get<1>(seg_size_range));
  auto d_keys_it = keys.d_items.data();

  // Generate input data
  auto values = c2h::gen_buffers<value_t>(stream, C2H_SEED(2), num_items, cuda::std::numeric_limits<value_t>::min());
  auto d_values_it = values.d_items.data();

  SECTION("inclusive sum")
  {
    using op_t = cuda::std::plus<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_inclusive_scan_by_key_reference(
      values.h_items.cbegin(),
      keys.h_items.cbegin(),
      expected_result.begin(),
      op_t{},
      cuda::std::equal_to<>{},
      num_items);

    // Run test
    auto d_values_out_it = d_keys_it;
    device_inclusive_sum_by_key(d_keys_it, d_values_it, d_values_out_it, num_items, cuda::std::equal_to<>{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(keys.d_items, c2h::Equals(stream, expected_result));
  }

  SECTION("exclusive sum")
  {
    using op_t = cuda::std::plus<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_exclusive_scan_by_key_reference(
      values.h_items.cbegin(),
      keys.h_items.cbegin(),
      expected_result.begin(),
      op_t{},
      cuda::std::equal_to<>{},
      output_t{},
      num_items);

    // Run test
    auto d_values_out_it = d_keys_it;
    device_exclusive_sum_by_key(d_keys_it, d_values_it, d_values_out_it, num_items, cuda::std::equal_to<>{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(keys.d_items, c2h::Equals(stream, expected_result));
  }

  SECTION("inclusive scan")
  {
    using op_t = cuda::minimum<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_inclusive_scan_by_key_reference(
      values.h_items.cbegin(),
      keys.h_items.cbegin(),
      expected_result.begin(),
      op_t{},
      cuda::std::equal_to<>{},
      num_items);

    // Run test
    auto d_values_out_it = d_keys_it;
    device_inclusive_scan_by_key(
      d_keys_it, d_values_it, d_values_out_it, op_t{}, num_items, cuda::std::equal_to<>{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(keys.d_items, c2h::Equals(stream, expected_result));
  }

  SECTION("exclusive scan")
  {
    using op_t = cuda::std::plus<>;

    // Scan operator
    auto scan_op = op_t{};

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_exclusive_scan_by_key_reference(
      values.h_items.cbegin(),
      keys.h_items.cbegin(),
      expected_result.begin(),
      scan_op,
      cuda::std::equal_to<>{},
      output_t{},
      num_items);

    // Run test
    auto d_values_out_it = d_keys_it;
    using init_value_t   = value_t;
    device_exclusive_scan_by_key(
      d_keys_it, d_values_it, d_values_out_it, scan_op, init_value_t{}, num_items, cuda::std::equal_to<>{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(keys.d_items, c2h::Equals(stream, expected_result));
  }
}
