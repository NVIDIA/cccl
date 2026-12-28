// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_scan.cuh>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/functional>

#include <cstdint>
#include <tuple>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_device_scan.cuh"
#include "catch2_test_launch_helper.h"
#include "catch2_test_scan_by_key.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::ExclusiveSumByKey, device_exclusive_sum_by_key);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::ExclusiveScanByKey, device_exclusive_scan_by_key);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveSumByKey, device_inclusive_sum_by_key);
DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveScanByKey, device_inclusive_scan_by_key);

// %PARAM% TEST_LAUNCH lid 0:1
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
                   ulonglong4_16a
#  else // _CCCL_CTK_AT_LEAST(13, 0)
                   ulonglong4,
                   ulonglong4
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
                   ,
                   std::uint8_t,
                   Mod2Equality>>;
#elif TEST_TYPES == 3
using full_type_list = c2h::type_list<type_quad<custom_t, custom_t, custom_t>>;
#endif

/**
 * @brief Input data generation mode
 */
enum class gen_data_t : int
{
  /// Uniform random data generation
  GEN_TYPE_RANDOM,
  /// Constant value as input data
  GEN_TYPE_CONST
};

CUB_TEST("Device scan works with fancy iterators", "[by_key][scan][device]", CUB_SMALL, full_type_list)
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

  // Generate segment keys and retain their host copy for the reference computation.
  auto keys = make_scan_by_key_keys<key_t>(
    stream, C2H_SEED(1), num_items, std::get<0>(seg_size_range), std::get<1>(seg_size_range));
  auto d_keys_it = keys.d_items.data();

  // Prepare input data
  value_t default_constant{};
  init_default_constant(default_constant);
  auto values_in_it = cuda::constant_iterator(default_constant);

  SECTION("inclusive sum")
  {
    using op_t = cuda::std::plus<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_inclusive_scan_by_key_reference(
      values_in_it, keys.h_items.data(), expected_result.data(), op_t{}, eq_op_t{}, num_items);

    // Run test
    auto out_values = c2h::make_device_buffer<output_t>(stream, num_items, cuda::no_init);
    device_inclusive_sum_by_key(d_keys_it, values_in_it, out_values.data(), num_items, eq_op_t{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));
  }

  SECTION("exclusive sum")
  {
    using op_t = cuda::std::plus<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_exclusive_scan_by_key_reference(
      values_in_it, keys.h_items.data(), expected_result.data(), op_t{}, eq_op_t{}, output_t{}, num_items);

    // Run test
    auto out_values = c2h::make_device_buffer<output_t>(stream, num_items, cuda::no_init);
    device_exclusive_sum_by_key(d_keys_it, values_in_it, out_values.data(), num_items, eq_op_t{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));
  }

  SECTION("inclusive scan")
  {
    using op_t = cuda::minimum<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_inclusive_scan_by_key_reference(
      values_in_it, keys.h_items.data(), expected_result.data(), op_t{}, eq_op_t{}, num_items);

    // Run test
    auto out_values = c2h::make_device_buffer<output_t>(stream, num_items, cuda::no_init);
    device_inclusive_scan_by_key(d_keys_it, values_in_it, out_values.data(), op_t{}, num_items, eq_op_t{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));
  }

  SECTION("exclusive scan")
  {
    using op_t = cuda::std::plus<>;

    // Scan operator
    auto scan_op = op_t{};

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
    compute_exclusive_scan_by_key_reference(
      values_in_it, keys.h_items.data(), expected_result.data(), scan_op, eq_op_t{}, output_t{}, num_items);

    // Run test
    auto out_values    = c2h::make_device_buffer<output_t>(stream, num_items, cuda::no_init);
    using init_value_t = value_t;
    device_exclusive_scan_by_key(
      d_keys_it, values_in_it, out_values.data(), scan_op, init_value_t{}, num_items, eq_op_t{}, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_values, c2h::Equals(stream, expected_result));
  }
}
