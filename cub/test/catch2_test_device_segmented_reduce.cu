// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/it_traits.cuh>
#include <cub/detail/key_value_pair.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cub/device/dispatch/kernels/kernel_reduce.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <array>
#include <cstdint>
#include <tuple>

#include "catch2_test_device_reduce.cuh"
#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/custom_type.h>
#include <c2h/device_and_stream.h>
#include <c2h/extended_types.h> // IWYU pragma: keep

// Print the 8-bit values in the two ArgMin/ArgMax result types as integers in matcher diagnostics.
CUB_NAMESPACE_BEGIN
inline auto CoutCast(const KeyValuePair<int, unsigned char>& result) -> ::cuda::std::pair<int, int>
{
  return {result.key, ::CoutCast(result.value)};
}
CUB_NAMESPACE_END

_CCCL_BEGIN_NAMESPACE_CUDA_STD
inline auto CoutCast(const pair<int, unsigned char>& result) -> pair<int, int>
{
  return {result.first, ::CoutCast(result.second)};
}
_CCCL_END_NAMESPACE_CUDA_STD

DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Reduce, device_segmented_reduce);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Sum, device_segmented_sum);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Min, device_segmented_min);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::ArgMin, device_segmented_arg_min);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::Max, device_segmented_max);
DECLARE_LAUNCH_WRAPPER(cub::DeviceSegmentedReduce::ArgMax, device_segmented_arg_max);

// %PARAM% TEST_LAUNCH lid 0:1:2
// %PARAM% TEST_TYPES types 0:1:2:3

// List of types to test
using custom_t =
  c2h::custom_type_t<c2h::accumulateable_t,
                     c2h::equal_comparable_t,
                     c2h::lexicographical_less_comparable_t,
                     c2h::lexicographical_greater_comparable_t>;

#if TEST_TYPES == 0
using full_type_list = c2h::type_list<type_pair<std::uint8_t>, type_pair<std::int8_t, std::int32_t>>;
#elif TEST_TYPES == 1
using full_type_list = c2h::type_list<type_pair<std::int32_t>, type_pair<std::int64_t>>;
#elif TEST_TYPES == 2
using full_type_list =
  c2h::type_list<type_pair<uchar3>,
                 type_pair<
#  if _CCCL_CTK_AT_LEAST(13, 0)
                   ulonglong4_16a
#  else // _CCCL_CTK_AT_LEAST(13, 0)
                   ulonglong4
#  endif // _CCCL_CTK_AT_LEAST(13, 0)
                   >>;
#elif TEST_TYPES == 3
// clang-format off
using full_type_list = c2h::type_list<
type_pair<custom_t>
#if TEST_HALF_T()
, type_pair<half_t> // testing half
#endif // TEST_HALF_T()
#if TEST_BF_T()
, type_pair<bfloat16_t> // testing bf16
#endif // TEST_BF_T()
>;
// clang-format on
#endif

using offsets = c2h::type_list<std::int32_t, std::uint32_t>;

CUB_TEST(
  "Device reduce works with all device interfaces", "[segmented][reduce][device]", CUB_SMALL, full_type_list, offsets)
{
  using type_pair_t = typename c2h::get<0, TestType>;
  using input_t     = typename type_pair_t::input_t;
  using output_t    = typename type_pair_t::output_t;
  using offset_t    = typename c2h::get<1, TestType>;

  constexpr int min_items = 1;
  constexpr int max_items = 1000000;

  // Number of items
  // Use c2h::adjust_seed_count to reduce runtime on sanitizers.
  const int num_items = GENERATE_COPY(
    take(c2h::adjust_seed_count(2), random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));
  INFO("Test num_items: " << num_items);

  // Range of segment sizes to generate
  // Note that the segment range [0, 1] may also include one last segment with more than 1 items
  const std::tuple<offset_t, offset_t> seg_size_range =
    GENERATE_COPY(table<offset_t, offset_t>({{0, 1}, {1, num_items}, {num_items, num_items}}));
  INFO("Test seg_size_range: [" << std::get<0>(seg_size_range) << ", " << std::get<1>(seg_size_range) << "]");

  const auto stream = c2h::make_current_device_stream();

  // Generate input segments
  auto segment_offsets = c2h::gen_uniform_offsets_buffers<offset_t>(
    stream, C2H_SEED(1), num_items, std::get<0>(seg_size_range), std::get<1>(seg_size_range));
  const offset_t num_segments = static_cast<offset_t>(segment_offsets.size() - 1);
  auto d_offsets_it           = segment_offsets.d_items.data();

  // Generate input data
  auto input             = c2h::gen_buffers<input_t>(stream, C2H_SEED(2), num_items);
  const auto& host_items = input.h_items;
  auto d_in_it           = input.d_items.data();

  SECTION("reduce")
  {
    using op_t = cuda::std::plus<>;

    // Binary reduction operator
    auto reduction_op = unwrap_op(reference_extended_fp(d_in_it), op_t{});

    // Prepare verification data
    using accum_t        = cuda::std::__accumulator_t<op_t, input_t, output_t>;
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
    compute_segmented_problem_reference(
      host_items.cbegin(), segment_offsets.h_items, reduction_op, accum_t{}, expected_result.begin());

    // Run test
    auto out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, out_result, 0x5a);
    auto d_out_it      = out_result.data();
    using init_value_t = cub::detail::it_value_t<decltype(unwrap_it(d_out_it))>;
    device_segmented_reduce(
      unwrap_it(d_in_it),
      unwrap_it(d_out_it),
      num_segments,
      d_offsets_it,
      d_offsets_it + 1,
      reduction_op,
      init_value_t{},
      stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
  }

// Skip DeviceReduce::Sum tests for extended floating-point types because of unbounded epsilon due
// to pseudo associativity of the addition operation over floating point numbers
#if TEST_TYPES != 3
  SECTION("sum")
  {
    using op_t    = cuda::std::plus<>;
    using accum_t = cuda::std::__accumulator_t<op_t, input_t, output_t>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
    compute_segmented_problem_reference(
      host_items.cbegin(), segment_offsets.h_items, op_t{}, accum_t{}, expected_result.begin());

    // Run test
    auto out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, out_result, 0x5a);
    auto d_out_it = unwrap_it(out_result.data());
    device_segmented_sum(d_in_it, d_out_it, num_segments, d_offsets_it, d_offsets_it + 1, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
  }
#endif

  SECTION("min")
  {
    using op_t = cuda::minimum<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
    compute_segmented_problem_reference(
      host_items.cbegin(),
      segment_offsets.h_items,
      op_t{},
      cuda::std::numeric_limits<input_t>::max(),
      expected_result.begin());

    // Run test
    auto out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, out_result, 0x5a);
    auto d_out_it = out_result.data();
    device_segmented_min(unwrap_it(d_in_it), unwrap_it(d_out_it), num_segments, d_offsets_it, d_offsets_it + 1, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
  }

  SECTION("max")
  {
    using op_t = cuda::maximum<>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
    compute_segmented_problem_reference(
      host_items.cbegin(),
      segment_offsets.h_items,
      op_t{},
      cuda::std::numeric_limits<input_t>::lowest(),
      expected_result.begin());

    // Run test
    auto out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, out_result, 0x5a);
    auto d_out_it = out_result.data();
    device_segmented_max(unwrap_it(d_in_it), unwrap_it(d_out_it), num_segments, d_offsets_it, d_offsets_it + 1, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
  }

  SECTION("argmax")
  {
    using result_t = cub::KeyValuePair<int, output_t>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<result_t>(stream, num_segments, cuda::no_init);
    compute_segmented_argmax_reference(host_items, segment_offsets.h_items, expected_result.begin());

    // Run test
    auto out_result = c2h::make_device_buffer<result_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, out_result, 0x5a);
    device_segmented_arg_max(d_in_it, out_result.data(), num_segments, d_offsets_it, d_offsets_it + 1, stream);

    // Verify result
    REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
  }

  SECTION("argmin")
  {
    using result_t = cub::KeyValuePair<int, output_t>;

    // Prepare verification data
    auto expected_result = c2h::make_host_buffer<result_t>(stream, num_segments, cuda::no_init);
    compute_segmented_argmin_reference(host_items, segment_offsets.h_items, expected_result.begin());

    // Run test
    auto out_result = c2h::make_device_buffer<result_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, out_result, 0x5a);
    device_segmented_arg_min(d_in_it, out_result.data(), num_segments, d_offsets_it, d_offsets_it + 1, stream);
    // Verify result
    REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
  }
}

CUB_TEST("Device fixed size segmented reduce works with all device interfaces",
         "[segmented][reduce][device]",
         CUB_SMALL,
         full_type_list)
{
  using type_pair_t    = typename c2h::get<0, TestType>;
  using input_t        = typename type_pair_t::input_t;
  using output_t       = typename type_pair_t::output_t;
  using segment_size_t = int;

  const int max_items = 1 << 22;

  // Use c2h::adjust_seed_count to reduce runtime on sanitizers.
  const segment_size_t segment_size = GENERATE_COPY(
    take(c2h::adjust_seed_count(2), random(1 << 0, 1 << 5)),
    take(c2h::adjust_seed_count(2), random(1 << 5, 1 << 10)),
    take(c2h::adjust_seed_count(2), random(1 << 10, 1 << 15)),
    take(c2h::adjust_seed_count(2), random(1 << 15, 1 << 20)));

  const int num_segments = max_items / segment_size;
  const int num_items    = num_segments * segment_size;

  CAPTURE(num_items, num_segments, segment_size);

  const auto stream = c2h::make_current_device_stream();

  // Generate input data
  auto input             = c2h::gen_buffers<input_t>(stream, C2H_SEED(2), num_items);
  const auto& host_items = input.h_items;
  auto d_in_it           = input.d_items.data();

  SECTION("reduce")
  {
    using op_t = cuda::std::plus<>;

    // Binary reduction operator
    auto reduction_op = unwrap_op(reference_extended_fp(d_in_it), op_t{});

    // Prepare verification data
    using accum_t        = cuda::std::__accumulator_t<op_t, input_t, output_t>;
    auto expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
    accum_t default_constant{};
    init_default_constant(default_constant);

    compute_fixed_size_segmented_problem_reference(
      host_items, num_segments, segment_size, reduction_op, default_constant, expected_result.begin());

    // Run test
    auto out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, out_result, 0x5a);
    auto d_out_it = out_result.data();

    using init_value_t      = cub::detail::it_value_t<decltype(unwrap_it(d_out_it))>;
    const init_value_t init = static_cast<init_value_t>(*unwrap_it(&default_constant));
    device_segmented_reduce(
      unwrap_it(d_in_it), unwrap_it(d_out_it), num_segments, segment_size, reduction_op, init, stream);
    // Verify result
    REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
  }

// Skip DeviceReduce::Sum tests for extended floating-point types because of unbounded epsilon due
// to pseudo associativity of the addition operation over floating point numbers
#if TEST_TYPES != 3
  SECTION("sum")
  {
    using op_t    = cuda::std::plus<>;
    using accum_t = cuda::std::__accumulator_t<op_t, input_t, output_t>;

    // Prepare verification data
    auto h_expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
    compute_fixed_size_segmented_problem_reference(
      host_items, num_segments, segment_size, op_t{}, accum_t{}, h_expected_result.begin());

    // Run test
    auto d_out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, d_out_result, 0x5a);
    auto d_out_it = unwrap_it(d_out_result.data());
    device_segmented_sum(d_in_it, d_out_it, num_segments, segment_size, stream);

    // Verify result
    REQUIRE_THAT_QUIET(d_out_result, c2h::Equals(stream, h_expected_result));
  }
#endif

  SECTION("min")
  {
    using op_t = cuda::minimum<>;

    // Prepare verification data
    auto h_expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
    compute_fixed_size_segmented_problem_reference(
      host_items,
      num_segments,
      segment_size,
      op_t{},
      cuda::std::numeric_limits<input_t>::max(),
      h_expected_result.begin());

    // Run test
    auto d_out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, d_out_result, 0x5a);
    auto d_out_it = d_out_result.data();
    device_segmented_min(unwrap_it(d_in_it), unwrap_it(d_out_it), num_segments, segment_size, stream);

    // Verify result
    REQUIRE_THAT_QUIET(d_out_result, c2h::Equals(stream, h_expected_result));
  }

  SECTION("argmin")
  {
    using result_t = cuda::std::pair<int, output_t>;

    // Prepare verification data
    auto h_expected_result = c2h::make_host_buffer<result_t>(stream, num_segments, cuda::no_init);
    compute_fixed_size_segmented_argmin_reference(host_items, num_segments, segment_size, h_expected_result.begin());

    // Run test
    auto d_out_result = c2h::make_device_buffer<result_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, d_out_result, 0x5a);
    device_segmented_arg_min(d_in_it, d_out_result.data(), num_segments, segment_size, stream);

    // Verify result
    REQUIRE_THAT_QUIET(d_out_result, c2h::Equals(stream, h_expected_result));
  }

  SECTION("max")
  {
    using op_t = cuda::maximum<>;

    // Prepare verification data
    auto h_expected_result = c2h::make_host_buffer<output_t>(stream, num_segments, cuda::no_init);
    compute_fixed_size_segmented_problem_reference(
      host_items,
      num_segments,
      segment_size,
      op_t{},
      cuda::std::numeric_limits<input_t>::lowest(),
      h_expected_result.begin());

    // Run test
    auto d_out_result = c2h::make_device_buffer<output_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, d_out_result, 0x5a);
    auto d_out_it = d_out_result.data();
    device_segmented_max(unwrap_it(d_in_it), unwrap_it(d_out_it), num_segments, segment_size, stream);

    // Verify result
    REQUIRE_THAT_QUIET(d_out_result, c2h::Equals(stream, h_expected_result));
  }

  SECTION("argmax")
  {
    using result_t = cuda::std::pair<int, output_t>;

    // Prepare verification data
    auto h_expected_result = c2h::make_host_buffer<result_t>(stream, num_segments, cuda::no_init);
    compute_fixed_size_segmented_argmax_reference(host_items, num_segments, segment_size, h_expected_result.begin());

    // Run test
    auto d_out_result = c2h::make_device_buffer<result_t>(stream, num_segments, cuda::no_init);
    cuda::fill_bytes(stream, d_out_result, 0x5a);
    device_segmented_arg_max(d_in_it, d_out_result.data(), num_segments, segment_size, stream);

    // Verify result
    REQUIRE_THAT_QUIET(d_out_result, c2h::Equals(stream, h_expected_result));
  }
}

struct checking_reduce
{
  static constexpr auto sentinel = 42;

  _CCCL_HOST_DEVICE_API auto operator()(int a, int b) const -> int
  {
    CHECK(a == sentinel);
    CHECK(b == sentinel);
    return sentinel;
  }
};

struct faulting_reduce
{
  _CCCL_HOST_DEVICE_API auto operator()(int, int) const -> int
  {
    CHECK(false);
    return 0;
  }
};

CUB_TEST("Device segmented reduce works without initial value", "[segmented][reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  SECTION("variable-size segments")
  {
    // segment 0: [0, 5), segment 1: [5, 5) (empty), segment 2: [5, 10)
    auto offsets = c2h::make_device_buffer<int>(stream, {0, 5, 5, 10});
    auto input   = c2h::make_device_buffer<int>(stream, 10, checking_reduce::sentinel);
    auto output  = c2h::make_device_buffer<int>(stream, 3, -1);

    auto d_offsets_it = offsets.data();
    device_segmented_reduce(
      input.data(),
      output.data(),
      3,
      d_offsets_it,
      d_offsets_it + 1,
      checking_reduce{},
      cub::detail::reduce::no_init,
      stream);

    std::array<int, 3> result{};
    c2h::copy_to_host(stream, output, result);
    CHECK(result[0] == checking_reduce::sentinel);
    CHECK(result[1] == -1); // empty segment: output must be left untouched
    CHECK(result[2] == checking_reduce::sentinel);
  }

  SECTION("all segments empty")
  {
    // both segments are [0, 0), so the reduction operator must never be invoked
    auto offsets = c2h::make_device_buffer<int>(stream, {0, 0, 0});
    auto input   = c2h::make_device_buffer<int>(stream, 0, cuda::no_init);
    auto output  = c2h::make_device_buffer<int>(stream, 2, -1);

    auto d_offsets_it = offsets.data();
    device_segmented_reduce(
      input.data(),
      output.data(),
      2,
      d_offsets_it,
      d_offsets_it + 1,
      faulting_reduce{},
      cub::detail::reduce::no_init,
      stream);

    const std::array<int, 2> expected{-1, -1};
    REQUIRE_THAT(output, c2h::Equals(stream, expected));
  }

  SECTION("fixed-size segments")
  {
    auto input  = c2h::make_device_buffer<int>(stream, 20, checking_reduce::sentinel);
    auto output = c2h::make_device_buffer<int>(stream, 4, -1);

    device_segmented_reduce(input.data(), output.data(), 4, 5, checking_reduce{}, cub::detail::reduce::no_init, stream);

    std::array<int, 4> expected{};
    expected.fill(checking_reduce::sentinel);
    REQUIRE_THAT(output, c2h::Equals(stream, expected));
  }
}
