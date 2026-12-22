// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_scan.cuh>
#include <cub/device/dispatch/tuning/tuning_scan.cuh>

#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.tune.h>
#include <cuda/functional>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstdint>

#include "catch2_test_device_reduce.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "catch2_test_scan_reference.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

// %PARAM% TEST_LAUNCH lid 0

DECLARE_LAUNCH_WRAPPER(cub::DeviceScan::InclusiveScan, device_inclusive_scan);

// We cover types of various sizes smaller than 16 byte
using value_types = c2h::type_list<uint8_t, uint16_t, uint32_t, uint64_t>;

CUB_TEST("Device scan works with all device interfaces", "[scan][device]", CUB_SMALL, value_types)
{
  using input_t  = c2h::get<0, TestType>;
  using output_t = input_t;
  using offset_t = cuda::std::int32_t;
  using op_t     = cuda::std::plus<>;

  constexpr offset_t max_offset    = 64;
  constexpr offset_t max_num_items = 8192;

  const auto offset = GENERATE_COPY(values({0, 1, 3, 4, 7, 8, 11, 12, 16}), take(3, random(0, max_offset)));
  // the output may be aligned differently than the input
  const auto out_offset = offset + GENERATE(0, 5);
  const auto num_items  = GENERATE_COPY(values({0, 1, max_num_items}), take(64, random(2, max_num_items - 1)));

  CAPTURE(num_items, offset, out_offset);

  // Generate input data
  const auto stream = c2h::make_current_device_stream();

  const auto input_buffers = c2h::gen_buffers<input_t>(stream, C2H_SEED(1), num_items + offset + 1);
  const auto& in_items     = input_buffers.d_items;
  const auto& host_items   = input_buffers.h_items;

  // Prepare verification data
  auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);

  // Compute verification data
  compute_inclusive_scan_reference(
    host_items.cbegin() + offset, host_items.cbegin() + offset + num_items, expected_result.begin(), op_t{}, 0);

  // Run test
  constexpr output_t out_sentinel_value = 123;
  auto out_result = c2h::make_device_buffer<output_t>(stream, num_items + out_offset + 1, out_sentinel_value);
  device_inclusive_scan(
    unwrap_it(in_items.data() + offset), unwrap_it(out_result.data() + out_offset), op_t{}, num_items, stream);

  auto host_result = c2h::make_host_buffer<output_t>(stream, out_result);
  stream.sync();
  REQUIRE_THAT_QUIET(host_result.subspan(out_offset, num_items),
                     Catch::Matchers::RangeEquals(expected_result.subspan(0)));

  // the elements before and after the output must not be overwritten
  if (out_offset > 0)
  {
    REQUIRE(host_result[out_offset - 1] == out_sentinel_value);
  }
  const auto sentinel_offset  = out_offset + num_items;
  const output_t out_sentinel = host_result[sentinel_offset];
  REQUIRE(out_sentinel == out_sentinel_value);
}

// The lookahead scan loads and stores 1 and 2 byte items as 4 byte words, so cover numbers of items per thread that
// are and are not multiples of a word
template <int ItemsPerThread>
struct lookahead_items_per_thread
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::ScanPolicy policy) const
    -> cub::ScanPolicy
  {
    policy.lookahead.items_per_thread = ItemsPerThread;
    return policy;
  }
};

using items_per_thread_ts = c2h::enum_type_list<int, 3, 10, 11, 12>;
using small_value_types   = c2h::type_list<int8_t, int16_t>;

CUB_TEST("Device scan works with 1 and 2 byte items and any items per thread",
         "[scan][device]",
         CUB_SMALL,
         items_per_thread_ts,
         small_value_types)
{
  using input_t  = c2h::get<1, TestType>;
  using output_t = input_t;
  using op_t     = cuda::std::plus<>;

  constexpr int max_num_items = 8192;
  const int offset            = GENERATE(0, 1, 2, 3);
  const int out_offset        = GENERATE(0, 1, 2, 3);
  const int num_items         = GENERATE_COPY(values({1, 2, 3, max_num_items}), take(8, random(4, max_num_items - 1)));
  CAPTURE(num_items, offset, out_offset);

  const auto stream = c2h::make_current_device_stream();

  const auto input_buffers = c2h::gen_buffers<input_t>(stream, C2H_SEED(1), num_items + offset);
  const auto& in_items     = input_buffers.d_items;
  const auto& host_items   = input_buffers.h_items;

  auto expected_result = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
  compute_inclusive_scan_reference(host_items.cbegin() + offset, host_items.cend(), expected_result.begin(), op_t{}, 0);

  // the sentinels before and after the output must not be overwritten
  constexpr output_t out_sentinel_value = 123;
  auto out_result = c2h::make_device_buffer<output_t>(stream, num_items + out_offset + 2, out_sentinel_value);
  const auto env  = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::tune(lookahead_items_per_thread<c2h::get<0, TestType>::value>{})};
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScan(
            in_items.data() + offset, out_result.data() + out_offset + 1, op_t{}, num_items, env));

  auto host_result = c2h::make_host_buffer<output_t>(stream, out_result);
  stream.sync();
  REQUIRE(host_result[out_offset] == out_sentinel_value);
  REQUIRE(host_result[out_offset + 1 + num_items] == out_sentinel_value);
  const auto scan_result = host_result.subspan(out_offset + 1, num_items);
  REQUIRE_THAT_QUIET(scan_result, Catch::Matchers::RangeEquals(expected_result.subspan(0)));
}

// Force loading small items as 4 byte words, also for operators where that is not the default
struct lookahead_word_loads
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::ScanPolicy policy) const
    -> cub::ScanPolicy
  {
    policy.lookahead.__smem_load = cub::__smem_access::words;
    return policy;
  }
};

using extended_value_types = c2h::type_list<int8_t, uint8_t, int16_t, uint16_t>;
using extending_ops        = c2h::type_list<cuda::std::plus<>, cuda::maximum<>>;

// A wider accumulator and output observe whether items loaded as words are sign or zero extended
CUB_TEST("Device scan sign and zero extends 1 and 2 byte items loaded as words",
         "[scan][device]",
         CUB_SMALL,
         extended_value_types,
         extending_ops)
{
  using input_t  = c2h::get<0, TestType>;
  using op_t     = c2h::get<1, TestType>;
  using output_t = int32_t;

  constexpr int max_num_items = 8192;
  const int offset            = GENERATE(0, 1, 2, 3);
  const int num_items         = GENERATE_COPY(values({1, 2, 3, max_num_items}), take(8, random(4, max_num_items - 1)));
  CAPTURE(num_items, offset);

  const auto stream = c2h::make_current_device_stream();

  const auto input_buffers = c2h::gen_buffers<input_t>(stream, C2H_SEED(1), num_items + offset);
  const auto& in_items     = input_buffers.d_items;
  const auto& host_items   = input_buffers.h_items;

  // an initial value between the smallest and largest item, so that a wrong extension changes the result of both
  // operators
  constexpr output_t init_value = -42;
  auto expected_result          = c2h::make_host_buffer<output_t>(stream, num_items, cuda::no_init);
  output_t aggregate            = init_value;
  for (int i = 0; i < num_items; ++i)
  {
    expected_result[i] = aggregate;
    aggregate          = op_t{}(aggregate, static_cast<output_t>(host_items[offset + i]));
  }

  auto out_result = c2h::make_device_buffer<output_t>(stream, num_items, cuda::no_init);
  const auto env  = cuda::std::execution::env{cuda::stream_ref{stream}, cuda::execution::tune(lookahead_word_loads{})};
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveScan(in_items.data() + offset, out_result.data(), op_t{}, init_value, num_items, env));

  REQUIRE_THAT_QUIET(out_result, c2h::Equals(stream, expected_result));
}
