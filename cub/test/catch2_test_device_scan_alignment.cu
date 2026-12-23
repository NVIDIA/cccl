// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_scan.cuh>
#include <cub/device/dispatch/tuning/tuning_scan.cuh>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>

#include <cuda/devices>
#include <cuda/execution.tune.h>
#include <cuda/functional>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/std/type_traits>

#include <cstdint>

#include "catch2_test_device_reduce.cuh" // IWYU pragma: keep
#include "catch2_test_device_scan.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "catch2_test_scan_reference.cuh"
#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/vector_generators.h>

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
  c2h::device_vector<input_t> in_items(num_items + offset + 1, thrust::no_init);
  c2h::gen(C2H_SEED(1), in_items);
  auto d_in_it = thrust::raw_pointer_cast(in_items.data());

  // Prepare verification data
  const c2h::host_vector<input_t> host_items(in_items);
  c2h::host_vector<output_t> expected_result(num_items, thrust::no_init);

  // Compute verification data
  compute_inclusive_scan_reference(
    host_items.cbegin() + offset, host_items.cbegin() + offset + num_items, expected_result.begin(), op_t{}, 0);

  // Run test
  constexpr output_t out_sentinel_value = 123;
  c2h::device_vector<output_t> out_result(num_items + out_offset + 1, out_sentinel_value);
  auto d_out_it = thrust::raw_pointer_cast(out_result.data());
  device_inclusive_scan(unwrap_it(d_in_it + offset), unwrap_it(d_out_it + out_offset), op_t{}, num_items);

  c2h::host_vector<output_t> out_result_vec(num_items);
  thrust::copy_n(out_result.begin() + out_offset, num_items, out_result_vec.begin());

  REQUIRE_THAT_QUIET(out_result_vec, Equals(expected_result));

  // the elements before and after the output must not be overwritten
  if (out_offset > 0)
  {
    REQUIRE(out_result[out_offset - 1] == out_sentinel_value);
  }
  const output_t out_sentinel = out_result[out_offset + num_items]; // NOLINT(bugprone-misplaced-widening-cast)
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

  c2h::device_vector<input_t> in_items(num_items + offset, thrust::no_init);
  c2h::gen(C2H_SEED(1), in_items);

  const c2h::host_vector<input_t> host_items(in_items);
  c2h::host_vector<output_t> expected_result(num_items, thrust::no_init);
  compute_inclusive_scan_reference(host_items.cbegin() + offset, host_items.cend(), expected_result.begin(), op_t{}, 0);

  // the sentinels before and after the output must not be overwritten
  constexpr output_t out_sentinel_value = 123;
  c2h::device_vector<output_t> out_result(num_items + out_offset + 2, out_sentinel_value);
  const auto env = cuda::execution::tune(lookahead_items_per_thread<c2h::get<0, TestType>::value>{});
  REQUIRE(cudaSuccess
          == cub::DeviceScan::InclusiveScan(
            thrust::raw_pointer_cast(in_items.data()) + offset,
            thrust::raw_pointer_cast(out_result.data()) + out_offset + 1,
            op_t{},
            num_items,
            env));

  const c2h::host_vector<output_t> host_result(out_result);
  REQUIRE(host_result[out_offset] == out_sentinel_value);
  REQUIRE(host_result[out_offset + 1 + num_items] == out_sentinel_value);
  const c2h::host_vector<output_t> scan_result(
    host_result.cbegin() + out_offset + 1, host_result.cbegin() + out_offset + 1 + num_items);
  REQUIRE_THAT_QUIET(scan_result, Equals(expected_result));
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

  c2h::device_vector<input_t> in_items(num_items + offset, thrust::no_init);
  c2h::gen(C2H_SEED(1), in_items);

  // an initial value between the smallest and largest item, so that a wrong extension changes the result of both
  // operators
  constexpr output_t init_value = -42;
  const c2h::host_vector<input_t> host_items(in_items);
  c2h::host_vector<output_t> expected_result(num_items, thrust::no_init);
  output_t aggregate = init_value;
  for (int i = 0; i < num_items; ++i)
  {
    expected_result[i] = aggregate;
    aggregate          = op_t{}(aggregate, static_cast<output_t>(host_items[offset + i]));
  }

  c2h::device_vector<output_t> out_result(num_items, thrust::no_init);
  const auto env = cuda::execution::tune(lookahead_word_loads{});
  REQUIRE(
    cudaSuccess
    == cub::DeviceScan::ExclusiveScan(
      thrust::raw_pointer_cast(in_items.data()) + offset,
      thrust::raw_pointer_cast(out_result.data()),
      op_t{},
      init_value,
      num_items,
      env));

  REQUIRE_THAT_QUIET(out_result, Equals(expected_result));
}
