// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/device/device_transform.cuh>

#include <cuda/iterator>
#include <cuda/std/cstddef>
#include <cuda/std/functional>

#include "catch2_large_problem_helper.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>

// Writes `value` to the output index `index` from a kernel, like an algorithm under test would
template <typename OutputIt>
void write_value(OutputIt out, cuda::std::ptrdiff_t index, int value)
{
  const auto value_it = cuda::constant_iterator<int>{value};
  REQUIRE(cudaSuccess == cub::DeviceTransform::Transform(value_it, out + index, 1, cuda::std::identity{}));
}

CUB_TEST("large_problem_test_helper records the writes that an algorithm must not perform", "[helper]", CUB_SMALL)
{
  constexpr cuda::std::size_t num_items = 1000;

  // The expected value of an output index is the index itself
  detail::large_problem_test_helper helper(num_items);
  const auto expected_it = cuda::counting_iterator<int>{0};
  const auto out         = helper.get_flagging_output_iterator(expected_it);

  // The correct output: every index receives its expected value once
  REQUIRE(cudaSuccess == cub::DeviceTransform::Transform(expected_it, out, num_items, cuda::std::identity{}));

  detail::unexpected_writes_t expected{};
  SECTION("the correct output passes")
  {
    helper.check_all_results_correct();
  }
  SECTION("a wrong value on top of the correct one")
  {
    write_value(out, 300, 7);
    write_value(out, 123, 7);
    expected.first_wrong_value = 123;
  }
  SECTION("the correct value a second time")
  {
    write_value(out, 300, 300);
    write_value(out, 123, 123);
    expected.first_repeated_write = 123;
  }
  SECTION("a wrong value and a repeated write at different indices")
  {
    write_value(out, 300, 7);
    write_value(out, 123, 123);
    expected.first_wrong_value    = 300;
    expected.first_repeated_write = 123;
  }
  SECTION("a value outside the output range")
  {
    write_value(out, num_items, 0);
    expected.out_of_range = 1;
  }

  const auto recorded = c2h::read_single(helper.stream, helper.unexpected_writes);
  REQUIRE(recorded.out_of_range == expected.out_of_range);
  REQUIRE(recorded.first_wrong_value == expected.first_wrong_value);
  REQUIRE(recorded.first_repeated_write == expected.first_repeated_write);
}
