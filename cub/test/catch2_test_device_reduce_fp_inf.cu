// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/key_value_pair.cuh>
#include <cub/device/device_reduce.cuh>

#include <cuda/buffer>
#include <cuda/std/limits>

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>

DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::ArgMin, device_arg_min);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::ArgMax, device_arg_max);

_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::ArgMin, device_arg_min_old);
DECLARE_LAUNCH_WRAPPER(cub::DeviceReduce::ArgMax, device_arg_max_old);
_CCCL_SUPPRESS_DEPRECATED_POP

// %PARAM% TEST_LAUNCH lid 0:1

CUB_TEST("Device reduce arg{min,max} works with inf items", "[reduce][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using in_t     = float;
  using offset_t = int;
  using out_t    = cub::KeyValuePair<offset_t, in_t>;

  constexpr int n     = 10;
  constexpr float inf = cuda::std::numeric_limits<float>::infinity();

  auto out = c2h::make_device_buffer<out_t>(stream, 1, cuda::no_init);

  /**
   * ArgMin should return max value for empty input. This interferes with
   * input data containing infinity values. This test checks that ArgMin
   * works correctly with infinity values.
   */
  SECTION("InfInArgMin")
  {
    const auto in = c2h::make_device_buffer<in_t>(stream, n, inf);

    offset_t* d_out_index = &out.data()->key;
    in_t* d_out_extremum  = &out.data()->value;

    device_arg_min(in.data(), d_out_extremum, d_out_index, n, stream);

    const out_t result = c2h::read_single(stream, out);
    REQUIRE(result.key == 0);
    REQUIRE(result.value == inf);
  }

  /**
   * ArgMax should return lowest value for empty input. This interferes with
   * input data containing infinity values. This test checks that ArgMax
   * works correctly with infinity values.
   */
  SECTION("InfInArgMax")
  {
    const auto in = c2h::make_device_buffer<in_t>(stream, n, -inf);

    offset_t* d_out_index = &out.data()->key;
    in_t* d_out_extremum  = &out.data()->value;

    device_arg_max(in.data(), d_out_extremum, d_out_index, n, stream);

    const out_t result = c2h::read_single(stream, out);
    REQUIRE(result.key == 0);
    REQUIRE(result.value == -inf);
  }

  /**
   * ArgMin should return max value for empty input. This interferes with
   * input data containing infinity values. This test checks that ArgMin
   * works correctly with infinity values.
   */
  SECTION("InfInArgMin deprecated interface")
  {
    const auto in = c2h::make_device_buffer<in_t>(stream, n, inf);

    device_arg_min_old(in.data(), out.data(), n, stream);

    const out_t result = c2h::read_single(stream, out);
    REQUIRE(result.key == 0);
    REQUIRE(result.value == inf);
  }

  /**
   * ArgMax should return lowest value for empty input. This interferes with
   * input data containing infinity values. This test checks that ArgMax
   * works correctly with infinity values.
   */
  SECTION("InfInArgMax deprecated interface")
  {
    const auto in = c2h::make_device_buffer<in_t>(stream, n, -inf);

    device_arg_max_old(in.data(), out.data(), n, stream);

    const out_t result = c2h::read_single(stream, out);
    REQUIRE(result.key == 0);
    REQUIRE(result.value == -inf);
  }
}
