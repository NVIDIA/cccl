// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_scan.cuh>

#include <cuda/buffer>
#include <cuda/execution.determinism.h>
#include <cuda/execution.require.h>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/stream>

#include "catch2_test_scan_reference.cuh"
#include "cub_test_macros.h"
#include <c2h/buffer_generators.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

using float_type_list = c2h::type_list<float, double>;

CUB_TEST("DeviceScan::ExclusiveScan with run_to_run determinism is bit-reproducible",
         "[scan][deterministic][run_to_run]",
         CUB_SMALL,
         float_type_list)
{
  using type = typename c2h::get<0, TestType>;

  constexpr int min_items = 1;
  constexpr int max_items = 1 << 22;

  // Generate the input sizes to test for
  const int num_items = GENERATE_COPY(
    1,
    31,
    32,
    33,
    127,
    128,
    129,
    1023,
    1024,
    1025,
    1337,
    3000,
    1 * 31 * 128, // tile size for int64s for lookahead
    10'000, // a handful of tiles for lookahead
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));

  const int num_runs = 10;
  CAPTURE(num_items, num_runs);

  // use reasonable magnitude to avoid overflow
  constexpr type max_mag = type{100};
  const auto stream      = c2h::make_current_device_stream();

  auto d_input = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  c2h::gen(stream, C2H_SEED(1), d_input.subspan(0), -max_mag, max_mag);

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::run_to_run)};
  const auto op = cuda::std::plus<type>{};

  auto d_reference = c2h::make_device_buffer<type>(stream, num_items, type{});
  REQUIRE(
    cub::DeviceScan::ExclusiveScan(d_input.begin(), d_reference.begin(), op, type{}, num_items, env) == cudaSuccess);

  auto d_output = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  for (int run = 1; run < num_runs; ++run)
  {
    REQUIRE(
      cub::DeviceScan::ExclusiveScan(d_input.begin(), d_output.begin(), op, type{}, num_items, env) == cudaSuccess);

    // Verify bitwise equality of the reference and output results for every run
    auto h_reference = c2h::make_host_buffer<type>(stream, d_reference);
    auto h_output    = c2h::make_host_buffer<type>(stream, d_output);
    stream.sync();
    REQUIRE_THAT_QUIET(h_reference.subspan(0), detail::BitwiseEqualsRange(h_output.subspan(0)));
  }
}

CUB_TEST("DeviceScan::ExclusiveScan with run_to_run determinism matches host reference",
         "[scan][deterministic][run_to_run]",
         CUB_SMALL,
         float_type_list)
{
  using type = typename c2h::get<0, TestType>;

  constexpr int min_items = 1;
  constexpr int max_items = 1 << 22;

  const int num_items = GENERATE_COPY(
    1,
    32,
    33,
    127,
    128,
    129,
    1023,
    1024,
    1025,
    1337,
    3000,
    1 * 31 * 128,
    10'000,
    take(3, random(min_items, max_items)),
    values({
      min_items,
      max_items,
    }));
  CAPTURE(num_items);

  constexpr type max_mag = type{100};
  const auto stream      = c2h::make_current_device_stream();

  auto d_input = c2h::make_device_buffer<type>(stream, num_items, cuda::no_init);
  c2h::gen(stream, C2H_SEED(1), d_input.subspan(0), type{0}, max_mag);

  const auto env = cuda::std::execution::env{
    cuda::stream_ref{stream}, cuda::execution::require(cuda::execution::determinism::run_to_run)};
  const auto op = cuda::std::plus<type>{};

  auto h_input = c2h::make_host_buffer<type>(stream, d_input);
  stream.sync();
  auto h_reference = c2h::make_host_buffer<type>(stream, num_items, type{});
  compute_exclusive_scan_reference(h_input.cbegin(), h_input.cend(), h_reference.begin(), type{}, op);

  auto d_output = c2h::make_device_buffer<type>(stream, num_items, type{});
  REQUIRE(cub::DeviceScan::ExclusiveScan(d_input.begin(), d_output.begin(), op, type{}, num_items, env) == cudaSuccess);

  auto h_output = c2h::make_host_buffer<type>(stream, d_output);
  stream.sync();
  REQUIRE_THAT_QUIET(
    h_reference.subspan(0), Catch::Matchers::RangeEquals(h_output.subspan(0), [](type reference, type output) {
      return output == Catch::Approx(reference).epsilon(type{0.05});
    }));
}
