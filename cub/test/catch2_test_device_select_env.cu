// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/block/block_load.cuh> // IWYU pragma: keep
#include <cub/block/block_scan.cuh> // IWYU pragma: keep
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_select.cuh>
#include <cub/device/dispatch/tuning/common.cuh> // IWYU pragma: keep
#include <cub/device/dispatch/tuning/tuning_select_if.cuh> // IWYU pragma: keep
#include <cub/thread/thread_load.cuh> // IWYU pragma: keep

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/execution.tune.h> // IWYU pragma: keep
#include <cuda/iterator>
#include <cuda/std/array>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include <driver_types.h>

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_device_select_common.cuh"
#include "catch2_test_launch_helper.h"
#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <catch2/matchers/catch_matchers_range_equals.hpp>

template <typename T, std::size_t N>
void require_selected_output(
  cuda::stream_ref stream, const cuda::device_buffer<T>& output, const cuda::std::array<T, N>& expected)
{
  // Default stream handles do not identify their device.
  auto actual = c2h::make_host_buffer<T>(stream, c2h::current_device(), expected.size(), cuda::no_init);
  c2h::copy_to_host(stream, output.first(expected.size()), actual);
  REQUIRE_THAT_QUIET(actual, Catch::Matchers::RangeEquals(expected));
}

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSelect::If, device_select_if);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSelect::Flagged, device_select_flagged);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSelect::FlaggedIf, device_select_flagged_if);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceSelect::Unique, device_select_unique);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

#if TEST_LAUNCH == 0

CUB_TEST_CASE("Device select works with default environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const less_than_t<value_t> select_op{5};

  // launch wrapper always assumes the last argument is the environment
  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::If(in.data(), out.data(), num_selected_out.data(), num_items, select_op));

  constexpr cuda::std::array<value_t, 4> expected_output{1, 2, 3, 4};
  constexpr unsigned int expected_num_selected = 4;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST_CASE("Device select flagged works with default environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto flags            = c2h::make_device_buffer<char>(stream, {1, 0, 0, 1, 0, 1, 1, 0});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  // launch wrapper always assumes the last argument is the environment
  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(
    cudaSuccess == cub::DeviceSelect::Flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items));

  constexpr cuda::std::array<value_t, 4> expected_output{1, 4, 6, 7};
  constexpr unsigned int expected_num_selected = 4;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST_CASE("Device select flagged_if works with default environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto flags            = c2h::make_device_buffer<int>(stream, {2, 1, 1, 4, 1, 6, 6, 1});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const mod_n<int> select_op{2};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::FlaggedIf(
            in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, select_op));

  constexpr cuda::std::array<value_t, 4> expected_output{1, 4, 6, 7};
  constexpr unsigned int expected_num_selected = 4;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST_CASE("Device select flagged in-place works with default environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto flags            = c2h::make_device_buffer<char>(stream, {1, 0, 0, 1, 0, 1, 1, 0});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::Flagged(in_out.data(), flags.data(), num_selected_out.data(), num_items));

  constexpr cuda::std::array<value_t, 4> expected_output{1, 4, 6, 7};
  constexpr unsigned int expected_num_selected = 4;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

CUB_TEST_CASE("Device select if in-place works with default environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const less_than_t<value_t> select_op{5};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::If(in_out.data(), num_selected_out.data(), num_items, select_op));

  constexpr cuda::std::array<value_t, 4> expected_output{1, 2, 3, 4};
  constexpr unsigned int expected_num_selected = 4;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

CUB_TEST_CASE("Device select flagged_if in-place works with default environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto flags            = c2h::make_device_buffer<int>(stream, {2, 1, 1, 4, 1, 6, 6, 1});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const mod_n<int> select_op{2};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::FlaggedIf(in_out.data(), flags.data(), num_selected_out.data(), num_items, select_op));

  constexpr cuda::std::array<value_t, 4> expected_output{1, 4, 6, 7};
  constexpr unsigned int expected_num_selected = 4;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

CUB_TEST_CASE("Device select unique works with default environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {0, 2, 2, 9, 5, 5, 5, 8});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::Unique(in.data(), out.data(), num_selected_out.data(), num_items));

  constexpr cuda::std::array<value_t, 5> expected_output{0, 2, 9, 5, 8};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST_CASE("Device select unique with custom equality_op works with default environment",
              "[select][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {0, 3, 6, 1, 4, 7, 2, 5});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const eq_mod3_t<value_t> eq_mod3{};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::Unique(in.data(), out.data(), num_selected_out.data(), num_items, eq_mod3));

  constexpr cuda::std::array<value_t, 3> expected_output{0, 1, 2};
  constexpr unsigned int expected_num_selected = 3;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST_CASE("Device select unique in-place works with default environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {0, 2, 2, 9, 5, 5, 5, 8});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::Unique(in_out.data(), num_selected_out.data(), num_items));

  constexpr cuda::std::array<value_t, 5> expected_output{0, 2, 9, 5, 8};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

CUB_TEST_CASE("Device select unique in-place with custom equality_op works with default environment",
              "[select][device]",
              CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {0, 3, 6, 1, 4, 7, 2, 5});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const eq_mod3_t<value_t> eq_mod3{};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::Unique(in_out.data(), num_selected_out.data(), num_items, eq_mod3));

  constexpr cuda::std::array<value_t, 3> expected_output{0, 1, 2};
  constexpr unsigned int expected_num_selected = 3;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

#endif

CUB_TEST("Device select uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const less_than_t<value_t> select_op{6};

  size_t expected_bytes_allocated{};
  // calculate expected_bytes_allocated - call CUB API directly, not through wrapper
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::If(
            nullptr, expected_bytes_allocated, in.data(), out.data(), num_selected_out.data(), num_items, select_op));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)}; // temp storage size

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_if(in.data(), out.data(), num_selected_out.data(), num_items, select_op, env);

  constexpr cuda::std::array<value_t, 5> expected_output{1, 2, 3, 4, 5};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST("Device select flagged uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  const auto flags            = c2h::make_device_buffer<char>(stream, {1, 0, 1, 0, 1, 0, 1, 0, 1, 0});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::Flagged(
      nullptr, expected_bytes_allocated, in.data(), flags.data(), out.data(), num_selected_out.data(), num_items));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)}; // temp storage size

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, env);

  constexpr cuda::std::array<value_t, 5> expected_output{1, 3, 5, 7, 9};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST("Device select flagged_if uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  const auto flags            = c2h::make_device_buffer<int>(stream, {2, 1, 2, 1, 2, 1, 2, 1, 2, 1});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const mod_n<int> select_op{2};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::FlaggedIf(
      nullptr,
      expected_bytes_allocated,
      in.data(),
      flags.data(),
      out.data(),
      num_selected_out.data(),
      num_items,
      select_op));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_flagged_if(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, select_op, env);

  constexpr cuda::std::array<value_t, 5> expected_output{1, 3, 5, 7, 9};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST("Device select flagged in-place uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  const auto flags            = c2h::make_device_buffer<char>(stream, {1, 0, 1, 0, 1, 0, 1, 0, 1, 0});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::Flagged(
      nullptr, expected_bytes_allocated, in_out.data(), flags.data(), in_out.data(), num_selected_out.data(), num_items));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(
    cudaSuccess == cub::DeviceSelect::Flagged(in_out.data(), flags.data(), num_selected_out.data(), num_items, env));

  constexpr cuda::std::array<value_t, 5> expected_output{1, 3, 5, 7, 9};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

CUB_TEST("Device select if in-place uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const less_than_t<value_t> select_op{6};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::If(
      nullptr, expected_bytes_allocated, in_out.data(), in_out.data(), num_selected_out.data(), num_items, select_op));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::If(in_out.data(), num_selected_out.data(), num_items, select_op, env));

  constexpr cuda::std::array<value_t, 5> expected_output{1, 2, 3, 4, 5};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

CUB_TEST("Device select flagged_if in-place uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  const auto flags            = c2h::make_device_buffer<int>(stream, {2, 1, 2, 1, 2, 1, 2, 1, 2, 1});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const mod_n<int> select_op{2};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::FlaggedIf(
      nullptr,
      expected_bytes_allocated,
      in_out.data(),
      flags.data(),
      in_out.data(),
      num_selected_out.data(),
      num_items,
      select_op));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::FlaggedIf(in_out.data(), flags.data(), num_selected_out.data(), num_items, select_op, env));

  constexpr cuda::std::array<value_t, 5> expected_output{1, 3, 5, 7, 9};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

CUB_TEST("Device select unique uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 1, 2, 2, 3, 3, 4, 4, 5, 5});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::Unique(
            nullptr, expected_bytes_allocated, in.data(), out.data(), num_selected_out.data(), num_items));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_unique(in.data(), out.data(), num_selected_out.data(), num_items, env);

  constexpr cuda::std::array<value_t, 5> expected_output{1, 2, 3, 4, 5};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST("Device select unique with custom equality_op uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {0, 3, 6, 1, 4, 7, 2, 5});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const eq_mod3_t<value_t> eq_mod3{};

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::Unique(
            nullptr, expected_bytes_allocated, in.data(), out.data(), num_selected_out.data(), num_items, eq_mod3));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_unique(in.data(), out.data(), num_selected_out.data(), num_items, eq_mod3, env);

  constexpr cuda::std::array<value_t, 3> expected_output{0, 1, 2};
  constexpr unsigned int expected_num_selected = 3;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), out, expected_output);
}

CUB_TEST("Device select unique in-place uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 10;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {1, 1, 2, 2, 3, 3, 4, 4, 5, 5});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::Unique(nullptr, expected_bytes_allocated, in_out.data(), num_selected_out.data(), num_items));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::Unique(in_out.data(), num_selected_out.data(), num_items, env));

  constexpr cuda::std::array<value_t, 5> expected_output{1, 2, 3, 4, 5};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

CUB_TEST("Device select unique in-place with custom equality_op uses environment", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {0, 3, 6, 1, 4, 7, 2, 5});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const eq_mod3_t<value_t> eq_mod3{};

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::Unique(
            nullptr, expected_bytes_allocated, in_out.data(), num_selected_out.data(), num_items, eq_mod3));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::Unique(in_out.data(), num_selected_out.data(), num_items, eq_mod3, env));

  constexpr cuda::std::array<value_t, 3> expected_output{0, 1, 2};
  constexpr unsigned int expected_num_selected = 3;

  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == expected_num_selected);
  require_selected_output(c2h::default_stream_ref(), in_out, expected_output);
}

CUB_TEST_CASE("Device select uses custom stream", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const less_than_t<value_t> select_op{5};

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::If(
            nullptr, expected_bytes_allocated, in.data(), out.data(), num_selected_out.data(), num_items, select_op));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  device_select_if(in.data(), out.data(), num_selected_out.data(), num_items, select_op, env);

  constexpr cuda::std::array<value_t, 4> expected_output{1, 2, 3, 4};
  constexpr unsigned int expected_num_selected = 4;

  REQUIRE(c2h::read_single(stream, num_selected_out) == expected_num_selected);
  require_selected_output(stream, out, expected_output);
}

CUB_TEST_CASE("Device select flagged uses custom stream", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto flags            = c2h::make_device_buffer<char>(stream, {1, 0, 0, 1, 0, 1, 1, 0});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::Flagged(
      nullptr, expected_bytes_allocated, in.data(), flags.data(), out.data(), num_selected_out.data(), num_items));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  device_select_flagged(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, env);

  constexpr cuda::std::array<value_t, 4> expected_output{1, 4, 6, 7};
  constexpr unsigned int expected_num_selected = 4;

  REQUIRE(c2h::read_single(stream, num_selected_out) == expected_num_selected);
  require_selected_output(stream, out, expected_output);
}

CUB_TEST_CASE("Device select flagged_if uses custom stream", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto flags            = c2h::make_device_buffer<int>(stream, {2, 1, 1, 4, 1, 6, 6, 1});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const mod_n<int> select_op{2};

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::FlaggedIf(
      nullptr,
      expected_bytes_allocated,
      in.data(),
      flags.data(),
      out.data(),
      num_selected_out.data(),
      num_items,
      select_op));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  device_select_flagged_if(in.data(), flags.data(), out.data(), num_selected_out.data(), num_items, select_op, env);

  constexpr cuda::std::array<value_t, 4> expected_output{1, 4, 6, 7};
  constexpr unsigned int expected_num_selected = 4;

  REQUIRE(c2h::read_single(stream, num_selected_out) == expected_num_selected);
  require_selected_output(stream, out, expected_output);
}

CUB_TEST_CASE("Device select unique uses custom stream", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  const auto in               = c2h::make_device_buffer<value_t>(stream, {0, 2, 2, 9, 5, 5, 5, 8});
  auto out                    = c2h::make_device_buffer<value_t>(stream, num_items, cuda::no_init);
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::Unique(
            nullptr, expected_bytes_allocated, in.data(), out.data(), num_selected_out.data(), num_items));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  device_select_unique(in.data(), out.data(), num_selected_out.data(), num_items, env);

  constexpr cuda::std::array<value_t, 5> expected_output{0, 2, 9, 5, 8};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(stream, num_selected_out) == expected_num_selected);
  require_selected_output(stream, out, expected_output);
}

CUB_TEST_CASE("Device select unique in-place uses custom stream", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {0, 2, 2, 9, 5, 5, 5, 8});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::Unique(nullptr, expected_bytes_allocated, in_out.data(), num_selected_out.data(), num_items));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  REQUIRE(cudaSuccess == cub::DeviceSelect::Unique(in_out.data(), num_selected_out.data(), num_items, env));

  constexpr cuda::std::array<value_t, 5> expected_output{0, 2, 9, 5, 8};
  constexpr unsigned int expected_num_selected = 5;

  REQUIRE(c2h::read_single(stream, num_selected_out) == expected_num_selected);
  require_selected_output(stream, in_out, expected_output);
}

CUB_TEST_CASE("Device select unique in-place with custom equality_op uses custom stream", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  using value_t     = int;
  using num_items_t = int;

  const num_items_t num_items = 8;
  auto in_out                 = c2h::make_device_buffer<value_t>(stream, {0, 3, 6, 1, 4, 7, 2, 5});
  auto num_selected_out       = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const eq_mod3_t<value_t> eq_mod3{};

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::Unique(
            nullptr, expected_bytes_allocated, in_out.data(), num_selected_out.data(), num_items, eq_mod3));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  REQUIRE(cudaSuccess == cub::DeviceSelect::Unique(in_out.data(), num_selected_out.data(), num_items, eq_mod3, env));

  constexpr cuda::std::array<value_t, 3> expected_output{0, 1, 2};
  constexpr unsigned int expected_num_selected = 3;

  REQUIRE(c2h::read_single(stream, num_selected_out) == expected_num_selected);
  require_selected_output(stream, in_out, expected_output);
}

#if TEST_LAUNCH != 1

struct less_than_5_t
{
  __host__ __device__ bool operator()(int val) const
  {
    return val < 5;
  }
};

struct even_flag_t
{
  __host__ __device__ bool operator()(int flag) const
  {
    return (flag % 2) == 0;
  }
};

template <unsigned int BlockThreads>
struct select_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::SelectPolicy
  {
    return {cub::SelectAlgorithm::lookback,
            {static_cast<int>(BlockThreads),
             10,
             cub::BLOCK_LOAD_DIRECT,
             cub::LOAD_DEFAULT,
             cub::BLOCK_SCAN_WARP_SCANS,
             cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450}}};
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

CUB_TEST("DeviceSelect::If can be tuned", "[select][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto in                            = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto out                                 = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto num_selected_out                    = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  auto block_size_out                      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<less_than_5_t> select_op{block_size_out.data()};

  const auto env = cuda::execution::tune(select_tuning<target_block_size>{});

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_if(in.data(), out.data(), num_selected_out.data(), 8, select_op, env);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == 4);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), block_size_out) == target_block_size);
}

CUB_TEST("DeviceSelect::If in-place can be tuned", "[select][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto in_out                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto num_selected_out                    = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  auto block_size_out                      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<less_than_5_t> select_op{block_size_out.data()};

  const auto env = cuda::execution::tune(select_tuning<target_block_size>{});

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::If(in_out.data(), num_selected_out.data(), 8, select_op, env));
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == 4);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), block_size_out) == target_block_size);
}

CUB_TEST("DeviceSelect::Flagged can be tuned", "[select][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto in                            = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto out                                 = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto num_selected_out                    = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  auto block_size_out                      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_constant_iterator flags_begin(1, block_size_out.data());

  const auto env = cuda::execution::tune(select_tuning<target_block_size>{});

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_flagged(in.data(), flags_begin, out.data(), num_selected_out.data(), 8, env);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == 8);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), block_size_out) == target_block_size);
}

CUB_TEST("DeviceSelect::Flagged in-place can be tuned", "[select][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto in_out                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto num_selected_out                    = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  auto block_size_out                      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_constant_iterator flags_begin(1, block_size_out.data());

  const auto env = cuda::execution::tune(select_tuning<target_block_size>{});

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess == cub::DeviceSelect::Flagged(in_out.data(), flags_begin, num_selected_out.data(), 8, env));
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == 8);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), block_size_out) == target_block_size);
}

CUB_TEST("DeviceSelect::FlaggedIf can be tuned", "[select][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto in                            = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto flags                         = c2h::make_device_buffer<int>(stream, {2, 1, 2, 1, 2, 1, 2, 1});
  auto out                                 = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto num_selected_out                    = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  auto block_size_out                      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<even_flag_t> select_op{block_size_out.data()};

  const auto env = cuda::execution::tune(select_tuning<target_block_size>{});

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_flagged_if(in.data(), flags.data(), out.data(), num_selected_out.data(), 8, select_op, env);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == 4);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), block_size_out) == target_block_size);
}

CUB_TEST("DeviceSelect::FlaggedIf in-place can be tuned", "[select][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  auto in_out                              = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  const auto flags                         = c2h::make_device_buffer<int>(stream, {2, 1, 2, 1, 2, 1, 2, 1});
  auto num_selected_out                    = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  auto block_size_out                      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<even_flag_t> select_op{block_size_out.data()};

  const auto env = cuda::execution::tune(select_tuning<target_block_size>{});

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::FlaggedIf(in_out.data(), flags.data(), num_selected_out.data(), 8, select_op, env));
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == 4);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), block_size_out) == target_block_size);
}

CUB_TEST("DeviceSelect::Unique can be tuned", "[select][device]", CUB_SMALL, block_sizes)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  const auto in                            = c2h::make_device_buffer<int>(stream, {0, 0, 1, 1, 2, 2, 3, 3});
  auto out                                 = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto num_selected_out                    = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);
  auto block_size_out                      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  using eq_op_t = block_size_extracting_op<cuda::std::equal_to<>>;
  const eq_op_t equality_op{block_size_out.data()};

  const auto env = cuda::execution::tune(select_tuning<target_block_size>{});

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_unique(in.data(), out.data(), num_selected_out.data(), 8, equality_op, env);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == 4);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), block_size_out) == target_block_size);
}

template <unsigned int BlockThreads>
struct select_tuning_transform
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::SelectPolicy policy) const
    -> cub::SelectPolicy
  {
    policy.lookback.threads_per_block = static_cast<int>(BlockThreads);
    return policy;
  }
};

CUB_TEST("DeviceSelect::If tuning can be modified", "[select][device]", CUB_SMALL)
{
  const auto stream = c2h::make_current_device_stream();

  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  const auto in                            = c2h::make_device_buffer<int>(stream, {1, 2, 3, 4, 5, 6, 7, 8});
  auto out                                 = c2h::make_device_buffer<int>(stream, 8, cuda::no_init);
  auto num_selected_out                    = c2h::make_device_buffer<unsigned int>(stream, 1, cuda::no_init);
  auto block_size_out                      = c2h::make_device_buffer<unsigned int>(stream, 1, 0u);

  const block_size_extracting_op<less_than_5_t> select_op{block_size_out.data()};

  {
    // Complete setup before invoking an environment without a stream.
    stream.sync();
    device_select_if(in.data(), out.data(), num_selected_out.data(), 8, select_op, cuda::std::execution::env<>{});
    const unsigned int default_block_size = c2h::read_single(c2h::default_stream_ref(), block_size_out);
    REQUIRE(default_block_size != target_block_size);
    c2h::fill(stream, block_size_out, 0u);
  }

  const auto env = cuda::execution::tune(select_tuning_transform<target_block_size>{});

  // Complete setup before invoking an environment without a stream.
  stream.sync();
  device_select_if(in.data(), out.data(), num_selected_out.data(), 8, select_op, env);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), num_selected_out) == 4);
  REQUIRE(c2h::read_single(c2h::default_stream_ref(), block_size_out) == target_block_size);
}

#endif // TEST_LAUNCH != 1

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test SelectPolicy properties", "[select][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::SelectPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::SelectPolicy>);

  // aggregate init
  constexpr auto p1 = cub::SelectPolicy{
    cub::SelectAlgorithm::lookback,
    {128,
     10,
     cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
     cub::CacheLoadModifier::LOAD_DEFAULT,
     cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
     cub::LookbackDelayPolicy{cub::LookbackDelayAlgorithm::fixed_delay, 350, 450},
     cub::detail::LoadPrefetch::l2}};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::SelectPolicy{
    .algorithm = cub::SelectAlgorithm::lookback,
    .lookback  = cub::SelectLookbackPolicy{
      .threads_per_block = 128,
      .items_per_thread  = 10,
      .load_algorithm    = cub::BlockLoadAlgorithm::BLOCK_LOAD_DIRECT,
      .load_modifier     = cub::CacheLoadModifier::LOAD_DEFAULT,
      .scan_algorithm    = cub::BlockScanAlgorithm::BLOCK_SCAN_WARP_SCANS,
      .lookback_delay =
        cub::LookbackDelayPolicy{
          .kind = cub::LookbackDelayAlgorithm::fixed_delay, .delay = 350, .l2_write_latency = 450},
      ._load_prefetch = cub::detail::LoadPrefetch::l2}};
#  else // _CCCL_STD_VER >= 2020
  constexpr auto p2 = p1;
#  endif // _CCCL_STD_VER >= 2020

  // comparison
  STATIC_REQUIRE(p1 == p2);
  STATIC_REQUIRE_FALSE(p1 != p2);

  auto to_string = [](const auto& p) {
    std::ostringstream os;
    os << p;
    // the stream that CUB logs the policy with must format it like a standard stream with std::boolalpha
    std::ostringstream alpha_os;
    alpha_os << std::boolalpha << p;
    cub::detail::log_stream log_os;
    log_os << p;
    REQUIRE(alpha_os.str() == log_os.c_str());
    return os.str();
  };
  REQUIRE(
    to_string(p1)
    == "SelectPolicy { .algorithm = SelectAlgorithm::lookback"
       ", .lookback = SelectLookbackPolicy { .threads_per_block = 128, .items_per_thread = 10"
       ", .load_algorithm = BLOCK_LOAD_DIRECT, .load_modifier = LOAD_DEFAULT"
       ", .scan_algorithm = BLOCK_SCAN_WARP_SCANS"
       ", .lookback_delay = LookbackDelayPolicy { .kind = LookbackDelayAlgorithm::fixed_delay"
       ", .delay = 350, .l2_write_latency = 450 }"
       ", ._load_prefetch = detail::LoadPrefetch::l2 } }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
