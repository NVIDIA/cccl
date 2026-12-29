// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/agent/agent_histogram.cuh> // IWYU pragma: keep
#include <cub/block/block_load.cuh> // IWYU pragma: keep
#include <cub/detail/logging.cuh> // IWYU pragma: keep
#include <cub/device/device_histogram.cuh>
#include <cub/device/dispatch/tuning/tuning_histogram.cuh> // IWYU pragma: keep
#include <cub/thread/thread_load.cuh> // IWYU pragma: keep

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/devices>
#include <cuda/std/array>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cstddef>
#include <sstream> // IWYU pragma: keep

#include "block_size_extracting_helpers.h" // IWYU pragma: keep
#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "stream_registry_factory.h" // IWYU pragma: keep
#include <c2h/catch2_test_helper.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceHistogram::HistogramEven, histogram_even);
DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceHistogram::HistogramRange, histogram_range);

DECLARE_TMPL_LAUNCH_WRAPPER_ENV(
  cub::DeviceHistogram::MultiHistogramEven,
  multi_histogram_even,
  ESCAPE_LIST(int Channels, int ActiveChannels),
  ESCAPE_LIST(Channels, ActiveChannels));

DECLARE_TMPL_LAUNCH_WRAPPER_ENV(
  cub::DeviceHistogram::MultiHistogramRange,
  multi_histogram_range,
  ESCAPE_LIST(int Channels, int ActiveChannels),
  ESCAPE_LIST(Channels, ActiveChannels));

// %PARAM% TEST_LAUNCH lid 0:1:2

#include <cuda/execution.tune.h> // IWYU pragma: keep

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

#if TEST_LAUNCH == 0

CUB_TEST_CASE("DeviceHistogram::HistogramEven works with default environment", "[histogram][device]", CUB_SMALL)
{
  auto d_samples        = c2h::device_vector<int>{0, 2, 1, 0, 3, 4, 2, 1};
  const int num_samples = static_cast<int>(d_samples.size());
  const int num_levels  = 6;
  const int lower_level = 0;
  const int upper_level = 5;
  auto d_histogram      = c2h::device_vector<int>(num_levels - 1, 0);

  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramEven(
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      num_samples));

  const c2h::device_vector<int> expected{2, 2, 2, 1, 1};
  REQUIRE(d_histogram == expected);
}

CUB_TEST_CASE("DeviceHistogram::HistogramEven works with user provided memory and environment",
              "[histogram][device]",
              CUB_SMALL)
{
  auto d_samples   = c2h::device_vector<int>{0, 2, 1, 0, 3, 4, 2, 1};
  int num_samples  = static_cast<int>(d_samples.size());
  int num_levels   = 6;
  int lower_level  = 0;
  int upper_level  = 5;
  auto d_histogram = c2h::device_vector<int>(num_levels - 1, 0);

  c2h::device_vector<int> expected{2, 2, 2, 1, 1};

  size_t expected_bytes_allocated{};
  auto error = cub::DeviceHistogram::HistogramEven(
    nullptr,
    expected_bytes_allocated,
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    lower_level,
    upper_level,
    num_samples);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  auto d_temp        = c2h::device_vector<uint8_t>(expected_bytes_allocated, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(d_temp.data());

  const auto test_histogram_even = [&](const auto& env) {
    size_t num_bytes = 0;
    error            = cub::DeviceHistogram::HistogramEven(
      nullptr,
      num_bytes,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      num_samples,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
    REQUIRE(expected_bytes_allocated == num_bytes);

    error = cub::DeviceHistogram::HistogramEven(
      temp_storage,
      num_bytes,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      num_samples,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    // Verify result
    REQUIRE(d_histogram == expected);
  };

  test_with_custom_streams(test_histogram_even);
}

CUB_TEST_CASE("DeviceHistogram::HistogramRange works with default environment", "[histogram][device]", CUB_SMALL)
{
  auto d_samples        = c2h::device_vector<float>{2.2f, 6.1f, 7.5f, 2.9f, 3.5f, 0.3f, 2.9f, 2.1f};
  const int num_samples = static_cast<int>(d_samples.size());
  auto d_levels         = c2h::device_vector<float>{0.0f, 2.0f, 4.0f, 6.0f, 8.0f};
  const int num_levels  = static_cast<int>(d_levels.size());
  auto d_histogram      = c2h::device_vector<int>(num_levels - 1, 0);

  REQUIRE(cudaSuccess
          == cub::DeviceHistogram::HistogramRange(
            thrust::raw_pointer_cast(d_samples.data()),
            thrust::raw_pointer_cast(d_histogram.data()),
            num_levels,
            thrust::raw_pointer_cast(d_levels.data()),
            num_samples));

  const c2h::device_vector<int> expected{1, 5, 0, 2};
  REQUIRE(d_histogram == expected);
}

CUB_TEST_CASE("DeviceHistogram::HistogramRange works with user provided memory and environment",
              "[histogram][device]",
              CUB_SMALL)
{
  auto d_samples   = c2h::device_vector<float>{2.2f, 6.1f, 7.5f, 2.9f, 3.5f, 0.3f, 2.9f, 2.1f};
  int num_samples  = static_cast<int>(d_samples.size());
  auto d_levels    = c2h::device_vector<float>{0.0f, 2.0f, 4.0f, 6.0f, 8.0f};
  int num_levels   = static_cast<int>(d_levels.size());
  auto d_histogram = c2h::device_vector<int>(num_levels - 1, 0);

  c2h::device_vector<int> expected{1, 5, 0, 2};

  size_t expected_bytes_allocated{};
  auto error = cub::DeviceHistogram::HistogramRange(
    nullptr,
    expected_bytes_allocated,
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    thrust::raw_pointer_cast(d_levels.data()),
    num_samples);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  auto d_temp        = c2h::device_vector<uint8_t>(expected_bytes_allocated, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(d_temp.data());

  const auto test_histogram_range = [&](const auto& env) {
    size_t num_bytes = 0;
    error            = cub::DeviceHistogram::HistogramRange(
      nullptr,
      num_bytes,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      num_samples,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
    REQUIRE(expected_bytes_allocated == num_bytes);

    error = cub::DeviceHistogram::HistogramRange(
      temp_storage,
      num_bytes,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      num_samples,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    // Verify result
    REQUIRE(d_histogram == expected);
  };

  test_with_custom_streams(test_histogram_range);
}

CUB_TEST_CASE("DeviceHistogram::MultiHistogramEven works with default environment", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  // 2 items: (R=0, G=2, B=1, A=255), (R=3, G=4, B=2, A=128)
  auto d_samples      = c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128};
  const int num_items = 2;

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels            = {5, 5, 5};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> lower_level = {0, 0, 0};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> upper_level = {4, 4, 4};

  auto d_histogram_r = c2h::device_vector<int>(4, 0);
  auto d_histogram_g = c2h::device_vector<int>(4, 0);
  auto d_histogram_b = c2h::device_vector<int>(4, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  REQUIRE(cudaSuccess
          == cub::DeviceHistogram::MultiHistogramEven<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
            thrust::raw_pointer_cast(d_samples.data()), d_histogram, num_levels, lower_level, upper_level, num_items));

  const c2h::device_vector<int> expected_r{1, 0, 0, 1};
  const c2h::device_vector<int> expected_g{0, 0, 1, 0};
  const c2h::device_vector<int> expected_b{0, 1, 1, 0};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);
}

CUB_TEST_CASE("DeviceHistogram::MultiHistogramRange works with default environment", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  // 2 items: (R=0, G=2, B=1, A=255), (R=3, G=4, B=2, A=128)
  auto d_samples      = c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128};
  const int num_items = 2;

  auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels = {3, 3, 4};

  const cuda::std::array<const unsigned char*, NUM_ACTIVE_CHANNELS> d_levels = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, 0);
  auto d_histogram_g = c2h::device_vector<int>(2, 0);
  auto d_histogram_b = c2h::device_vector<int>(3, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  REQUIRE(cudaSuccess
          == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
            thrust::raw_pointer_cast(d_samples.data()), d_histogram, num_levels, d_levels, num_items));

  const c2h::device_vector<int> expected_r{1, 1};
  const c2h::device_vector<int> expected_g{1, 1};
  const c2h::device_vector<int> expected_b{0, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);
}

CUB_TEST_CASE("DeviceHistogram::HistogramEven 2D works with default environment", "[histogram][device]", CUB_SMALL)
{
  // 2 rows, 3 samples per row, stride of 4 (1 padding element)
  auto d_samples                = c2h::device_vector<int>{0, 1, 2, -1, 1, 2, 0, -1};
  const int num_levels          = 4;
  const int lower_level         = 0;
  const int upper_level         = 3;
  const int num_row_samples     = 3;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 4 * sizeof(int);
  auto d_histogram              = c2h::device_vector<int>(num_levels - 1, 0);

  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramEven(
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      num_row_samples,
      num_rows,
      row_stride_bytes));

  const c2h::device_vector<int> expected{2, 2, 2};
  REQUIRE(d_histogram == expected);
}

CUB_TEST_CASE("DeviceHistogram::HistogramRange 2D works with default environment", "[histogram][device]", CUB_SMALL)
{
  auto d_samples                = c2h::device_vector<int>{0, 1, 2, -1, 1, 2, 0, -1};
  auto d_levels                 = c2h::device_vector<int>{0, 1, 2, 3};
  const int num_levels          = static_cast<int>(d_levels.size());
  const int num_row_samples     = 3;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 4 * sizeof(int);
  auto d_histogram              = c2h::device_vector<int>(num_levels - 1, 0);

  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramRange(
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      num_row_samples,
      num_rows,
      row_stride_bytes));

  const c2h::device_vector<int> expected{2, 2, 2};
  REQUIRE(d_histogram == expected);
}

CUB_TEST_CASE("DeviceHistogram::MultiHistogramEven 2D works with default environment", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  // 2 rows, 2 items per row, stride includes 1 extra item of padding
  // Row 0: (R=0, G=2, B=1, A=255), (R=3, G=4, B=2, A=128), (PAD, PAD, PAD, PAD)
  // Row 1: (R=1, G=1, B=3, A=200), (R=2, G=3, B=0, A=100), (PAD, PAD, PAD, PAD)
  auto d_samples =
    c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128, 0, 0, 0, 0, 1, 1, 3, 200, 2, 3, 0, 100, 0, 0, 0, 0};

  const int num_row_items       = 2;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 3 * NUM_CHANNELS * sizeof(unsigned char); // 3 items wide, 2 used

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels            = {5, 5, 5};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> lower_level = {0, 0, 0};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> upper_level = {4, 4, 4};

  auto d_histogram_r = c2h::device_vector<int>(4, 0);
  auto d_histogram_g = c2h::device_vector<int>(4, 0);
  auto d_histogram_b = c2h::device_vector<int>(4, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramEven<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      lower_level,
      upper_level,
      num_row_items,
      num_rows,
      row_stride_bytes));

  // R: 0,3,1,2 → bin[0]=1, bin[1]=1, bin[2]=1, bin[3]=1
  const c2h::device_vector<int> expected_r{1, 1, 1, 1};
  // G: 2,4,1,3 → bin[1]=1, bin[2]=1, bin[3]=1 (4 out of range)
  const c2h::device_vector<int> expected_g{0, 1, 1, 1};
  // B: 1,2,3,0 → bin[0]=1, bin[1]=1, bin[2]=1, bin[3]=1
  const c2h::device_vector<int> expected_b{1, 1, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);
}

CUB_TEST_CASE("DeviceHistogram::MultiHistogramRange 2D works with default environment", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  // Same layout as MultiHistogramEven 2D test
  auto d_samples =
    c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128, 0, 0, 0, 0, 1, 1, 3, 200, 2, 3, 0, 100, 0, 0, 0, 0};

  const int num_row_items       = 2;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 3 * NUM_CHANNELS * sizeof(unsigned char);

  auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels = {3, 3, 4};

  const cuda::std::array<const unsigned char*, NUM_ACTIVE_CHANNELS> d_levels = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, 0);
  auto d_histogram_g = c2h::device_vector<int>(2, 0);
  auto d_histogram_b = c2h::device_vector<int>(3, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      d_levels,
      num_row_items,
      num_rows,
      row_stride_bytes));

  // R: 0,3,1,2 → [0,2)=2, [2,4)=2
  const c2h::device_vector<int> expected_r{2, 2};
  // G: 2,4,1,3 → [0,3)=2, [3,5)=2
  const c2h::device_vector<int> expected_g{2, 2};
  // B: 1,2,3,0 → [0,1)=1, [1,2)=1, [2,3)=1 (3 out of range)
  const c2h::device_vector<int> expected_b{1, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);
}

#endif

CUB_TEST("DeviceHistogram::HistogramEven uses environment", "[histogram][device]", CUB_SMALL)
{
  auto d_samples        = c2h::device_vector<int>{0, 2, 1, 0, 3, 4, 2, 1};
  const int num_samples = static_cast<int>(d_samples.size());
  const int num_levels  = 6;
  const int lower_level = 0;
  const int upper_level = 5;
  auto d_histogram      = c2h::device_vector<int>(num_levels - 1, 0);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramEven(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      num_samples));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  histogram_even(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    lower_level,
    upper_level,
    num_samples,
    env);

  const c2h::device_vector<int> expected{2, 2, 2, 1, 1};
  REQUIRE(d_histogram == expected);
}

CUB_TEST_CASE("DeviceHistogram::HistogramEven uses custom stream", "[histogram][device]", CUB_SMALL)
{
  auto d_samples        = c2h::device_vector<int>{0, 2, 1, 0, 3, 4, 2, 1};
  const int num_samples = static_cast<int>(d_samples.size());
  const int num_levels  = 6;
  const int lower_level = 0;
  const int upper_level = 5;
  auto d_histogram      = c2h::device_vector<int>(num_levels - 1, 0);

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramEven(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      num_samples));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  histogram_even(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    lower_level,
    upper_level,
    num_samples,
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected{2, 2, 2, 1, 1};
  REQUIRE(d_histogram == expected);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

CUB_TEST("DeviceHistogram::HistogramRange uses environment", "[histogram][device]", CUB_SMALL)
{
  auto d_samples        = c2h::device_vector<float>{2.2f, 6.1f, 7.5f, 2.9f, 3.5f, 0.3f, 2.9f, 2.1f};
  const int num_samples = static_cast<int>(d_samples.size());
  auto d_levels         = c2h::device_vector<float>{0.0f, 2.0f, 4.0f, 6.0f, 8.0f};
  const int num_levels  = static_cast<int>(d_levels.size());
  auto d_histogram      = c2h::device_vector<int>(num_levels - 1, 0);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramRange(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      num_samples));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  histogram_range(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    thrust::raw_pointer_cast(d_levels.data()),
    num_samples,
    env);

  const c2h::device_vector<int> expected{1, 5, 0, 2};
  REQUIRE(d_histogram == expected);
}

CUB_TEST_CASE("DeviceHistogram::HistogramRange uses custom stream", "[histogram][device]", CUB_SMALL)
{
  auto d_samples        = c2h::device_vector<float>{2.2f, 6.1f, 7.5f, 2.9f, 3.5f, 0.3f, 2.9f, 2.1f};
  const int num_samples = static_cast<int>(d_samples.size());
  auto d_levels         = c2h::device_vector<float>{0.0f, 2.0f, 4.0f, 6.0f, 8.0f};
  const int num_levels  = static_cast<int>(d_levels.size());
  auto d_histogram      = c2h::device_vector<int>(num_levels - 1, 0);

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramRange(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      num_samples));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  histogram_range(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    thrust::raw_pointer_cast(d_levels.data()),
    num_samples,
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected{1, 5, 0, 2};
  REQUIRE(d_histogram == expected);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

CUB_TEST("DeviceHistogram::MultiHistogramEven uses environment", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples      = c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128};
  const int num_items = 2;

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels            = {5, 5, 5};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> lower_level = {0, 0, 0};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> upper_level = {4, 4, 4};

  auto d_histogram_r = c2h::device_vector<int>(4, 0);
  auto d_histogram_g = c2h::device_vector<int>(4, 0);
  auto d_histogram_b = c2h::device_vector<int>(4, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramEven<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      lower_level,
      upper_level,
      num_items));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  multi_histogram_even<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    thrust::raw_pointer_cast(d_samples.data()), d_histogram, num_levels, lower_level, upper_level, num_items, env);

  const c2h::device_vector<int> expected_r{1, 0, 0, 1};
  const c2h::device_vector<int> expected_g{0, 0, 1, 0};
  const c2h::device_vector<int> expected_b{0, 1, 1, 0};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);
}

CUB_TEST_CASE("DeviceHistogram::MultiHistogramEven uses custom stream", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples      = c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128};
  const int num_items = 2;

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels            = {5, 5, 5};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> lower_level = {0, 0, 0};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> upper_level = {4, 4, 4};

  auto d_histogram_r = c2h::device_vector<int>(4, 0);
  auto d_histogram_g = c2h::device_vector<int>(4, 0);
  auto d_histogram_b = c2h::device_vector<int>(4, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramEven<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      lower_level,
      upper_level,
      num_items));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  multi_histogram_even<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    thrust::raw_pointer_cast(d_samples.data()), d_histogram, num_levels, lower_level, upper_level, num_items, env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected_r{1, 0, 0, 1};
  const c2h::device_vector<int> expected_g{0, 0, 1, 0};
  const c2h::device_vector<int> expected_b{0, 1, 1, 0};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

#if TEST_LAUNCH == 0
CUB_TEST("DeviceHistogram::MultiHistogramRange works with user provided memory and environment",
         "[histogram][device]",
         CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples = c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128};
  int num_items  = 2;

  auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels = {3, 3, 4};

  cuda::std::array<const unsigned char*, NUM_ACTIVE_CHANNELS> d_levels = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, 0);
  auto d_histogram_g = c2h::device_vector<int>(2, 0);
  auto d_histogram_b = c2h::device_vector<int>(3, 0);

  cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  const c2h::device_vector<int> expected_r{1, 1};
  const c2h::device_vector<int> expected_g{1, 1};
  const c2h::device_vector<int> expected_b{0, 1, 1};

  size_t expected_bytes_allocated{};
  auto error = cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    nullptr,
    expected_bytes_allocated,
    thrust::raw_pointer_cast(d_samples.data()),
    d_histogram,
    num_levels,
    d_levels,
    num_items);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  auto d_temp        = c2h::device_vector<uint8_t>(expected_bytes_allocated, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(d_temp.data());

  const auto test_multi_histogram_range = [&](const auto& env) {
    size_t num_bytes = 0;
    error            = cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr, num_bytes, thrust::raw_pointer_cast(d_samples.data()), d_histogram, num_levels, d_levels, num_items, env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
    REQUIRE(expected_bytes_allocated == num_bytes);

    error = cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      temp_storage,
      num_bytes,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      d_levels,
      num_items,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    // Verify result
    REQUIRE(d_histogram_r == expected_r);
    REQUIRE(d_histogram_g == expected_g);
    REQUIRE(d_histogram_b == expected_b);
  };

  test_with_custom_streams(test_multi_histogram_range);
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceHistogram::MultiHistogramRange uses environment", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples      = c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128};
  const int num_items = 2;

  auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels = {3, 3, 4};

  const cuda::std::array<const unsigned char*, NUM_ACTIVE_CHANNELS> d_levels = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, 0);
  auto d_histogram_g = c2h::device_vector<int>(2, 0);
  auto d_histogram_b = c2h::device_vector<int>(3, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      d_levels,
      num_items));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  multi_histogram_range<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    thrust::raw_pointer_cast(d_samples.data()), d_histogram, num_levels, d_levels, num_items, env);

  const c2h::device_vector<int> expected_r{1, 1};
  const c2h::device_vector<int> expected_g{1, 1};
  const c2h::device_vector<int> expected_b{0, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);
}

CUB_TEST_CASE("DeviceHistogram::MultiHistogramRange uses custom stream", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples      = c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128};
  const int num_items = 2;

  auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels = {3, 3, 4};

  const cuda::std::array<const unsigned char*, NUM_ACTIVE_CHANNELS> d_levels = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, 0);
  auto d_histogram_g = c2h::device_vector<int>(2, 0);
  auto d_histogram_b = c2h::device_vector<int>(3, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      d_levels,
      num_items));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  multi_histogram_range<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    thrust::raw_pointer_cast(d_samples.data()), d_histogram, num_levels, d_levels, num_items, env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected_r{1, 1};
  const c2h::device_vector<int> expected_g{1, 1};
  const c2h::device_vector<int> expected_b{0, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

CUB_TEST("DeviceHistogram::HistogramEven 2D uses environment", "[histogram][device]", CUB_SMALL)
{
  auto d_samples                = c2h::device_vector<int>{0, 1, 2, -1, 1, 2, 0, -1};
  const int num_levels          = 4;
  const int lower_level         = 0;
  const int upper_level         = 3;
  const int num_row_samples     = 3;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 4 * sizeof(int);
  auto d_histogram              = c2h::device_vector<int>(num_levels - 1, 0);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramEven(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      num_row_samples,
      num_rows,
      row_stride_bytes));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  histogram_even(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    lower_level,
    upper_level,
    num_row_samples,
    num_rows,
    row_stride_bytes,
    env);

  const c2h::device_vector<int> expected{2, 2, 2};
  REQUIRE(d_histogram == expected);
}

CUB_TEST_CASE("DeviceHistogram::HistogramEven 2D uses custom stream", "[histogram][device]", CUB_SMALL)
{
  auto d_samples                = c2h::device_vector<int>{0, 1, 2, -1, 1, 2, 0, -1};
  const int num_levels          = 4;
  const int lower_level         = 0;
  const int upper_level         = 3;
  const int num_row_samples     = 3;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 4 * sizeof(int);
  auto d_histogram              = c2h::device_vector<int>(num_levels - 1, 0);

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramEven(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      num_row_samples,
      num_rows,
      row_stride_bytes));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  histogram_even(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    lower_level,
    upper_level,
    num_row_samples,
    num_rows,
    row_stride_bytes,
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected{2, 2, 2};
  REQUIRE(d_histogram == expected);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

CUB_TEST("DeviceHistogram::HistogramRange 2D uses environment", "[histogram][device]", CUB_SMALL)
{
  auto d_samples                = c2h::device_vector<int>{0, 1, 2, -1, 1, 2, 0, -1};
  auto d_levels                 = c2h::device_vector<int>{0, 1, 2, 3};
  const int num_levels          = static_cast<int>(d_levels.size());
  const int num_row_samples     = 3;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 4 * sizeof(int);
  auto d_histogram              = c2h::device_vector<int>(num_levels - 1, 0);

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramRange(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      num_row_samples,
      num_rows,
      row_stride_bytes));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  histogram_range(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    thrust::raw_pointer_cast(d_levels.data()),
    num_row_samples,
    num_rows,
    row_stride_bytes,
    env);

  const c2h::device_vector<int> expected{2, 2, 2};
  REQUIRE(d_histogram == expected);
}

CUB_TEST_CASE("DeviceHistogram::HistogramRange 2D uses custom stream", "[histogram][device]", CUB_SMALL)
{
  auto d_samples                = c2h::device_vector<int>{0, 1, 2, -1, 1, 2, 0, -1};
  auto d_levels                 = c2h::device_vector<int>{0, 1, 2, 3};
  const int num_levels          = static_cast<int>(d_levels.size());
  const int num_row_samples     = 3;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 4 * sizeof(int);
  auto d_histogram              = c2h::device_vector<int>(num_levels - 1, 0);

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::HistogramRange(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      num_row_samples,
      num_rows,
      row_stride_bytes));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  histogram_range(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    thrust::raw_pointer_cast(d_levels.data()),
    num_row_samples,
    num_rows,
    row_stride_bytes,
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected{2, 2, 2};
  REQUIRE(d_histogram == expected);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

CUB_TEST("DeviceHistogram::MultiHistogramEven 2D uses environment", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples =
    c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128, 0, 0, 0, 0, 1, 1, 3, 200, 2, 3, 0, 100, 0, 0, 0, 0};

  const int num_row_items       = 2;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 3 * NUM_CHANNELS * sizeof(unsigned char);

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels            = {5, 5, 5};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> lower_level = {0, 0, 0};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> upper_level = {4, 4, 4};

  auto d_histogram_r = c2h::device_vector<int>(4, 0);
  auto d_histogram_g = c2h::device_vector<int>(4, 0);
  auto d_histogram_b = c2h::device_vector<int>(4, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramEven<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      lower_level,
      upper_level,
      num_row_items,
      num_rows,
      row_stride_bytes));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  multi_histogram_even<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    thrust::raw_pointer_cast(d_samples.data()),
    d_histogram,
    num_levels,
    lower_level,
    upper_level,
    num_row_items,
    num_rows,
    row_stride_bytes,
    env);

  const c2h::device_vector<int> expected_r{1, 1, 1, 1};
  const c2h::device_vector<int> expected_g{0, 1, 1, 1};
  const c2h::device_vector<int> expected_b{1, 1, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);
}

CUB_TEST_CASE("DeviceHistogram::MultiHistogramEven 2D uses custom stream", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples =
    c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128, 0, 0, 0, 0, 1, 1, 3, 200, 2, 3, 0, 100, 0, 0, 0, 0};

  const int num_row_items       = 2;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 3 * NUM_CHANNELS * sizeof(unsigned char);

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels            = {5, 5, 5};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> lower_level = {0, 0, 0};
  const cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> upper_level = {4, 4, 4};

  auto d_histogram_r = c2h::device_vector<int>(4, 0);
  auto d_histogram_g = c2h::device_vector<int>(4, 0);
  auto d_histogram_b = c2h::device_vector<int>(4, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramEven<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      lower_level,
      upper_level,
      num_row_items,
      num_rows,
      row_stride_bytes));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  multi_histogram_even<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    thrust::raw_pointer_cast(d_samples.data()),
    d_histogram,
    num_levels,
    lower_level,
    upper_level,
    num_row_items,
    num_rows,
    row_stride_bytes,
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected_r{1, 1, 1, 1};
  const c2h::device_vector<int> expected_g{0, 1, 1, 1};
  const c2h::device_vector<int> expected_b{1, 1, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

#if TEST_LAUNCH == 0
CUB_TEST_CASE("DeviceHistogram::MultiHistogramEven works with user provided memory and environment",
              "[histogram][device]",
              CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples =
    c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128, 0, 0, 0, 0, 1, 1, 3, 200, 2, 3, 0, 100, 0, 0, 0, 0};

  int num_row_items       = 2;
  int num_rows            = 2;
  size_t row_stride_bytes = 3 * NUM_CHANNELS * sizeof(unsigned char);

  cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels            = {5, 5, 5};
  cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> lower_level = {0, 0, 0};
  cuda::std::array<unsigned char, NUM_ACTIVE_CHANNELS> upper_level = {4, 4, 4};

  auto d_histogram_r = c2h::device_vector<int>(4, 0);
  auto d_histogram_g = c2h::device_vector<int>(4, 0);
  auto d_histogram_b = c2h::device_vector<int>(4, 0);

  cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  c2h::device_vector<int> expected_r{1, 1, 1, 1};
  c2h::device_vector<int> expected_g{0, 1, 1, 1};
  c2h::device_vector<int> expected_b{1, 1, 1, 1};

  size_t expected_bytes_allocated{};
  auto error = cub::DeviceHistogram::MultiHistogramEven<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    nullptr,
    expected_bytes_allocated,
    thrust::raw_pointer_cast(d_samples.data()),
    d_histogram,
    num_levels,
    lower_level,
    upper_level,
    num_row_items,
    num_rows,
    row_stride_bytes);
  REQUIRE(error == cudaSuccess);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  auto d_temp        = c2h::device_vector<uint8_t>(expected_bytes_allocated, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(d_temp.data());

  const auto test_multi_histogram_even = [&](const auto& env) {
    size_t num_bytes = 0;
    error            = cub::DeviceHistogram::MultiHistogramEven<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      num_bytes,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      lower_level,
      upper_level,
      num_row_items,
      num_rows,
      row_stride_bytes,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
    REQUIRE(expected_bytes_allocated == num_bytes);

    error = cub::DeviceHistogram::MultiHistogramEven<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      temp_storage,
      num_bytes,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      lower_level,
      upper_level,
      num_row_items,
      num_rows,
      row_stride_bytes,
      env);
    REQUIRE(error == cudaSuccess);
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    // Verify result
    REQUIRE(d_histogram_r == expected_r);
    REQUIRE(d_histogram_g == expected_g);
    REQUIRE(d_histogram_b == expected_b);
  };

  test_with_custom_streams(test_multi_histogram_even);
}
#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceHistogram::MultiHistogramRange 2D uses environment", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples =
    c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128, 0, 0, 0, 0, 1, 1, 3, 200, 2, 3, 0, 100, 0, 0, 0, 0};

  const int num_row_items       = 2;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 3 * NUM_CHANNELS * sizeof(unsigned char);

  auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels = {3, 3, 4};

  const cuda::std::array<const unsigned char*, NUM_ACTIVE_CHANNELS> d_levels = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, 0);
  auto d_histogram_g = c2h::device_vector<int>(2, 0);
  auto d_histogram_b = c2h::device_vector<int>(3, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      d_levels,
      num_row_items,
      num_rows,
      row_stride_bytes));

  const auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  multi_histogram_range<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    thrust::raw_pointer_cast(d_samples.data()),
    d_histogram,
    num_levels,
    d_levels,
    num_row_items,
    num_rows,
    row_stride_bytes,
    env);

  const c2h::device_vector<int> expected_r{2, 2};
  const c2h::device_vector<int> expected_g{2, 2};
  const c2h::device_vector<int> expected_b{1, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);
}

CUB_TEST_CASE("DeviceHistogram::MultiHistogramRange 2D uses custom stream", "[histogram][device]", CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS        = 4;
  [[maybe_unused]] constexpr int NUM_ACTIVE_CHANNELS = 3;

  auto d_samples =
    c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128, 0, 0, 0, 0, 1, 1, 3, 200, 2, 3, 0, 100, 0, 0, 0, 0};

  const int num_row_items       = 2;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 3 * NUM_CHANNELS * sizeof(unsigned char);

  auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels = {3, 3, 4};

  const cuda::std::array<const unsigned char*, NUM_ACTIVE_CHANNELS> d_levels = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, 0);
  auto d_histogram_g = c2h::device_vector<int>(2, 0);
  auto d_histogram_b = c2h::device_vector<int>(3, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  cudaStream_t custom_stream;
  REQUIRE(cudaSuccess == cudaStreamCreate(&custom_stream));

  size_t expected_bytes_allocated{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes_allocated,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      d_levels,
      num_row_items,
      num_rows,
      row_stride_bytes));

  const auto stream_prop = stdexec::prop{cuda::get_stream_t{}, cuda::stream_ref{custom_stream}};
  const auto env         = stdexec::env{stream_prop, expected_allocation_size(expected_bytes_allocated)};

  multi_histogram_range<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    thrust::raw_pointer_cast(d_samples.data()),
    d_histogram,
    num_levels,
    d_levels,
    num_row_items,
    num_rows,
    row_stride_bytes,
    env);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(custom_stream));

  const c2h::device_vector<int> expected_r{2, 2};
  const c2h::device_vector<int> expected_g{2, 2};
  const c2h::device_vector<int> expected_b{1, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);

  REQUIRE(cudaSuccess == cudaStreamDestroy(custom_stream));
}

#if TEST_LAUNCH != 1

template <int BlockThreads>
struct histogram_tuning
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const -> cub::HistogramPolicy
  {
    return {BlockThreads, 1, 1, cub::BLOCK_LOAD_DIRECT, cub::LOAD_DEFAULT, false, cub::SMEM, false, 0};
  }
};

template <int BlockThreads>
struct histogram_tuning_transformer
{
  _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability, cub::HistogramPolicy policy) const
    -> cub::HistogramPolicy
  {
    policy.threads_per_block = BlockThreads;
    return policy;
  }
};

using block_sizes =
  c2h::type_list<cuda::std::integral_constant<unsigned int, 64>, cuda::std::integral_constant<unsigned int, 128>>;

CUB_TEST("DeviceHistogram::HistogramEven can be tuned", "[histogram][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator d_samples(0, thrust::raw_pointer_cast(d_block_size.data()));
  const int num_samples = 256;
  const int num_levels  = 257;
  const int lower_level = 0;
  const int upper_level = 256;
  auto d_histogram      = c2h::device_vector<int>(num_levels - 1, 0);

  const auto env = cuda::execution::tune(histogram_tuning<target_block_size>{});

  histogram_even(
    d_samples, thrust::raw_pointer_cast(d_histogram.data()), num_levels, lower_level, upper_level, num_samples, env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceHistogram::HistogramEven tuning can be modified", "[histogram][device]", CUB_SMALL)
{
  constexpr unsigned int target_block_size = 64; // must be different from any value we use in production
  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator d_samples(0, thrust::raw_pointer_cast(d_block_size.data()));
  const int num_samples = 256;
  const int num_levels  = 257;
  const int lower_level = 0;
  const int upper_level = 256;
  auto d_histogram      = c2h::device_vector<int>(num_levels - 1, thrust::no_init);

  {
    histogram_even(
      d_samples,
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      num_samples,
      stdexec::env{});
    const unsigned int default_block_size = d_block_size[0];
    REQUIRE(default_block_size != target_block_size);
    d_block_size[0] = 0;
  }

  const auto env = cuda::execution::tune(histogram_tuning_transformer<target_block_size>{});

  histogram_even(
    d_samples, thrust::raw_pointer_cast(d_histogram.data()), num_levels, lower_level, upper_level, num_samples, env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceHistogram::HistogramRange can be tuned", "[histogram][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator d_samples(0, thrust::raw_pointer_cast(d_block_size.data()));
  const int num_samples = 256;
  auto d_levels         = c2h::device_vector<int>{0, 128, 256};
  const int num_levels  = static_cast<int>(d_levels.size());
  auto d_histogram      = c2h::device_vector<int>(num_levels - 1, 0);

  const auto env = cuda::execution::tune(histogram_tuning<target_block_size>{});

  histogram_range(
    d_samples,
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    thrust::raw_pointer_cast(d_levels.data()),
    num_samples,
    env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceHistogram::MultiHistogramEven can be tuned", "[histogram][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  constexpr int NUM_CHANNELS               = 4;
  constexpr int NUM_ACTIVE_CHANNELS        = 3;

  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator d_samples(0, thrust::raw_pointer_cast(d_block_size.data()));
  const int num_items = 64;

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels  = {5, 5, 5};
  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> lower_level = {0, 0, 0};
  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> upper_level = {4, 4, 4};

  auto d_histogram_r = c2h::device_vector<int>(4, 0);
  auto d_histogram_g = c2h::device_vector<int>(4, 0);
  auto d_histogram_b = c2h::device_vector<int>(4, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  const auto env = cuda::execution::tune(histogram_tuning<target_block_size>{});

  multi_histogram_even<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
    d_samples, d_histogram, num_levels, lower_level, upper_level, num_items, env);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceHistogram::MultiHistogramRange can be tuned", "[histogram][device]", CUB_SMALL, block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  constexpr int NUM_CHANNELS               = 4;
  constexpr int NUM_ACTIVE_CHANNELS        = 3;

  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator d_samples(0, thrust::raw_pointer_cast(d_block_size.data()));
  const int num_items = 64;

  auto d_levels_r = c2h::device_vector<int>{0, 2, 4};
  auto d_levels_g = c2h::device_vector<int>{0, 2, 4};
  auto d_levels_b = c2h::device_vector<int>{0, 2, 4};

  const cuda::std::array<int, NUM_ACTIVE_CHANNELS> num_levels = {3, 3, 3};

  const cuda::std::array<const int*, NUM_ACTIVE_CHANNELS> d_levels = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, 0);
  auto d_histogram_g = c2h::device_vector<int>(2, 0);
  auto d_histogram_b = c2h::device_vector<int>(2, 0);

  const cuda::std::array<int*, NUM_ACTIVE_CHANNELS> d_histogram = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  const auto env = cuda::execution::tune(histogram_tuning<target_block_size>{});

  multi_histogram_range<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(d_samples, d_histogram, num_levels, d_levels, num_items, env);
  REQUIRE(d_block_size[0] == target_block_size);
}

#endif // TEST_LAUNCH != 1

#if TEST_LAUNCH == 0

// The deprecated raw-array overloads of MultiHistogramRange forward to the cuda::std::array overloads. Like all
// two-phase overloads they never allocate, so they do not go through the launch wrappers and would run identically in
// every TEST_LAUNCH variant. Test them with host launch only.
_CCCL_SUPPRESS_DEPRECATED_PUSH

CUB_TEST_CASE("DeviceHistogram::MultiHistogramRange raw-array overload works with user provided memory and environment",
              "[histogram][device]",
              CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS = 4;
  constexpr int NUM_ACTIVE_CHANNELS           = 3;

  const auto d_samples = c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128};
  const int num_pixels = 2;

  const auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  const auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  const auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  const int num_levels[NUM_ACTIVE_CHANNELS] = {3, 3, 4};

  const unsigned char* const d_levels[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_g = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_b = c2h::device_vector<int>(3, thrust::no_init);

  int* d_histogram[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  const c2h::device_vector<int> expected_r{1, 1};
  const c2h::device_vector<int> expected_g{1, 1};
  const c2h::device_vector<int> expected_b{0, 1, 1};

  size_t expected_bytes{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      d_levels,
      num_pixels));
  auto d_temp        = c2h::device_vector<cuda::std::uint8_t>(expected_bytes, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(d_temp.data());

  const auto test_multi_histogram_range = [&](const auto& env) {
    size_t num_bytes = 0;
    REQUIRE(
      cudaSuccess
      == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
        nullptr,
        num_bytes,
        thrust::raw_pointer_cast(d_samples.data()),
        d_histogram,
        num_levels,
        d_levels,
        num_pixels,
        env));
    REQUIRE(num_bytes == expected_bytes);

    REQUIRE(
      cudaSuccess
      == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
        temp_storage,
        num_bytes,
        thrust::raw_pointer_cast(d_samples.data()),
        d_histogram,
        num_levels,
        d_levels,
        num_pixels,
        env));
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    REQUIRE(d_histogram_r == expected_r);
    REQUIRE(d_histogram_g == expected_g);
    REQUIRE(d_histogram_b == expected_b);
  };

  test_with_custom_streams(test_multi_histogram_range);
}

CUB_TEST_CASE("DeviceHistogram::MultiHistogramRange 2D raw-array overload works with user provided memory and "
              "environment",
              "[histogram][device]",
              CUB_SMALL)
{
  constexpr int NUM_CHANNELS        = 4;
  constexpr int NUM_ACTIVE_CHANNELS = 3;

  const auto d_samples =
    c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128, 0, 0, 0, 0, 1, 1, 3, 200, 2, 3, 0, 100, 0, 0, 0, 0};

  const int num_row_pixels      = 2;
  const int num_rows            = 2;
  const size_t row_stride_bytes = 3 * NUM_CHANNELS * sizeof(unsigned char);

  const auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  const auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  const auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  const int num_levels[NUM_ACTIVE_CHANNELS] = {3, 3, 4};

  const unsigned char* const d_levels[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_g = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_b = c2h::device_vector<int>(3, thrust::no_init);

  int* d_histogram[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  const c2h::device_vector<int> expected_r{2, 2};
  const c2h::device_vector<int> expected_g{2, 2};
  const c2h::device_vector<int> expected_b{1, 1, 1};

  size_t expected_bytes{};
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      expected_bytes,
      thrust::raw_pointer_cast(d_samples.data()),
      d_histogram,
      num_levels,
      d_levels,
      num_row_pixels,
      num_rows,
      row_stride_bytes));
  auto d_temp        = c2h::device_vector<cuda::std::uint8_t>(expected_bytes, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(d_temp.data());

  const auto test_multi_histogram_range = [&](const auto& env) {
    size_t num_bytes = 0;
    REQUIRE(
      cudaSuccess
      == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
        nullptr,
        num_bytes,
        thrust::raw_pointer_cast(d_samples.data()),
        d_histogram,
        num_levels,
        d_levels,
        num_row_pixels,
        num_rows,
        row_stride_bytes,
        env));
    REQUIRE(num_bytes == expected_bytes);

    REQUIRE(
      cudaSuccess
      == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
        temp_storage,
        num_bytes,
        thrust::raw_pointer_cast(d_samples.data()),
        d_histogram,
        num_levels,
        d_levels,
        num_row_pixels,
        num_rows,
        row_stride_bytes,
        env));
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    REQUIRE(d_histogram_r == expected_r);
    REQUIRE(d_histogram_g == expected_g);
    REQUIRE(d_histogram_b == expected_b);
  };

  test_with_custom_streams(test_multi_histogram_range);
}

// Before the environment parameter, the deprecated overloads took `cudaStream_t stream = nullptr`, so callers passing
// nullptr or a literal 0 for the stream exist. Both must keep compiling and keep running on the default stream.
CUB_TEST_CASE("DeviceHistogram::MultiHistogramRange raw-array overload accepts legacy null stream arguments",
              "[histogram][device]",
              CUB_SMALL)
{
  [[maybe_unused]] constexpr int NUM_CHANNELS = 4;
  constexpr int NUM_ACTIVE_CHANNELS           = 3;

  const auto d_samples = c2h::device_vector<unsigned char>{0, 2, 1, 255, 3, 4, 2, 128};
  const int num_pixels = 2;

  const auto d_levels_r = c2h::device_vector<unsigned char>{0, 2, 4};
  const auto d_levels_g = c2h::device_vector<unsigned char>{0, 3, 5};
  const auto d_levels_b = c2h::device_vector<unsigned char>{0, 1, 2, 3};

  const int num_levels[NUM_ACTIVE_CHANNELS] = {3, 3, 4};

  const unsigned char* const d_levels[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_g = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_b = c2h::device_vector<int>(3, thrust::no_init);

  int* d_histogram[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  const auto multi_histogram_range_on = [&](const auto& stream) {
    size_t temp_storage_bytes = 0;
    REQUIRE(
      cudaSuccess
      == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
        nullptr,
        temp_storage_bytes,
        thrust::raw_pointer_cast(d_samples.data()),
        d_histogram,
        num_levels,
        d_levels,
        num_pixels,
        stream));

    c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
    const stream_scope scope{cudaStream_t{}};
    REQUIRE(
      cudaSuccess
      == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
        thrust::raw_pointer_cast(temp_storage.data()),
        temp_storage_bytes,
        thrust::raw_pointer_cast(d_samples.data()),
        d_histogram,
        num_levels,
        d_levels,
        num_pixels,
        stream));
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  };

  SECTION("nullptr")
  {
    multi_histogram_range_on(nullptr);
  }

  SECTION("literal 0")
  {
    multi_histogram_range_on(0);
  }

  const c2h::device_vector<int> expected_r{1, 1};
  const c2h::device_vector<int> expected_g{1, 1};
  const c2h::device_vector<int> expected_b{0, 1, 1};
  REQUIRE(d_histogram_r == expected_r);
  REQUIRE(d_histogram_g == expected_g);
  REQUIRE(d_histogram_b == expected_b);
}

CUB_TEST("DeviceHistogram::MultiHistogramRange raw-array overload can be tuned with user provided memory",
         "[histogram][device]",
         CUB_SMALL,
         block_sizes)
{
  constexpr unsigned int target_block_size    = c2h::get<0, TestType>::value;
  [[maybe_unused]] constexpr int NUM_CHANNELS = 4;
  constexpr int NUM_ACTIVE_CHANNELS           = 3;

  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator d_samples(0, thrust::raw_pointer_cast(d_block_size.data()));
  const int num_pixels = 64;

  const auto d_levels_r = c2h::device_vector<int>{0, 2, 4};
  const auto d_levels_g = c2h::device_vector<int>{0, 2, 4};
  const auto d_levels_b = c2h::device_vector<int>{0, 2, 4};

  const int num_levels[NUM_ACTIVE_CHANNELS] = {3, 3, 3};

  const int* const d_levels[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_g = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_b = c2h::device_vector<int>(2, thrust::no_init);

  int* d_histogram[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  const auto env = cuda::execution::tune(histogram_tuning<target_block_size>{});

  size_t temp_storage_bytes = 0;
  REQUIRE(cudaSuccess
          == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
            nullptr, temp_storage_bytes, d_samples, d_histogram, num_levels, d_levels, num_pixels, env));

  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      thrust::raw_pointer_cast(temp_storage.data()),
      temp_storage_bytes,
      d_samples,
      d_histogram,
      num_levels,
      d_levels,
      num_pixels,
      env));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  // every sample is 0 and falls into the first bin of each channel
  const c2h::device_vector<int> expected{num_pixels, 0};
  REQUIRE(d_histogram_r == expected);
  REQUIRE(d_histogram_g == expected);
  REQUIRE(d_histogram_b == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

CUB_TEST("DeviceHistogram::MultiHistogramRange 2D raw-array overload can be tuned with user provided memory",
         "[histogram][device]",
         CUB_SMALL,
         block_sizes)
{
  constexpr unsigned int target_block_size = c2h::get<0, TestType>::value;
  constexpr int NUM_CHANNELS               = 4;
  constexpr int NUM_ACTIVE_CHANNELS        = 3;

  c2h::device_vector<unsigned int> d_block_size(1);
  const block_size_extracting_constant_iterator d_samples(0, thrust::raw_pointer_cast(d_block_size.data()));
  const int num_row_pixels      = 64;
  const int num_rows            = 2;
  const size_t row_stride_bytes = num_row_pixels * NUM_CHANNELS * sizeof(int);

  const auto d_levels_r = c2h::device_vector<int>{0, 2, 4};
  const auto d_levels_g = c2h::device_vector<int>{0, 2, 4};
  const auto d_levels_b = c2h::device_vector<int>{0, 2, 4};

  const int num_levels[NUM_ACTIVE_CHANNELS] = {3, 3, 3};

  const int* const d_levels[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_levels_r.data()),
    thrust::raw_pointer_cast(d_levels_g.data()),
    thrust::raw_pointer_cast(d_levels_b.data()),
  };

  auto d_histogram_r = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_g = c2h::device_vector<int>(2, thrust::no_init);
  auto d_histogram_b = c2h::device_vector<int>(2, thrust::no_init);

  int* d_histogram[NUM_ACTIVE_CHANNELS] = {
    thrust::raw_pointer_cast(d_histogram_r.data()),
    thrust::raw_pointer_cast(d_histogram_g.data()),
    thrust::raw_pointer_cast(d_histogram_b.data()),
  };

  const auto env = cuda::execution::tune(histogram_tuning<target_block_size>{});

  size_t temp_storage_bytes = 0;
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      nullptr,
      temp_storage_bytes,
      d_samples,
      d_histogram,
      num_levels,
      d_levels,
      num_row_pixels,
      num_rows,
      row_stride_bytes,
      env));

  c2h::device_vector<cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  REQUIRE(
    cudaSuccess
    == cub::DeviceHistogram::MultiHistogramRange<NUM_CHANNELS, NUM_ACTIVE_CHANNELS>(
      thrust::raw_pointer_cast(temp_storage.data()),
      temp_storage_bytes,
      d_samples,
      d_histogram,
      num_levels,
      d_levels,
      num_row_pixels,
      num_rows,
      row_stride_bytes,
      env));
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  // every sample is 0 and falls into the first bin of each channel
  const c2h::device_vector<int> expected{num_row_pixels * num_rows, 0};
  REQUIRE(d_histogram_r == expected);
  REQUIRE(d_histogram_g == expected);
  REQUIRE(d_histogram_b == expected);
  REQUIRE(d_block_size[0] == target_block_size);
}

_CCCL_SUPPRESS_DEPRECATED_POP

#endif // TEST_LAUNCH == 0

#if _CCCL_COMPILER(GCC, >=, 8) // gcc 7 cannot preserve constexpr-ness from p1 to p2
CUB_TEST("Test HistogramPolicy properties", "[histogram][device]", CUB_SMALL)
{
  STATIC_REQUIRE(::cuda::std::semiregular<cub::HistogramPolicy>);
  STATIC_REQUIRE(::cuda::std::is_aggregate_v<cub::HistogramPolicy>);

  // aggregate init
  constexpr auto p1 = cub::HistogramPolicy{
    128, 7, 4, cub::BLOCK_LOAD_DIRECT, cub::CacheLoadModifier::LOAD_LDG, false, cub::SMEM, false, 2048};

#  if _CCCL_STD_VER >= 2020
  // designated init
  constexpr auto p2 = cub::HistogramPolicy{
    .threads_per_block                = 128,
    .pixels_per_thread                = 7,
    .vec_size                         = 4,
    .load_algorithm                   = cub::BLOCK_LOAD_DIRECT,
    .load_modifier                    = cub::CacheLoadModifier::LOAD_LDG,
    .rle_compress                     = false,
    .mem_preference                   = cub::SMEM,
    .use_work_stealing                = false,
    .init_kernel_pdl_trigger_max_bins = 2048};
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
  REQUIRE(to_string(p1)
          == "HistogramPolicy { .threads_per_block = 128, .pixels_per_thread = 7, .vec_size = 4"
             ", .load_algorithm = BLOCK_LOAD_DIRECT, .load_modifier = LOAD_LDG, .rle_compress = 0"
             ", .mem_preference = SMEM, .use_work_stealing = 0, .init_kernel_pdl_trigger_max_bins = 2048 }");
}
#endif // _CCCL_COMPILER(GCC, >=, 8)
