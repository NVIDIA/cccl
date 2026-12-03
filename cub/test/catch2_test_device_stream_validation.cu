// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/util_device.cuh>

#include <thrust/detail/raw_pointer_cast.h>

#include <cuda/std/cstdint>

#include <numeric>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

// Whether the stream/device check in cub::detail::validate_stream_device is active in this
// translation unit. CUB tests define CCCL_ENABLE_ASSERTIONS (see cub/test/CMakeLists.txt), so this
// is normally true with CUDA 12.8+.
#if defined(CCCL_ENABLE_ASSERTIONS) && !defined(CCCL_DISABLE_STREAM_DEVICE_CHECK) && _CCCL_CTK_AT_LEAST(12, 8)
#  define CUB_STREAM_DEVICE_CHECK_ACTIVE 1
#else
#  define CUB_STREAM_DEVICE_CHECK_ACTIVE 0
#endif

CUB_TEST("Stream validation accepts a stream on the current device", "[device][stream]", CUB_SMALL)
{
  cudaStream_t stream{};
  REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);

  // The default (legacy) stream follows the current device and must always be accepted.
  REQUIRE(cub::detail::validate_stream_device(cudaStreamLegacy) == cudaSuccess);
  REQUIRE(cub::detail::validate_stream_device(stream) == cudaSuccess);

  REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

CUB_TEST("DeviceReduce works with a stream on the current device", "[device][stream]", CUB_SMALL)
{
  constexpr int num_items = 1024;
  c2h::device_vector<int> d_input(num_items);
  c2h::gen(C2H_SEED(1), d_input);
  c2h::device_vector<::cuda::std::int64_t> d_output(1);

  const c2h::host_vector<int> h_input = d_input;
  const ::cuda::std::int64_t expected = ::std::accumulate(h_input.begin(), h_input.end(), ::cuda::std::int64_t{0});

  cudaStream_t stream{};
  REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);

  void* d_temp_storage     = nullptr;
  ::std::size_t temp_bytes = 0;
  REQUIRE(
    cub::DeviceReduce::Sum(
      d_temp_storage,
      temp_bytes,
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_output.data()),
      num_items,
      stream)
    == cudaSuccess);

  c2h::device_vector<::cuda::std::uint8_t> temp_storage(temp_bytes);
  REQUIRE(
    cub::DeviceReduce::Sum(
      thrust::raw_pointer_cast(temp_storage.data()),
      temp_bytes,
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_output.data()),
      num_items,
      stream)
    == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);

  const c2h::host_vector<::cuda::std::int64_t> h_output = d_output;
  REQUIRE(h_output[0] == expected);
}

#if CUB_STREAM_DEVICE_CHECK_ACTIVE
CUB_TEST("Stream validation rejects a stream from another device", "[device][stream]", CUB_SMALL)
{
  int device_count = 0;
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  if (device_count < 2)
  {
    SUCCEED("Test requires at least 2 CUDA devices to run.");
    return;
  }

  int original_device = 0;
  REQUIRE(cudaGetDevice(&original_device) == cudaSuccess);
  const int other_device = (original_device + 1) % device_count;

  cudaStream_t foreign_stream{};
  REQUIRE(cudaSetDevice(other_device) == cudaSuccess);
  REQUIRE(cudaStreamCreate(&foreign_stream) == cudaSuccess);
  REQUIRE(cudaSetDevice(original_device) == cudaSuccess);

  REQUIRE(cub::detail::validate_stream_device(foreign_stream) == cudaErrorInvalidDevice);

  // The dispatch layer must reject the call before launching anything on the foreign stream.
  constexpr int num_items = 16;
  c2h::device_vector<int> d_input(num_items);
  c2h::device_vector<::cuda::std::int64_t> d_output(1);
  void* d_temp_storage     = nullptr;
  ::std::size_t temp_bytes = 0;
  REQUIRE(
    cub::DeviceReduce::Sum(
      d_temp_storage,
      temp_bytes,
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_output.data()),
      num_items,
      foreign_stream)
    == cudaErrorInvalidDevice);

  // Another algorithm, exercising a different dispatch entry point.
  c2h::device_vector<int> d_values(num_items);
  c2h::device_vector<int> d_keys_out(num_items);
  c2h::device_vector<int> d_values_out(num_items);
  c2h::device_vector<int> d_num_selected(1);
  REQUIRE(
    cub::DeviceSelect::UniqueByKey(
      d_temp_storage,
      temp_bytes,
      thrust::raw_pointer_cast(d_input.data()),
      thrust::raw_pointer_cast(d_values.data()),
      thrust::raw_pointer_cast(d_keys_out.data()),
      thrust::raw_pointer_cast(d_values_out.data()),
      thrust::raw_pointer_cast(d_num_selected.data()),
      num_items,
      foreign_stream)
    == cudaErrorInvalidDevice);

  REQUIRE(cudaSetDevice(other_device) == cudaSuccess);
  REQUIRE(cudaStreamDestroy(foreign_stream) == cudaSuccess);
  REQUIRE(cudaSetDevice(original_device) == cudaSuccess);
}
#endif // CUB_STREAM_DEVICE_CHECK_ACTIVE
