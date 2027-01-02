// SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Should precede any includes
struct stream_registry_factory_t;
#define CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY stream_registry_factory_t

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_rotate.cuh>

#include <thrust/device_vector.h> // IWYU pragma: keep
#include <thrust/memory.h> // IWYU pragma: keep

#include <cuda/__functional/call_or.h> // IWYU pragma: keep
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/stream> // IWYU pragma: keep

#include <cstddef>

#include "catch2_test_custom_streams.cuh" // IWYU pragma: keep
#include "catch2_test_launch_helper.h"
#include "stream_registry_factory.h" // IWYU pragma: keep
#include <c2h/catch2_test_helper.h>
#include <c2h/vector.h>

DECLARE_LAUNCH_WRAPPER_ENV(cub::DeviceRotate::Rotate, rotate);

// %PARAM% TEST_LAUNCH lid 0:1:2

#include "cub_test_macros.h"

namespace stdexec = cuda::std::execution;

// DeviceRotate does not offer a tuning policy yet, so there are no tests for cuda::execution::tune.

#if TEST_LAUNCH == 0

CUB_TEST_CASE("DeviceRotate::Rotate works with default environment", "[rotate][device]", CUB_SMALL)
{
  auto d_data = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};

  REQUIRE(cudaSuccess == cub::DeviceRotate::Rotate(d_data.begin(), static_cast<int>(d_data.size()), 2));

  const c2h::device_vector<int> expected{2, 3, 4, 5, 6, 0, 1};
  REQUIRE(d_data == expected);
}

#endif // TEST_LAUNCH == 0

CUB_TEST("DeviceRotate::Rotate uses environment", "[rotate][device]", CUB_SMALL)
{
  auto d_data = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};

  size_t expected_bytes_allocated{};
  REQUIRE(cudaSuccess
          == cub::DeviceRotate::Rotate(
            nullptr, expected_bytes_allocated, d_data.begin(), static_cast<int>(d_data.size()), 2));

  auto env = stdexec::env{expected_allocation_size(expected_bytes_allocated)};

  rotate(d_data.begin(), static_cast<int>(d_data.size()), 2, env);

  const c2h::device_vector<int> expected{2, 3, 4, 5, 6, 0, 1};
  REQUIRE(d_data == expected);
}

#if TEST_LAUNCH == 0

// The launch wrappers copy their arguments, which the non-copyable stream types do not allow, so the APIs are called
// directly. The stream scope verifies that all kernels are launched on the stream from the environment.

CUB_TEST_CASE("DeviceRotate::Rotate uses custom stream", "[rotate][device]", CUB_SMALL)
{
  auto d_data = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};

  auto test_rotate = [&](const auto& env) {
    const auto stream = cuda::__call_or(cuda::get_stream, cuda::stream_ref{cudaStream_t{}}, env);
    {
      const stream_scope scope{stream.get()};
      REQUIRE(cudaSuccess == cub::DeviceRotate::Rotate(d_data.begin(), static_cast<int>(d_data.size()), 2, env));
    }
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    const c2h::device_vector<int> expected{2, 3, 4, 5, 6, 0, 1};
    REQUIRE(d_data == expected);
  };

  test_with_custom_streams(test_rotate);
}

CUB_TEST_CASE("DeviceRotate::Rotate works with user provided memory and environment", "[rotate][device]", CUB_SMALL)
{
  auto d_data = c2h::device_vector<int>{0, 1, 2, 3, 4, 5, 6};

  size_t expected_bytes{};
  REQUIRE(cudaSuccess
          == cub::DeviceRotate::Rotate(nullptr, expected_bytes, d_data.begin(), static_cast<int>(d_data.size()), 2));
  auto temp          = c2h::device_vector<cuda::std::uint8_t>(expected_bytes, thrust::no_init);
  void* temp_storage = thrust::raw_pointer_cast(temp.data());

  auto test_rotate = [&](const auto& env) {
    size_t num_bytes = 0;
    REQUIRE(cudaSuccess
            == cub::DeviceRotate::Rotate(nullptr, num_bytes, d_data.begin(), static_cast<int>(d_data.size()), 2, env));
    REQUIRE(num_bytes == expected_bytes);

    const auto stream = cuda::__call_or(cuda::get_stream, cuda::stream_ref{cudaStream_t{}}, env);
    {
      const stream_scope scope{stream.get()};
      REQUIRE(
        cudaSuccess
        == cub::DeviceRotate::Rotate(temp_storage, num_bytes, d_data.begin(), static_cast<int>(d_data.size()), 2, env));
    }
    REQUIRE(cudaSuccess == cudaPeekAtLastError());
    REQUIRE(cudaSuccess == cudaDeviceSynchronize());

    const c2h::device_vector<int> expected{2, 3, 4, 5, 6, 0, 1};
    REQUIRE(d_data == expected);
  };

  test_with_custom_streams(test_rotate);
}

#endif // TEST_LAUNCH == 0
