// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Passing a stream that belongs to a different device than the current one must trigger an assertion. The assertion
// aborts the process, so this cannot be a Catch2 test case. CMake runs this executable and matches its output against
// the assertion message (see expect_abort.cmake). The test is skipped (exit code 77) if it cannot be executed
// meaningfully.

#include <cub/device/device_reduce.cuh>

#include <thrust/device_vector.h>

#include <cuda/devices>
#include <cuda/std/cstdint>
#include <cuda/stream>

#include <cstdio>

// Keep in sync with skip_exit_code in CMakeLists.txt.
constexpr int skip_exit_code = 77;

int main()
{
#if defined(CCCL_DISABLE_STREAM_DEVICE_CHECK)
  std::printf("Skipping: the stream device check is disabled by CCCL_DISABLE_STREAM_DEVICE_CHECK\n");
  return skip_exit_code;
#else // ^^^ defined(CCCL_DISABLE_STREAM_DEVICE_CHECK) ^^^ / vvv !defined(CCCL_DISABLE_STREAM_DEVICE_CHECK) vvv
  if (cuda::devices.size() < 2)
  {
    std::printf("Skipping: at least 2 CUDA devices are required\n");
    return skip_exit_code;
  }

  // Create a stream on device 1, but make device 0 the current device. Errors throw (or are reported below) and fail
  // the test, since the expected output is the assertion message.
  const cuda::stream foreign_stream{cuda::devices[1]};
  if (const cudaError_t error = cudaSetDevice(0); error != cudaSuccess)
  {
    std::printf("Error: cudaSetDevice failed (status = %d)\n", static_cast<int>(error));
    return 1;
  }

  thrust::device_vector<int> d_in(5, thrust::no_init);
  thrust::device_vector<int> d_out(1, thrust::no_init);

  // The check lives in the kernel launcher, so a temporary-storage query alone does not trigger it. Allocate storage
  // and invoke; the launch is expected to abort.
  std::size_t temp_storage_bytes = 0;
  if (const cudaError_t error = cub::DeviceReduce::Sum(
        nullptr,
        temp_storage_bytes,
        thrust::raw_pointer_cast(d_in.data()),
        thrust::raw_pointer_cast(d_out.data()),
        d_in.size(),
        foreign_stream.get());
      error != cudaSuccess)
  {
    std::printf("Error: DeviceReduce::Sum size query failed (status = %d)\n", static_cast<int>(error));
    return 1;
  }

  thrust::device_vector<::cuda::std::uint8_t> temp_storage(temp_storage_bytes, thrust::no_init);
  const cudaError_t status = cub::DeviceReduce::Sum(
    thrust::raw_pointer_cast(temp_storage.data()),
    temp_storage_bytes,
    thrust::raw_pointer_cast(d_in.data()),
    thrust::raw_pointer_cast(d_out.data()),
    d_in.size(),
    foreign_stream.get());

  // Only reached if no assertion fired.
  std::printf("Error: DeviceReduce::Sum returned (status = %d) instead of aborting\n", static_cast<int>(status));
  return 1;
#endif // !defined(CCCL_DISABLE_STREAM_DEVICE_CHECK)
}
