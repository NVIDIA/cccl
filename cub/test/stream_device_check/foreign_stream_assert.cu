// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3

// Passing a stream that belongs to a different device than the current one must trigger an assertion. The assertion
// aborts the process, so this cannot be a Catch2 test case. CMake runs this executable and matches its output against
// the assertion message (see expect_abort.cmake). The test is skipped (exit code 77) if it cannot be executed
// meaningfully.

#include <cub/device/device_reduce.cuh>

#include <cuda/__cccl_config>

#include <cstdio>

// Keep in sync with skip_exit_code in CMakeLists.txt.
constexpr int skip_exit_code = 77;

int main()
{
#if defined(CCCL_DISABLE_STREAM_DEVICE_CHECK)
  std::printf("Skipping: the stream device check is disabled by CCCL_DISABLE_STREAM_DEVICE_CHECK\n");
  return skip_exit_code;
#elif !_CCCL_CTK_AT_LEAST(12, 8)
  // The check relies on cudaStreamGetDevice, which is only available since CUDA 12.8.
  std::printf("Skipping: the stream device check requires CUDA 12.8 or newer\n");
  return skip_exit_code;
#else // ^^^ !_CCCL_CTK_AT_LEAST(12, 8) ^^^ / vvv _CCCL_CTK_AT_LEAST(12, 8) vvv
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2)
  {
    std::printf("Skipping: at least 2 CUDA devices are required\n");
    return skip_exit_code;
  }

  // Create a stream on device 1, but make device 0 the current device.
  cudaStream_t foreign_stream{};
  cudaSetDevice(1);
  cudaStreamCreate(&foreign_stream);
  cudaSetDevice(0);

  int* d_in  = nullptr;
  int* d_out = nullptr;
  cudaMalloc(&d_in, 5 * sizeof(int));
  cudaMalloc(&d_out, sizeof(int));

  // Querying the temporary storage size already validates the stream. This call is expected to abort.
  std::size_t temp_storage_bytes = 0;
  const cudaError_t status       = cub::DeviceReduce::Sum(nullptr, temp_storage_bytes, d_in, d_out, 5, foreign_stream);

  // Only reached if no assertion fired.
  std::printf("Error: DeviceReduce::Sum returned (status = %d) instead of aborting\n", static_cast<int>(status));
  return 1;
#endif // check enabled
}
