// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3

// Passing a stream that belongs to a different device than the current one must trigger an assertion. The assertion
// aborts the process, so this cannot be a Catch2 test case. CMake runs this executable and matches its output against
// the assertion message (see expect_abort.cmake). The test is skipped (exit code 77) if it cannot be executed
// meaningfully.

#include <cub/device/device_reduce.cuh>

#include <cuda/devices>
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

  // Create a stream on device 1, while device 0 stays the current device. Any error throws and fails the test, since
  // the expected output is the assertion message.
  const cuda::stream foreign_stream{cuda::devices[1]};

  // Querying the temporary storage size already checks the stream, before anything is read or written, so the pointers
  // can be null. This call is expected to abort.
  std::size_t temp_storage_bytes = 0;
  const cudaError_t status       = cub::DeviceReduce::Sum(
    nullptr, temp_storage_bytes, static_cast<const int*>(nullptr), static_cast<int*>(nullptr), 5, foreign_stream.get());

  // Only reached if no assertion fired.
  std::printf("Error: DeviceReduce::Sum returned (status = %d) instead of aborting\n", static_cast<int>(status));
  return 1;
#endif // !defined(CCCL_DISABLE_STREAM_DEVICE_CHECK)
}
