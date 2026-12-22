// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// This test is a minimal reproducer of an illegal memory access error observed in lookahead scan.
// More details here: https://github.com/NVIDIA/cccl/issues/8838

// Assertions hide the bug, so we need to disable them
#undef CCCL_ENABLE_ASSERTIONS

#include <cub/device/device_scan.cuh>
#include <cub/util_debug.cuh>

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/std/array>
#include <cuda/std/cstddef>
#include <cuda/std/functional>
#include <cuda/stream>

#include <cstdio>

#include <cuda_runtime_api.h>

#include "cub_non_catch2_test_memory.h"

CUB_TEST_MEMORY_CLASS(CUB_SMALL);

int main()
{
  int device_id{};
  CubDebugExit(cudaGetDevice(&device_id));
  const auto device = cuda::devices[device_id];
  const cuda::stream stream{device};
  const cuda::std::array<int, 2> in_h{1, 1};
  auto in  = cuda::make_device_buffer<int>(stream, device, in_h.size(), cuda::no_init);
  auto out = cuda::make_device_buffer<long long>(stream, device, 3, cuda::no_init);
  cuda::copy_bytes(stream, in_h, in);
  cuda::fill_bytes(stream, out, 0);
  size_t tmp_bytes{};

  CubDebugExit(
    cub::DeviceScan::InclusiveScan(nullptr, tmp_bytes, in.data(), out.data() + 1, cuda::std::plus<>{}, 2, stream));
  auto tmp = cuda::make_device_buffer<cuda::std::byte>(stream, device, tmp_bytes, cuda::no_init);
  CubDebugExit(
    cub::DeviceScan::InclusiveScan(tmp.data(), tmp_bytes, in.data(), out.data() + 1, cuda::std::plus<>{}, 2, stream));

  cuda::std::array<long long, 3> out_h{};
  cuda::copy_bytes(stream, out, out_h);
  // Keep explicit error reporting for this standalone illegal-memory-access reproducer.
  const auto status = cudaStreamSynchronize(stream.get());
  if (status != cudaSuccess)
  {
    std::printf("sync failed: %s\n", cudaGetErrorString(status));
    return 1;
  }

  if (out_h[0] != 0 || out_h[1] != 1 || out_h[2] != 2)
  {
    std::printf("wrong result: {%lld, %lld, %lld}\n", out_h[0], out_h[1], out_h[2]);
    return 1;
  }
}
