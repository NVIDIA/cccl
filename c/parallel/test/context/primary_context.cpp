//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA Core Compute Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda.h>

#include <catch2/catch_test_macros.hpp>
#include <cccl/c/for.h>

TEST_CASE("C Parallel releases the fallback primary context", "[context]")
{
  REQUIRE(cuInit(0) == CUDA_SUCCESS);
  constexpr CUdevice device = 0;
  unsigned int flags{};
  int active{};
  REQUIRE(cuDevicePrimaryCtxGetState(device, &flags, &active) == CUDA_SUCCESS);
  REQUIRE(active == 0);

  CUcontext current{};
  REQUIRE(cuCtxGetCurrent(&current) == CUDA_SUCCESS);
  REQUIRE(current == nullptr);

  // An empty for operation exercises context management without loading a kernel.
  REQUIRE(cccl_device_for({}, {}, 0, {}, nullptr) == CUDA_SUCCESS);
  REQUIRE(cuCtxGetCurrent(&current) == CUDA_SUCCESS);
  CHECK(current == nullptr);
  REQUIRE(cuDevicePrimaryCtxGetState(device, &flags, &active) == CUDA_SUCCESS);
  CHECK(active == 0);
}

TEST_CASE("C Parallel preserves the caller's current context", "[context]")
{
  REQUIRE(cuInit(0) == CUDA_SUCCESS);
  constexpr CUdevice device = 0;
  CUcontext primary{};
  REQUIRE(cuDevicePrimaryCtxRetain(&primary, device) == CUDA_SUCCESS);
  REQUIRE(cuCtxPushCurrent(primary) == CUDA_SUCCESS);

  CHECK(cccl_device_for({}, {}, 0, {}, nullptr) == CUDA_SUCCESS);
  CUcontext current{};
  REQUIRE(cuCtxPopCurrent(&current) == CUDA_SUCCESS);
  CHECK(current == primary);
  REQUIRE(cuDevicePrimaryCtxRelease(device) == CUDA_SUCCESS);
}
