// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: add_scaled reports a multiplier whose product is not exact.
//
//  With the CCCL assertions on, a call whose m * y does not fit the limbs of y fails
//  its precondition check.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed
// UNSUPPORTED: no_execute
// the assertion fails when the test runs
// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_ENABLE_ASSERTIONS
// the precondition check is an assertion, whether the suite is built with them or not

#include <cuda/fpmp>

#include "test_macros.h"

int main(int, char**)
{
  // 3 * (1 + 2^-23) takes 25 bits.
  cuda::fp32mp2_low x(1.0f);
  cuda::fp32mp2_low y(1.0f + 0x1.0p-23f);
  unused(cuda::add_scaled(x, y, 3.0f));
  return 0;
}
