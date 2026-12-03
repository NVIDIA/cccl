// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fast_two_sum reports operands in the wrong order on the device.
//
//  The operands meet the precondition on the host and break it on the device, so the
//  failure is that of the device check.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed
// UNSUPPORTED: no_execute
// the assertion fails when the test runs

// The lit tests are compiled with the CCCL assertions on.
#ifndef CCCL_ENABLE_ASSERTIONS
#  error "Should be compiled with CCCL_ENABLE_ASSERTIONS"
#endif // !CCCL_ENABLE_ASSERTIONS

#include <cuda/fpmp>

#include "test_macros.h"

// The larger operand on the host, the smaller one on the device.
TEST_HOST_DEVICE_FUNC double first_operand()
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, return 1.0;, return 8.0;)
}

int main(int, char**)
{
  unused(cuda::fast_two_sum(first_operand(), 4.0));
  return 0;
}
