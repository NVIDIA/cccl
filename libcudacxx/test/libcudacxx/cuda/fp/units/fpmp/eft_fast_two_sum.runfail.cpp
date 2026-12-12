// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fast_two_sum reports operands in the wrong order.
//
//  With the CCCL assertions on, a call whose first operand is nonzero and has the
//  smaller exponent fails its precondition check. The check fires on the host, which
//  runs first; eft_fast_two_sum_device.runfail.cpp covers the device.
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
  // (1 + 2^-23) + 4 rounds to 5, and the error the fast form returns is 0 where it is 2^-23.
  unused(cuda::fast_two_sum(1.0f + 0x1.0p-23f, 4.0f));
  return 0;
}
