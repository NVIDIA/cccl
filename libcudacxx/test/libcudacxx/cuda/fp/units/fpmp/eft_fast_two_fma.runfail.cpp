// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fast_two_fma reports a sum too far from its addend.
//
//  With the CCCL assertions on, a call whose fl(x * y + s) - s is not exact fails its
//  precondition check.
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

int main(int, char**)
{
  // The product is 3 * 2^30 and s is 1: the sum rounds to the product, and so does its
  // difference from s, which leaves an error of 0 where it is 1.
  unused(cuda::fast_two_fma(0x1.0p30f, 3.0f, 1.0f));
  return 0;
}
