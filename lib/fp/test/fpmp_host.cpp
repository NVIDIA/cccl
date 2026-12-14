// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Usage test of the host library of <cuda/fpmp>.
//
//  The program is compiled with CCCL_FPMP_LIB=1 and linked with the host
//  library, the way a user does it: every operation below is a call of an
//  entry point of the library. It checks a few results that need the extended
//  precision; the unit tests of <cuda/fpmp> cover the arithmetic itself.
//
//===----------------------------------------------------------------------===//

#include <cuda/fpmp>

#include <cmath>
#include <cstdio>

#if CCCL_FPMP_LIB != 1
#  error "This test is compiled with CCCL_FPMP_LIB=1."
#endif

static int failures = 0;

static void check(const char* what, bool passed)
{
  std::printf("%-20s %s\n", what, passed ? "ok" : "FAILED");
  failures += !passed;
}

int main()
{
  // A sum that the base type cannot hold: the small term comes back exactly.
  const cuda::fp32mp2 f = cuda::fp32mp2(1.0) + cuda::fp32mp2(0x1p-40);
  check("fp32mp2 add, sub", static_cast<double>(f - cuda::fp32mp2(1.0)) == 0x1p-40);

  const cuda::fp64mp2 one(1.0);
  const cuda::fp64mp2 d = one + cuda::fp64mp2(0x1p-80);
  check("fp64mp2 add, sub", static_cast<double>(d - one) == 0x1p-80);

  // (1 + 2^-40)^2 = 1 + 2^-39 + 2^-80: a double loses the last term.
  const cuda::fp64mp2 g = one + cuda::fp64mp2(0x1p-40);
  check("fp64mp2 mul", static_cast<double>(g * g - one - cuda::fp64mp2(0x1p-39)) == 0x1p-80);

  // 1 / 3, multiplied by 3, is 1 to the precision of the type.
  const cuda::fp64mp2 three(3.0);
  check("fp64mp2 div", std::fabs(static_cast<double>(one / three * three - one)) < 0x1p-95);

  // sqrt(2)^2 is 2 to the precision of the type.
  const cuda::fp64mp2 two(2.0);
  const cuda::fp64mp2 r = sqrt(two);
  check("fp64mp2 sqrt", std::fabs(static_cast<double>(r * r - two)) < 0x1p-95);

  // Math functions: cosh(x)^2 - sinh(x)^2 = 1. The tolerance is that of a double: a host
  // library without a binary128 math library behind it computes these two in double.
  const cuda::fp64mp2 c = cosh(one);
  const cuda::fp64mp2 s = sinh(one);
  check("fp64mp2 cosh, sinh", std::fabs(static_cast<double>(c * c - s * s - one)) < 0x1p-45);

  return failures == 0 ? 0 : 1;
}
