// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fpmp2_stat parity with fpmp2 under CCCL_FPMP_IMPLICIT_CONSTANTS.
//
//  A double constant converts to fp32mp2 implicitly with the macro; fpmp2_stat must
//  accept the same code and hold the same value.
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_ENABLE_FPTOOL, CCCL_FPMP_IMPLICIT_CONSTANTS=1
// note: fptool is opt-in, because its types carry mutable state at namespace scope;
// see <cuda/__fp/fptool_common.h>

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fptool>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>

#include "test_macros.h"

template <class A, class B>
TEST_HOST_DEVICE_FUNC bool same(const A& a, const B& b)
{
  return a.hi() == b.hi() && a.lo() == b.lo();
}

static_assert(::cuda::std::is_convertible_v<double, cuda::fp32mp2_stat>);

TEST_HOST_DEVICE_FUNC cuda::fp32mp2_stat by_value(cuda::fp32mp2_stat x)
{
  return x;
}

TEST_HOST_DEVICE_FUNC void test(double d)
{
  using base_t = cuda::fp32mp2;
  using stat_t = cuda::fp32mp2_stat;

  base_t b = 0.1;
  stat_t s = 0.1;
  assert(same(b, s));
  stat_t table[2] = {1.0 / 3.0, 0.7};
  assert(same(table[0], base_t(1.0 / 3.0)));
  assert(same(table[1], base_t(0.7)));
  assert(same(by_value(0.3), base_t(0.3)));

  // The compound operators forward to the wrapped type's, which take a double now.
  b += 0.3;
  s += 0.3;
  assert(same(b, s));
  b *= d;
  s *= d;
  assert(same(b, s));

  // A run-time double still converts through the cast, to both limbs.
  assert(same(stat_t(d), base_t(d)));
  assert(stat_t(d).lo() != 0.0f);

  // Assignment follows initialization, as in fpmp2: it takes a constant.
  b = 0.1;
  s = 0.1;
  assert(same(s, b));
  s = stat_t(d);
  assert(same(s, base_t(d)));
}

int main(int, char**)
{
  volatile double d = 1.0 + 0x1p-30; // needs both float limbs
  test(d);
  return 0;
}
