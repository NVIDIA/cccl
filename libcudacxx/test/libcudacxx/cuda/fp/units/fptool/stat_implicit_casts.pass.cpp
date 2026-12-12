// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fpmp2_stat parity with fpmp2 when CCCL_FPMP_EXPLICIT_CASTS=0.
//
//  With implicit casts a double reaches fp32mp2 through the two-limb conversion;
//  fpmp2_stat must convert it the same way rather than narrowing it to float.
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_ENABLE_FPTOOL, CCCL_FPMP_EXPLICIT_CASTS=0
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

// The wrapper accepts a scalar in a given way exactly when the wrapped type does.
template <class Stat, class Base, class Tp>
inline constexpr bool parity_v =
  ::cuda::std::is_convertible_v<Tp, Stat> == ::cuda::std::is_convertible_v<Tp, Base>
  && ::cuda::std::is_constructible_v<Stat, Tp> == ::cuda::std::is_constructible_v<Base, Tp>
  && ::cuda::std::is_assignable_v<Stat&, Tp> == ::cuda::std::is_assignable_v<Base&, Tp>;

template <class Stat, class Base>
inline constexpr bool scalar_parity_v =
  parity_v<Stat, Base, float> && parity_v<Stat, Base, double> && parity_v<Stat, Base, long double>
  && parity_v<Stat, Base, bool> && parity_v<Stat, Base, char> && parity_v<Stat, Base, int>
  && parity_v<Stat, Base, unsigned> && parity_v<Stat, Base, long long> && parity_v<Stat, Base, unsigned long long>;

static_assert(scalar_parity_v<cuda::fp32mp2_stat, cuda::fp32mp2>);
static_assert(scalar_parity_v<cuda::fp64mp2_stat, cuda::fp64mp2>);
static_assert(::cuda::std::is_convertible_v<double, cuda::fp32mp2_stat>);
static_assert(::cuda::std::is_convertible_v<long long, cuda::fp32mp2_stat>);

TEST_HOST_DEVICE_FUNC void test(double wide, long long i64)
{
  using base_t = cuda::fp32mp2;
  using stat_t = cuda::fp32mp2_stat;

  // Implicit conversion and assignment keep the low limb of a source that needs it.
  const stat_t from_double = wide;
  const stat_t from_int64  = i64;
  assert(same(from_double, base_t(wide)) && from_double.lo() != 0.0f);
  assert(same(from_int64, base_t(i64)) && from_int64.lo() != 0.0f);
  stat_t assigned;
  assigned = wide;
  assert(same(assigned, base_t(wide)));
  assigned = i64;
  assert(same(assigned, base_t(i64)));

  base_t b(1.25f);
  stat_t s(1.25f);
  b += wide;
  s += wide;
  assert(same(b, s));
  b *= wide;
  s *= wide;
  assert(same(b, s));
  b /= wide;
  s /= wide;
  assert(same(b, s));
  b -= wide;
  s -= wide;
  assert(same(b, s));
  assert(same(b * wide, s * wide));
  assert(same(wide / b, wide / s));
}

int main(int, char**)
{
  // Read through volatiles, so that the conversions are done at run time.
  volatile double wide   = 1.0 + 0x1p-30; // needs both float limbs
  volatile long long i64 = (1LL << 40) + 1; // likewise
  test(wide, i64);
  return 0;
}
