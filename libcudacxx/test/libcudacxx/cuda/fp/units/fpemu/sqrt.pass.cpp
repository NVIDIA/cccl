// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fp64emu square root (correctly rounded, bit-exact).
//
//  Validates that the fpemu square root reproduces, bit-for-bit, correctly-rounded
//  IEEE-754 binary64 sqrt for all four rounding modes (rn, rz, ru, rd) across the C
//  builtins (__fp64emu_dsqrt_*), the packed sqrt (rn) and the unpacked sqrt (rn).
//  The reference is the CUDA __dsqrt_* intrinsics on the device and fenv-directed
//  sqrt on the host, so the same check runs on the host and, under CUDA, on the
//  device. NaN results are matched by class.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// fpemu helpers are host/device functions and are not supported in tile mode.

#include <cuda/fpemu>
#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/random>

#if _CCCL_HOST_COMPILATION()
#  include <cfenv>
#endif

#include <nv/target>

#include "test_macros.h"

enum
{
  M_RN = 0,
  M_RZ,
  M_RU,
  M_RD,
  M_COUNT
};

TEST_HOST_DEVICE_FUNC double from_bits(uint64_t b)
{
  return cuda::std::bit_cast<double>(b);
}
TEST_HOST_DEVICE_FUNC uint64_t d_bits(double d)
{
  return cuda::std::bit_cast<uint64_t>(d);
}

TEST_HOST_DEVICE_FUNC bool is_nan_bits(uint64_t b)
{
  return ((b & UINT64_C(0x7FF0000000000000)) == UINT64_C(0x7FF0000000000000)) && (b & UINT64_C(0x000FFFFFFFFFFFFF));
}
// NaN payloads are platform-defined: treat any two NaNs as a match.
TEST_HOST_DEVICE_FUNC bool match(uint64_t got, uint64_t ref)
{
  return (got == ref) || (is_nan_bits(got) && is_nan_bits(ref));
}

TEST_HOST_DEVICE_FUNC uint64_t ordered_bits(uint64_t b)
{
  return (b >> 63) ? ~b : (b | (UINT64_C(1) << 63));
}

TEST_HOST_DEVICE_FUNC bool within_ulp(uint64_t got, uint64_t ref, uint64_t max_ulp)
{
  if (match(got, ref))
  {
    return true;
  }
  const uint64_t og  = ordered_bits(got);
  const uint64_t or_ = ordered_bits(ref);
  const uint64_t d   = (og > or_) ? (og - or_) : (or_ - og);
  return d <= max_ulp;
}

// Reference: CUDA __dsqrt_* intrinsics on device, fenv-directed sqrt on host.
TEST_HOST_DEVICE_FUNC uint64_t ref_one(double a, int mode){NV_IF_ELSE_TARGET(
  NV_IS_DEVICE,
  ({
    double r;
    switch (mode)
    {
      case M_RZ:
        r = ::__dsqrt_rz(a);
        break;
      case M_RU:
        r = ::__dsqrt_ru(a);
        break;
      case M_RD:
        r = ::__dsqrt_rd(a);
        break;
      default:
        r = ::__dsqrt_rn(a);
        break; // M_RN
    }
    return d_bits(r);
  }),
  ({
    int old = fegetround();
    int fe;
    switch (mode)
    {
      case M_RZ:
        fe = FE_TOWARDZERO;
        break;
      case M_RU:
        fe = FE_UPWARD;
        break;
      case M_RD:
        fe = FE_DOWNWARD;
        break;
      default:
        fe = FE_TONEAREST;
        break; // M_RN
    }
    fesetround(fe);
    // volatile forces the sqrtsd to execute (in memory) between the fesetround
    // calls and prevents compile-time constant folding under the wrong mode.
    volatile double va = a;
    volatile double r  = ::sqrt(va);
    double rr          = r;
    fesetround(old);
    return d_bits(rr);
  }))}

// Compare every sqrt surface for one value against the reference on the same
// target.
TEST_HOST_DEVICE_FUNC void check_value(double x)
{
  cuda::__fpbits64 a = cuda::__fp64emu_from_double(x);

  assert(match((uint64_t) cuda::__fp64emu_dsqrt_rn(a), ref_one(x, M_RN)));
  assert(match((uint64_t) cuda::__fp64emu_dsqrt_rz(a), ref_one(x, M_RZ)));
  assert(match((uint64_t) cuda::__fp64emu_dsqrt_ru(a), ref_one(x, M_RU)));
  assert(match((uint64_t) cuda::__fp64emu_dsqrt_rd(a), ref_one(x, M_RD)));

  cuda::fp64emu p = x;
  assert(match(d_bits((double) sqrt(p)), ref_one(x, M_RN)));

  cuda::fp64emu_unpacked u = (cuda::fp64emu_unpacked) x;
  assert(match(d_bits((double) sqrt(u)), ref_one(x, M_RN)));
}

// Check mid and low accuracy tiers on normal-range positive inputs: within 1 ULP for rn,
// and exact for directed modes.
TEST_HOST_DEVICE_FUNC void check_value_mid_low(double x)
{
  const cuda::__fpbits64 a = cuda::__fp64emu_from_double(x);
  const uint64_t r_rn      = ref_one(x, M_RN);
  const uint64_t r_rz      = ref_one(x, M_RZ);
  const uint64_t r_ru      = ref_one(x, M_RU);
  const uint64_t r_rd      = ref_one(x, M_RD);

  assert(within_ulp((uint64_t) cuda::__fp64emu_mid_dsqrt_rn(a), r_rn, 1));
  assert(within_ulp((uint64_t) cuda::__fp64emu_low_dsqrt_rn(a), r_rn, 1));

  const cuda::fp64emu_mid pm = x;
  assert(within_ulp(d_bits((double) sqrt(pm)), r_rn, 1));
  assert(within_ulp(d_bits((double) cuda::__dsqrt_rn(pm)), r_rn, 1));
  assert(match(d_bits((double) cuda::__dsqrt_rz(pm)), r_rz));
  assert(match(d_bits((double) cuda::__dsqrt_ru(pm)), r_ru));
  assert(match(d_bits((double) cuda::__dsqrt_rd(pm)), r_rd));

  const cuda::fp64emu_low pl = x;
  assert(within_ulp(d_bits((double) sqrt(pl)), r_rn, 1));
  assert(within_ulp(d_bits((double) cuda::__dsqrt_rn(pl)), r_rn, 1));
  assert(match(d_bits((double) cuda::__dsqrt_rz(pl)), r_rz));
  assert(match(d_bits((double) cuda::__dsqrt_ru(pl)), r_ru));
  assert(match(d_bits((double) cuda::__dsqrt_rd(pl)), r_rd));

  const cuda::fp64emu_unpacked_mid um = (cuda::fp64emu_unpacked_mid) x;
  assert(within_ulp(d_bits((double) sqrt(um)), r_rn, 1));

  const cuda::fp64emu_unpacked_low ul = (cuda::fp64emu_unpacked_low) x;
  assert(within_ulp(d_bits((double) sqrt(ul)), r_rn, 1));
}

// The four classes the old randomized sweep drew from. The two uniform ranges are
// non-negative, where the result is a real number; negative inputs still arrive
// through the special values and the arbitrary bit patterns.
TEST_HOST_DEVICE_FUNC double draw(cuda::std::minstd_rand& rng, const double* specials, int n)
{
  cuda::std::uniform_int_distribution<int> which(0, 3);
  cuda::std::uniform_int_distribution<int> pick(0, n - 1);
  cuda::std::uniform_int_distribution<uint64_t> bits;
  cuda::std::uniform_real_distribution<double> small(0.0, 16.0);
  cuda::std::uniform_real_distribution<double> wide(0.0, 1.0e150);

  switch (which(rng))
  {
    case 0:
      return specials[pick(rng)];
    case 1:
      return small(rng);
    case 2:
      return wide(rng);
    default:
      return cuda::std::bit_cast<double>(bits(rng));
  }
}

// Takes the square root of the representative special values and checks each
// surface against the correctly-rounded reference, then repeats the check over a
// deterministic pseudo-random sweep.
TEST_HOST_DEVICE_FUNC void test()
{
  const double specials[] = {
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.0,
    -2.0,
    3.0,
    4.0,
    0.5,
    0.25,
    100.0,
    -100.0,
    3.14159265358979,
    1e-300,
    1e300,
    -1e-300,
    from_bits(0x0000000000000001ULL), // min subnormal
    from_bits(0x000FFFFFFFFFFFFFULL), // max subnormal
    from_bits(0x0010000000000000ULL), // min normal
    from_bits(0x7FEFFFFFFFFFFFFFULL), // max normal
    from_bits(0x7FF0000000000000ULL), // +inf
    from_bits(0xFFF0000000000000ULL), // -inf
    from_bits(0x7FF8000000000000ULL), // +qNaN
    from_bits(0xFFF8000000000000ULL), // -qNaN
    from_bits(0x7FF0000000000001ULL), // +sNaN
  };
  const int n = (int) (sizeof(specials) / sizeof(specials[0]));

  for (int i = 0; i < n; i++)
  {
    check_value(specials[i]);
  }

  cuda::std::minstd_rand rng(0x5417u);
  for (int i = 0; i < 512; i++)
  {
    check_value(draw(rng, specials, n));
  }

  // Near-exact squares (r^2 +- 1 ULP) and near-midpoint squares ((r + 0.5 ULP)^2 +- 1 ULP)
  // across even and odd exponents.
  const double roots[] = {
    1.0,
    1.0 + 0x1p-52,
    1.5,
    1.5 + 0x1p-26,
    2.0 - 0x1p-52,
    1.25 + 0x1p-30,
    1.75 - 0x1p-30,
  };
  for (int i = 0; i < (int) (sizeof(roots) / sizeof(roots[0])); i++)
  {
    const double r = roots[i];
    const double s = r * r;
    check_value(s);
    check_value(from_bits(d_bits(s) + 1));
    check_value(from_bits(d_bits(s) - 1));
    check_value(s * 2.0);
    check_value(from_bits(d_bits(s * 2.0) + 1));
    check_value(from_bits(d_bits(s * 2.0) - 1));
    // Half-ULP offset near rounding midpoint: (r + 2^-53)^2 = r^2 + r*2^-52 + 2^-106.
    const double mid_s = s + r * 0x1p-52;
    check_value(mid_s);
    check_value(from_bits(d_bits(mid_s) + 1));
    check_value(from_bits(d_bits(mid_s) - 1));
    check_value_mid_low(s);
    check_value_mid_low(mid_s);
  }

  // mid/low normal-range randomized sweep.
  cuda::std::uniform_real_distribution<double> pos_dist(0.01, 1.0e6);
  for (int i = 0; i < 128; i++)
  {
    check_value_mid_low(pos_dist(rng));
  }

  // Chained unpacked high sqrt must preserve guard bits so sqrt(x) * sqrt(x) recovers x
  // even where plain binary64 double misses by 1 ULP (e.g. sqrt(2)^2, sqrt(3)^2, sqrt(29)^2).
  {
    const double vals[] = {2.0, 3.0, 5.0, 7.0, 11.0, 29.0, 0.3, 1.7};
    for (int i = 0; i < (int) (sizeof(vals) / sizeof(vals[0])); i++)
    {
      const cuda::fp64emu_unpacked ux = (cuda::fp64emu_unpacked) vals[i];
      const cuda::fp64emu_unpacked us = sqrt(ux);
      assert(d_bits((double) (us * us)) == d_bits(vals[i]));
    }
  }
}

int main(int, char**)
{
  test();

  return 0;
}
