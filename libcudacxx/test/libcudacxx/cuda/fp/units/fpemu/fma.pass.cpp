// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fp64emu fused multiply-add (correctly rounded, bit-exact).
//
//  Validates that the fpemu FMA reproduces, bit-for-bit, correctly-rounded
//  IEEE-754 binary64 fma(x, y, z) for all four rounding modes (rn, rz, ru, rd)
//  across the C builtins (__fp64emu_fma_*), the packed fma (rn) and the
//  unpacked fma (rn), and verifies that mid/low accuracy tiers preserve exact
//  results bit-for-bit and stay within 1 ULP on normal-range inexact inputs.
//  The reference is the CUDA __fma_* intrinsics on the device and
//  fenv-directed ::fma on the host, so the same check runs on both targets.
//  NaN results are matched by class.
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
#  include <cmath>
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

// Reference: CUDA __fma_* intrinsics on device, fenv-directed ::fma on host.
TEST_HOST_DEVICE_FUNC uint64_t ref_one(double a, double b, double c, int mode){NV_IF_ELSE_TARGET(
  NV_IS_DEVICE,
  ({
    double r;
    switch (mode)
    {
      case M_RZ:
        r = ::__fma_rz(a, b, c);
        break;
      case M_RU:
        r = ::__fma_ru(a, b, c);
        break;
      case M_RD:
        r = ::__fma_rd(a, b, c);
        break;
      default:
        r = ::__fma_rn(a, b, c);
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
    // volatile forces fma to execute between the fesetround calls and prevents
    // compile-time constant folding under the wrong mode.
    volatile double va = a, vb = b, vc = c;
    volatile double r = ::fma(va, vb, vc);
    double rr         = r;
    fesetround(old);
    return d_bits(rr);
  }))}

// Compare every FMA surface for one triple against the reference on the same target.
TEST_HOST_DEVICE_FUNC void check_triple(double x, double y, double z)
{
  cuda::__fpbits64 a = cuda::__fp64emu_from_double(x);
  cuda::__fpbits64 b = cuda::__fp64emu_from_double(y);
  cuda::__fpbits64 c = cuda::__fp64emu_from_double(z);

  assert(match((uint64_t) cuda::__fp64emu_fma_rn(a, b, c), ref_one(x, y, z, M_RN)));
  assert(match((uint64_t) cuda::__fp64emu_fma_rz(a, b, c), ref_one(x, y, z, M_RZ)));
  assert(match((uint64_t) cuda::__fp64emu_fma_ru(a, b, c), ref_one(x, y, z, M_RU)));
  assert(match((uint64_t) cuda::__fp64emu_fma_rd(a, b, c), ref_one(x, y, z, M_RD)));

  cuda::fp64emu pa = x, pb = y, pc = z;
  assert(match(d_bits((double) fma(pa, pb, pc)), ref_one(x, y, z, M_RN)));

  cuda::fp64emu_unpacked ua = (cuda::fp64emu_unpacked) x;
  cuda::fp64emu_unpacked ub = (cuda::fp64emu_unpacked) y;
  cuda::fp64emu_unpacked uc = (cuda::fp64emu_unpacked) z;
  assert(match(d_bits((double) fma(ua, ub, uc)), ref_one(x, y, z, M_RN)));
}

// Verify mid and low accuracy tiers return exact results bit-for-bit across all
// packed builtins, packed wrappers, and unpacked wrappers.
TEST_HOST_DEVICE_FUNC void check_exact_mid_low(double x, double y, double z)
{
  const cuda::__fpbits64 a = cuda::__fp64emu_from_double(x);
  const cuda::__fpbits64 b = cuda::__fp64emu_from_double(y);
  const cuda::__fpbits64 c = cuda::__fp64emu_from_double(z);

  const uint64_t r_rn = ref_one(x, y, z, M_RN);
  const uint64_t r_rz = ref_one(x, y, z, M_RZ);
  const uint64_t r_ru = ref_one(x, y, z, M_RU);
  const uint64_t r_rd = ref_one(x, y, z, M_RD);

  assert(match((uint64_t) cuda::__fp64emu_mid_fma_rn(a, b, c), r_rn));
  assert(match((uint64_t) cuda::__fp64emu_mid_fma_rz(a, b, c), r_rz));
  assert(match((uint64_t) cuda::__fp64emu_mid_fma_ru(a, b, c), r_ru));
  assert(match((uint64_t) cuda::__fp64emu_mid_fma_rd(a, b, c), r_rd));

  assert(match((uint64_t) cuda::__fp64emu_low_fma_rn(a, b, c), r_rn));
  assert(match((uint64_t) cuda::__fp64emu_low_fma_rz(a, b, c), r_rz));
  assert(match((uint64_t) cuda::__fp64emu_low_fma_ru(a, b, c), r_ru));
  assert(match((uint64_t) cuda::__fp64emu_low_fma_rd(a, b, c), r_rd));

  const cuda::fp64emu_mid pm_a = x;
  const cuda::fp64emu_mid pm_b = y;
  const cuda::fp64emu_mid pm_c = z;
  assert(match(d_bits((double) fma(pm_a, pm_b, pm_c)), r_rn));
  assert(match(d_bits((double) cuda::__fma_rn(pm_a, pm_b, pm_c)), r_rn));
  assert(match(d_bits((double) cuda::__fma_rz(pm_a, pm_b, pm_c)), r_rz));
  assert(match(d_bits((double) cuda::__fma_ru(pm_a, pm_b, pm_c)), r_ru));
  assert(match(d_bits((double) cuda::__fma_rd(pm_a, pm_b, pm_c)), r_rd));

  const cuda::fp64emu_low pl_a = x;
  const cuda::fp64emu_low pl_b = y;
  const cuda::fp64emu_low pl_c = z;
  assert(match(d_bits((double) fma(pl_a, pl_b, pl_c)), r_rn));
  assert(match(d_bits((double) cuda::__fma_rn(pl_a, pl_b, pl_c)), r_rn));
  assert(match(d_bits((double) cuda::__fma_rz(pl_a, pl_b, pl_c)), r_rz));
  assert(match(d_bits((double) cuda::__fma_ru(pl_a, pl_b, pl_c)), r_ru));
  assert(match(d_bits((double) cuda::__fma_rd(pl_a, pl_b, pl_c)), r_rd));

  const cuda::fp64emu_unpacked_mid um_a = (cuda::fp64emu_unpacked_mid) x;
  const cuda::fp64emu_unpacked_mid um_b = (cuda::fp64emu_unpacked_mid) y;
  const cuda::fp64emu_unpacked_mid um_c = (cuda::fp64emu_unpacked_mid) z;
  assert(match(d_bits((double) fma(um_a, um_b, um_c)), r_rn));

  const cuda::fp64emu_unpacked_low ul_a = (cuda::fp64emu_unpacked_low) x;
  const cuda::fp64emu_unpacked_low ul_b = (cuda::fp64emu_unpacked_low) y;
  const cuda::fp64emu_unpacked_low ul_c = (cuda::fp64emu_unpacked_low) z;
  assert(match(d_bits((double) fma(ul_a, ul_b, ul_c)), r_rn));
}

// Verify normal-range inexact results on mid/low tiers stay within 1 ULP.
TEST_HOST_DEVICE_FUNC void check_inexact_mid_low(double x, double y, double z)
{
  const cuda::__fpbits64 a = cuda::__fp64emu_from_double(x);
  const cuda::__fpbits64 b = cuda::__fp64emu_from_double(y);
  const cuda::__fpbits64 c = cuda::__fp64emu_from_double(z);

  const uint64_t r_rn = ref_one(x, y, z, M_RN);
  const uint64_t r_rz = ref_one(x, y, z, M_RZ);
  const uint64_t r_ru = ref_one(x, y, z, M_RU);
  const uint64_t r_rd = ref_one(x, y, z, M_RD);

  assert(within_ulp((uint64_t) cuda::__fp64emu_mid_fma_rn(a, b, c), r_rn, 1));
  assert(within_ulp((uint64_t) cuda::__fp64emu_mid_fma_rz(a, b, c), r_rz, 1));
  assert(within_ulp((uint64_t) cuda::__fp64emu_mid_fma_ru(a, b, c), r_ru, 1));
  assert(within_ulp((uint64_t) cuda::__fp64emu_mid_fma_rd(a, b, c), r_rd, 1));

  assert(within_ulp((uint64_t) cuda::__fp64emu_low_fma_rn(a, b, c), r_rn, 1));
  assert(within_ulp((uint64_t) cuda::__fp64emu_low_fma_rz(a, b, c), r_rz, 1));
  assert(within_ulp((uint64_t) cuda::__fp64emu_low_fma_ru(a, b, c), r_ru, 1));
  assert(within_ulp((uint64_t) cuda::__fp64emu_low_fma_rd(a, b, c), r_rd, 1));

  const cuda::fp64emu_unpacked_mid um_a = (cuda::fp64emu_unpacked_mid) x;
  const cuda::fp64emu_unpacked_mid um_b = (cuda::fp64emu_unpacked_mid) y;
  const cuda::fp64emu_unpacked_mid um_c = (cuda::fp64emu_unpacked_mid) z;
  assert(within_ulp(d_bits((double) fma(um_a, um_b, um_c)), r_rn, 1));

  const cuda::fp64emu_unpacked_low ul_a = (cuda::fp64emu_unpacked_low) x;
  const cuda::fp64emu_unpacked_low ul_b = (cuda::fp64emu_unpacked_low) y;
  const cuda::fp64emu_unpacked_low ul_c = (cuda::fp64emu_unpacked_low) z;
  assert(within_ulp(d_bits((double) fma(ul_a, ul_b, ul_c)), r_rn, 1));
}

TEST_HOST_DEVICE_FUNC double draw(cuda::std::minstd_rand& rng, const double* specials, int n)
{
  cuda::std::uniform_int_distribution<int> which(0, 3);
  cuda::std::uniform_int_distribution<int> pick(0, n - 1);
  cuda::std::uniform_int_distribution<uint64_t> bits;
  cuda::std::uniform_real_distribution<double> small(-4.0, 4.0);
  cuda::std::uniform_real_distribution<double> wide(-1.0e150, 1.0e150);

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

TEST_HOST_DEVICE_FUNC void test()
{
  // Exhaustive check over ordered triples of representative special values.
  const double specials[] = {
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.0,
    -0.5,
    from_bits(UINT64_C(0x0000000000000001)), // min subnormal
    from_bits(UINT64_C(0x800FFFFFFFFFFFFF)), // -max subnormal
    from_bits(UINT64_C(0x0010000000000000)), // min normal
    from_bits(UINT64_C(0x7FEFFFFFFFFFFFFF)), // max normal
    from_bits(UINT64_C(0x7FF0000000000000)), // +inf
    from_bits(UINT64_C(0xFFF0000000000000)), // -inf
    from_bits(UINT64_C(0x7FF8000000000000)), // +qNaN
    from_bits(UINT64_C(0x7FF0000000000001)), // +sNaN
    from_bits(UINT64_C(0xFFF0000000000001)), // -sNaN
  };
  const int n = (int) (sizeof(specials) / sizeof(specials[0]));

  for (int i = 0; i < n; i++)
  {
    for (int j = 0; j < n; j++)
    {
      for (int k = 0; k < n; k++)
      {
        check_triple(specials[i], specials[j], specials[k]);
      }
    }
  }

  // Targeted boundary cases: deep cancellation (> 64 bits), exact zero under rd,
  // subnormal output with opposite effective signs, halfway ties, and overflow recovery.
  const double min_sub  = from_bits(UINT64_C(0x0000000000000001));
  const double max_sub  = from_bits(UINT64_C(0x000FFFFFFFFFFFFF));
  const double min_norm = from_bits(UINT64_C(0x0010000000000000));
  const double max_norm = from_bits(UINT64_C(0x7FEFFFFFFFFFFFFF));

  // Deep cancellation where the upper 64 bits cancel completely.
  check_triple(1.0 + 0x1p-52, 1.0 + 0x1p-52, -(1.0 + 0x1p-51));
  check_triple(1.0 + 0x1p-52, -(1.0 + 0x1p-52), 1.0 + 0x1p-51);
  check_triple(from_bits(UINT64_C(0x3FF0000000000001)), from_bits(UINT64_C(0x3FF0000000000003)), -(1.0 + 0x1p-50));
  check_triple(from_bits(UINT64_C(0x3FF8000000000001)), from_bits(UINT64_C(0x3FF5555555555555)), -2.0);
  check_triple(1.0 + 0x1p-52, 1.0 - 0x1p-52, -1.0); // exact -2^-104

  // Exact cancellation sign under all rounding modes (especially rd -> -0.0).
  check_triple(1.5, 2.5, -3.75);
  check_triple(-1.5, 2.5, 3.75);
  check_triple(-1.5, -2.5, -3.75);
  check_triple(min_norm, 0.5, -0.5 * min_norm);

  // Opposite-sign subnormal survival under rd (must not collapse tiny positive subnormal to -0).
  check_triple(min_norm, 1.0 + 0x1p-52, -min_norm);
  check_triple(min_norm, 1.0, -(min_norm - min_sub));
  check_triple(min_sub, 1.0, 0x1p-1074);
  check_triple(min_sub, 0.5, min_sub);
  check_triple(min_sub, 0.5, -min_sub);
  check_triple(max_sub, 0.5, min_sub);
  check_triple(min_sub, min_sub, -min_sub);
  check_triple(min_sub, -min_sub, min_sub);
  check_triple(0x1p-600, 0x1p-600, -0x1p-1074);

  // Halfway ties and sticky-bit sensitivity across alignment shift boundaries (n ~ 53, 64, 108).
  check_triple(1.0, 1.0, 0x1p-53);
  check_triple(1.0, 1.0, 0x1p-53 + 0x1p-105);
  check_triple(1.0 + 0x1p-52, 1.0, 0x1p-53);
  check_triple(1.0 + 0x1p-52, 1.0, -0x1p-53);
  check_triple(1.0 + 0x1p-52, 1.0 + 0x1p-52, 0x1p-53);
  check_triple(1.0, 1.0, 0x1p-64);
  check_triple(1.0, 1.0, -0x1p-64);
  check_triple(1.0, 1.0, 0x1p-108);
  check_triple(1.0, 1.0, -0x1p-108);
  check_triple(1.0 + 0x1p-52, 1.0 + 0x1p-52, 0x1p-104);
  check_triple(1.0 + 0x1p-52, 1.0 + 0x1p-52, -0x1p-104);
  check_triple(1.0 + 0x1p-52, 1.0 + 0x1p-52, 0x1p-109);
  check_triple(1.0 + 0x1p-52, 1.0 + 0x1p-52, -0x1p-109);
  check_triple(-(1.0 + 0x1p-52), 1.0 + 0x1p-52, 0x1p-109);
  check_triple(-(1.0 + 0x1p-52), 1.0 + 0x1p-52, -0x1p-109);
  check_triple(1.0, 1.0, 0x1p-109);
  check_triple(1.0, 1.0, -0x1p-109);
  check_triple(-1.0, 1.0, 0x1p-109);
  check_triple(-1.0, 1.0, -0x1p-109);
  check_triple(0x1p-33, 0x1p-33, 1.0);
  check_triple(-0x1p-33, 0x1p-33, 1.0);
  check_triple(0x1p-33, 0x1p-33, -1.0);
  check_triple(-0x1p-33, 0x1p-33, -1.0);
  check_triple(0x1p-33, 0x1p-33, 1.0 + 0x1p-52);
  check_triple(-0x1p-33, 0x1p-33, 1.0 + 0x1p-52);
  check_triple(0x1p-33, 0x1p-33, -(1.0 + 0x1p-52));
  check_triple(-0x1p-33, 0x1p-33, -(1.0 + 0x1p-52));

  // Intermediate product overflow cancelled back into finite range by c.
  check_triple(max_norm, 2.0, -max_norm);
  check_triple(max_norm, -2.0, max_norm);
  check_triple(0x1p+1023, 2.0, -0x1p+1023);
  check_triple(max_norm, 1.5, -max_norm);

  // Deterministic pseudo-random sweep (including TwoProd cancellations).
  cuda::std::minstd_rand rng(0xF3A64u);
  for (int i = 0; i < 512; i++)
  {
    const double x = draw(rng, specials, n);
    const double y = draw(rng, specials, n);
    double z       = draw(rng, specials, n);
    if ((i & 3) == 0)
    {
      z = -(x * y);
    }
    check_triple(x, y, z);
  }

  // mid and low accuracy tiers: exact results must be returned bit-for-bit
  // (small integers, c == 0, scaled additions, exact cancellations) and normal-range
  // inexact results must stay within 1 ULP.
  check_exact_mid_low(-3.0, 1.0, 0.0);
  check_exact_mid_low(1.0, 1.0, 1.0);
  check_exact_mid_low(-1.0, 1.0, 0.0);
  check_exact_mid_low(1.5, 2.5, -3.75);
  check_exact_mid_low(-1.5, 2.5, 3.75);
  check_exact_mid_low(1.0 + 0x1p-52, 1.0 - 0x1p-52, -1.0);
  const double exact_vals[] = {-7.0, -3.0, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 2.0, 3.0, 7.0};
  const int n_exact         = (int) (sizeof(exact_vals) / sizeof(exact_vals[0]));
  for (int i = 0; i < n_exact; i++)
  {
    for (int j = 0; j < n_exact; j++)
    {
      for (int k = 0; k < n_exact; k++)
      {
        check_exact_mid_low(exact_vals[i], exact_vals[j], exact_vals[k]);
      }
    }
  }
  // Scaled additions (exact powers-of-two factor) and normal-range inexact sweep.
  cuda::std::uniform_real_distribution<double> normal_dist(-100.0, 100.0);
  for (int i = 0; i < 128; i++)
  {
    const double x = normal_dist(rng);
    const double y = normal_dist(rng);
    const double z = normal_dist(rng);
    check_inexact_mid_low(x, y, z);
    check_inexact_mid_low(x, 0.5, z);
    check_inexact_mid_low(x, y, -(x * y));
  }

  // Chained unpacked FMA: bit 0 of an unpacked mantissa (2^-61 relative to the implicit bit)
  // must survive exact cancellation, partial cancellation, near-tie rounding, and bit-62 carry.
  {
    const cuda::fp64emu_unpacked u_one  = (cuda::fp64emu_unpacked) 1.0;
    const cuda::fp64emu_unpacked u_mone = (cuda::fp64emu_unpacked) (-1.0);
    const cuda::fp64emu_unpacked u_eps  = (cuda::fp64emu_unpacked) 0x1p-61;

    // 1 + 2^-61 chained into exact cancellation -> 2^-61 (must not cancel to 0).
    const cuda::fp64emu_unpacked u_plus = fma(u_one, u_one, u_eps);
    assert(d_bits((double) fma(u_plus, u_one, u_mone)) == d_bits(0x1p-61));
    assert(d_bits((double) fma(u_plus, u_mone, u_one)) == d_bits(-0x1p-61));

    // Exact even unpacked mantissas (1 +- 2^-60, -(1 + 2^-60)) must not acquire a spurious bit 0.
    const cuda::fp64emu_unpacked u_eps2 = (cuda::fp64emu_unpacked) 0x1p-60;
    const cuda::fp64emu_unpacked u_even = fma(u_one, u_one, u_eps2);
    assert(d_bits((double) fma(u_even, u_one, u_mone)) == d_bits(0x1p-60));
    const cuda::fp64emu_unpacked u_even_neg = fma(u_mone, u_one, -u_eps2);
    assert(d_bits((double) fma(u_even_neg, u_one, u_one)) == d_bits(-0x1p-60));
    const cuda::fp64emu_unpacked u_even_sub = fma(u_one, u_one, -u_eps2);
    assert(d_bits((double) fma(u_even_sub, u_one, u_mone)) == d_bits(-0x1p-60));

    // 1 + 2^-61 chained into partial cancellation (hot path) -> 2^-15 + 2^-61.
    const cuda::fp64emu_unpacked u_part = (cuda::fp64emu_unpacked) (-(1.0 - 0x1p-15));
    assert(d_bits((double) fma(u_plus, u_one, u_part)) == d_bits(0x1p-15 + 0x1p-61));

    // Bit 0 breaks a halfway tie upward under round-to-nearest-even.
    const cuda::fp64emu_unpacked u_half = (cuda::fp64emu_unpacked) 0x1p-53;
    assert(d_bits((double) fma(u_plus, u_one, u_half)) == d_bits(1.0 + 0x1p-52));
    const cuda::fp64emu_unpacked u_tie = fma(u_one, u_one, u_half);
    assert(d_bits((double) fma(u_tie, u_one, u_eps)) == d_bits(1.0 + 0x1p-52));

    // Inexact unpacked FMA sets sticky bit 0; cancelling the leading terms must keep it nonzero.
    const cuda::fp64emu_unpacked u_a       = (cuda::fp64emu_unpacked) (1.0 + 0x1p-52);
    const cuda::fp64emu_unpacked u_inexact = fma(u_a, u_a, (cuda::fp64emu_unpacked) 0.0);
    const cuda::fp64emu_unpacked u_cancel  = fma(u_inexact, u_one, (cuda::fp64emu_unpacked) (-(1.0 + 0x1p-51)));
    assert(d_bits((double) u_cancel) == d_bits(0x1p-61));

    // Carry out of bit 61 (amt == 1) with full 62-bit operands, positive and negative.
    const double d_big                  = from_bits(UINT64_C(0x3FEFFFFFFFFFFFFF)); // 1 - 2^-53
    const double d_big_c                = from_bits(UINT64_C(0x401FFFFFFFFFFFFF)); // 8 - 2^-50
    const cuda::fp64emu_unpacked u_big  = fma((cuda::fp64emu_unpacked) d_big, u_one, (cuda::fp64emu_unpacked) 0x1p-62);
    const cuda::fp64emu_unpacked u_bigc = (cuda::fp64emu_unpacked) d_big_c;
    assert(d_bits((double) fma(u_big, u_big, u_bigc)) == ref_one(d_big, d_big, d_big_c, M_RN));
    assert(d_bits((double) fma(-u_big, u_big, -u_bigc)) == ref_one(-d_big, d_big, -d_big_c, M_RN));
  }
}

int main(int, char**)
{
  test();

  return 0;
}
