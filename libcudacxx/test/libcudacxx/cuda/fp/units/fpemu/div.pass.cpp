// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: fp64emu division (correctly rounded, bit-exact).
//
//  Validates that the fpemu division reproduces, bit-for-bit, correctly-rounded
//  IEEE-754 binary64 division for all four rounding modes (rn, rz, ru, rd) across
//  the C builtins (__fp64emu_ddiv_*), the packed operator/ (rn) and the unpacked
//  operator/ (rn). The reference is the CUDA __ddiv_* intrinsics on the device and
//  fenv-directed division on the host, so the same check runs on the host and,
//  under CUDA, on the device. NaN results are matched by class.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// fpemu helpers are host/device functions and are not supported in tile mode.

#include <cuda/cmath>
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

// Reference: CUDA __ddiv_* intrinsics on device, fenv-directed division on host.
TEST_HOST_DEVICE_FUNC uint64_t ref_one(double a, double b, int mode){NV_IF_ELSE_TARGET(
  NV_IS_DEVICE,
  ({
    double q;
    switch (mode)
    {
      case M_RZ:
        q = __ddiv_rz(a, b);
        break;
      case M_RU:
        q = __ddiv_ru(a, b);
        break;
      case M_RD:
        q = __ddiv_rd(a, b);
        break;
      default:
        q = __ddiv_rn(a, b);
        break; // M_RN
    }
    return d_bits(q);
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
    // volatile forces the divsd to execute (in memory) between the fesetround
    // calls and prevents compile-time constant folding under the wrong mode.
    volatile double va = a, vb = b;
    volatile double q = va / vb;
    double r          = q;
    fesetround(old);
    return d_bits(r);
  }))}

// Compare every division surface for one pair against the reference on the same
// target.
TEST_HOST_DEVICE_FUNC void check_pair(double x, double y)
{
  cuda::__fpbits64 a = cuda::__fp64emu_from_double(x);
  cuda::__fpbits64 b = cuda::__fp64emu_from_double(y);

  assert(match((uint64_t) cuda::__fp64emu_ddiv_rn(a, b), ref_one(x, y, M_RN)));
  assert(match((uint64_t) cuda::__fp64emu_ddiv_rz(a, b), ref_one(x, y, M_RZ)));
  assert(match((uint64_t) cuda::__fp64emu_ddiv_ru(a, b), ref_one(x, y, M_RU)));
  assert(match((uint64_t) cuda::__fp64emu_ddiv_rd(a, b), ref_one(x, y, M_RD)));

  cuda::fp64emu pa = x, pb = y;
  assert(match(d_bits((double) (pa / pb)), ref_one(x, y, M_RN)));

  cuda::fp64emu_unpacked ua = (cuda::fp64emu_unpacked) x, ub = (cuda::fp64emu_unpacked) y;
  assert(match(d_bits((double) (ua / ub)), ref_one(x, y, M_RN)));
}

// Check mid and low accuracy tiers on normal-range finite pairs: within 1 ULP for rn,
// and exact for directed modes.
TEST_HOST_DEVICE_FUNC void check_pair_mid_low(double x, double y)
{
  const cuda::__fpbits64 a = cuda::__fp64emu_from_double(x);
  const cuda::__fpbits64 b = cuda::__fp64emu_from_double(y);
  const uint64_t r_rn      = ref_one(x, y, M_RN);
  const uint64_t r_rz      = ref_one(x, y, M_RZ);
  const uint64_t r_ru      = ref_one(x, y, M_RU);
  const uint64_t r_rd      = ref_one(x, y, M_RD);

  assert(within_ulp((uint64_t) cuda::__fp64emu_mid_ddiv_rn(a, b), r_rn, 1));
  assert(within_ulp((uint64_t) cuda::__fp64emu_low_ddiv_rn(a, b), r_rn, 1));

  const cuda::fp64emu_mid pm_a = x;
  const cuda::fp64emu_mid pm_b = y;
  assert(within_ulp(d_bits((double) (pm_a / pm_b)), r_rn, 1));
  assert(within_ulp(d_bits((double) cuda::__ddiv_rn(pm_a, pm_b)), r_rn, 1));
  assert(match(d_bits((double) cuda::__ddiv_rz(pm_a, pm_b)), r_rz));
  assert(match(d_bits((double) cuda::__ddiv_ru(pm_a, pm_b)), r_ru));
  assert(match(d_bits((double) cuda::__ddiv_rd(pm_a, pm_b)), r_rd));

  const cuda::fp64emu_low pl_a = x;
  const cuda::fp64emu_low pl_b = y;
  assert(within_ulp(d_bits((double) (pl_a / pl_b)), r_rn, 1));
  assert(within_ulp(d_bits((double) cuda::__ddiv_rn(pl_a, pl_b)), r_rn, 1));
  assert(match(d_bits((double) cuda::__ddiv_rz(pl_a, pl_b)), r_rz));
  assert(match(d_bits((double) cuda::__ddiv_ru(pl_a, pl_b)), r_ru));
  assert(match(d_bits((double) cuda::__ddiv_rd(pl_a, pl_b)), r_rd));

  const cuda::fp64emu_unpacked_mid um_a = (cuda::fp64emu_unpacked_mid) x;
  const cuda::fp64emu_unpacked_mid um_b = (cuda::fp64emu_unpacked_mid) y;
  assert(within_ulp(d_bits((double) (um_a / um_b)), r_rn, 1));

  const cuda::fp64emu_unpacked_low ul_a = (cuda::fp64emu_unpacked_low) x;
  const cuda::fp64emu_unpacked_low ul_b = (cuda::fp64emu_unpacked_low) y;
  assert(within_ulp(d_bits((double) (ul_a / ul_b)), r_rn, 1));
}

// The four classes the old randomized sweep drew from: a special value, a small
// magnitude where the quotient stays normal, a wide-exponent value, and an
// arbitrary bit pattern.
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

// Exhaustively divides every ordered pair of the representative special values
// and checks each surface against the correctly-rounded reference, then repeats
// the check over a deterministic pseudo-random sweep.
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
    -3.0,
    0.5,
    -0.5,
    100.0,
    -100.0,
    3.14159265358979,
    -3.14159265358979,
    1e-300,
    -1e-300,
    1e300,
    -1e300,
    from_bits(0x0000000000000001ULL), // min subnormal
    from_bits(0x800FFFFFFFFFFFFFULL), // -max subnormal
    from_bits(0x0010000000000000ULL), // min normal
    from_bits(0x7FF0000000000000ULL), // +inf
    from_bits(0xFFF0000000000000ULL), // -inf
    from_bits(0x7FF8000000000000ULL), // +qNaN
    from_bits(0xFFF8000000000000ULL), // -qNaN
    from_bits(0x7FF0000000000001ULL), // +sNaN
  };
  const int n = (int) (sizeof(specials) / sizeof(specials[0]));

  for (int i = 0; i < n; i++)
  {
    for (int j = 0; j < n; j++)
    {
      check_pair(specials[i], specials[j]);
    }
  }

  cuda::std::minstd_rand rng(0xD1D1DEu);
  for (int i = 0; i < 512; i++)
  {
    check_pair(draw(rng, specials, n), draw(rng, specials, n));
  }

  // Near-midpoint quotients: solve q_odd * B == +-r (mod 2^54) for odd 53-bit B and
  // small odd r, so 2*A/B sits within r/(2*B) < 2^-45 ULP of a binary64 midpoint.
  cuda::std::uniform_int_distribution<uint64_t> u64_dist;
  for (int i = 0; i < 64; i++)
  {
    const uint64_t u = u64_dist(rng);
    const uint64_t B = (UINT64_C(1) << 52) | (u & ((UINT64_C(1) << 52) - 1)) | 1;
    uint64_t inv     = B;
    inv *= UINT64_C(2) - B * inv;
    inv *= UINT64_C(2) - B * inv;
    inv *= UINT64_C(2) - B * inv;
    inv *= UINT64_C(2) - B * inv;
    inv *= UINT64_C(2) - B * inv;
    const uint64_t r     = (((u >> 52) & 0x7Fu) << 1) | 1;
    const uint64_t mask  = (UINT64_C(1) << 54) - 1;
    const uint64_t t     = (r * inv) & mask;
    const bool below     = (t >> 53) != 0;
    const uint64_t q_odd = below ? t : ((UINT64_C(1) << 54) - t);
    const uint64_t lo    = q_odd * B;
    const uint64_t hi    = cuda::mul_hi(q_odd, B);
    uint64_t A           = 0;
    if (below)
    {
      A = (hi << 10) | ((lo - r) >> 54);
    }
    else
    {
      const uint64_t lo_adj = lo + r;
      const uint64_t hi_adj = hi + (lo_adj < lo ? 1 : 0);
      A                     = (hi_adj << 10) | (lo_adj >> 54);
    }
    const double da = cuda::std::ldexp(static_cast<double>(A), -51);
    const double db = cuda::std::ldexp(static_cast<double>(B), -52);
    check_pair(da, db);
    check_pair(-da, db);
    check_pair_mid_low(da, db);
  }

  // Exact and near-exact quotients ((q * b) and +-1 ULP).
  const double exact_divs[] = {1.0, 3.0, 5.0, 7.0, 49.0, 1.0 + 0x1p-26, 1.5 + 0x1p-25};
  for (int i = 0; i < (int) (sizeof(exact_divs) / sizeof(exact_divs[0])); i++)
  {
    const double b = exact_divs[i];
    const double q = 1.0 + static_cast<double>(i) * 0x1p-20;
    const double a = q * b;
    check_pair(a, b);
    check_pair(from_bits(d_bits(a) + 1), b);
    check_pair(from_bits(d_bits(a) - 1), b);
    check_pair_mid_low(a, b);
    check_pair_mid_low(from_bits(d_bits(a) + 1), b);
  }

  // mid/low normal-range randomized sweep.
  cuda::std::uniform_real_distribution<double> norm_dist(0.5, 100.0);
  for (int i = 0; i < 128; i++)
  {
    const double x = norm_dist(rng) * ((i & 1) ? -1.0 : 1.0);
    const double y = norm_dist(rng) * ((i & 2) ? -1.0 : 1.0);
    check_pair_mid_low(x, y);
  }

  // Chained unpacked high division must preserve guard bits so (a / b) * b recovers a
  // even where plain binary64 double loses the low bit (e.g. (1/49)*49 != 1.0 in double),
  // and drifted-Inf sentinels (inf*2)/(inf*4) must produce NaN.
  {
    const double denoms[] = {3.0, 7.0, 11.0, 49.0, 107.0, 0x1.3p0};
    for (int i = 0; i < (int) (sizeof(denoms) / sizeof(denoms[0])); i++)
    {
      const cuda::fp64emu_unpacked u_one = (cuda::fp64emu_unpacked) 1.0;
      const cuda::fp64emu_unpacked u_d   = (cuda::fp64emu_unpacked) denoms[i];
      const cuda::fp64emu_unpacked u_q   = u_one / u_d;
      assert(d_bits((double) (u_q * u_d)) == d_bits(1.0));
    }

    // Sum of 64 unpacked 1/49 quotients must match 64.0 / 49.0 bit-for-bit.
    const cuda::fp64emu_unpacked u_q49 = (cuda::fp64emu_unpacked) 1.0 / (cuda::fp64emu_unpacked) 49.0;
    cuda::fp64emu_unpacked acc         = (cuda::fp64emu_unpacked) 0.0;
    for (int i = 0; i < 64; i++)
    {
      acc = acc + u_q49;
    }
    assert(d_bits((double) acc) == ref_one(64.0, 49.0, M_RN));

    const cuda::fp64emu_unpacked u_inf = (cuda::fp64emu_unpacked) from_bits(0x7FF0000000000000ULL);
    const cuda::fp64emu_unpacked inf2  = u_inf * (cuda::fp64emu_unpacked) 2.0;
    const cuda::fp64emu_unpacked inf4  = u_inf * (cuda::fp64emu_unpacked) 4.0;
    assert(is_nan_bits(d_bits((double) (inf2 / inf4))));
  }

#if !defined(_CCCL_FPEMU_PACKED_VIA_UNPACKED) || (_CCCL_FPEMU_PACKED_VIA_UNPACKED == 0)
  // Exact 8086 NaN payload propagation for high packed division: qNaN beats sNaN,
  // larger magnitude payload wins, and ties prefer the positive sign.
  {
    constexpr uint64_t snan_lo = 0x7FF0000000000001ULL;
    constexpr uint64_t snan_hi = 0xFFF0000000000002ULL;
    constexpr uint64_t qnan_lo = 0x7FF8000000000001ULL;
    constexpr uint64_t qnan_hi = 0xFFF8000000000002ULL;
    constexpr uint64_t qnan_m1 = 0xFFF8000000000001ULL;
    constexpr uint64_t inf_pos = 0x7FF0000000000000ULL;
    constexpr uint64_t one     = 0x3FF0000000000000ULL;
    constexpr uint64_t qbit    = 0x0008000000000000ULL;

    assert(cuda::__fp64emu_ddiv_rn(snan_lo, one) == (snan_lo | qbit));
    assert(cuda::__fp64emu_ddiv_rn(one, snan_lo) == (snan_lo | qbit));
    assert(cuda::__fp64emu_ddiv_rn(inf_pos, snan_lo) == (snan_lo | qbit));
    assert(cuda::__fp64emu_ddiv_rn(snan_lo, inf_pos) == (snan_lo | qbit));
    assert(cuda::__fp64emu_ddiv_rn(snan_hi, qnan_lo) == qnan_lo);
    assert(cuda::__fp64emu_ddiv_rn(qnan_lo, snan_hi) == qnan_lo);
    assert(cuda::__fp64emu_ddiv_rn(snan_lo, snan_hi) == (snan_hi | qbit));
    assert(cuda::__fp64emu_ddiv_rn(qnan_lo, qnan_hi) == qnan_hi);
    assert(cuda::__fp64emu_ddiv_rn(qnan_m1, qnan_lo) == qnan_lo);
    assert(cuda::__fp64emu_ddiv_rn(qnan_lo, qnan_m1) == qnan_lo);
  }
#endif
}

int main(int, char**)
{
  test();

  return 0;
}
