// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: enable-tile
// UNSUPPORTED: force-tile
// error: device math intrinsics are unsupported in tile code

//===----------------------------------------------------------------------===//
//
//  Unit test: fpmp2 nextafter, exact on the limbs.
//
//  The result is the value next to x toward y among the values of the normalized
//  pairs (hi, lo), hi = RN(hi + lo). The low limb moves to the limb next to it,
//  so nextafter(1, 2) is (1, denorm_min) and not 1 + epsilon(). At the midpoint
//  of two limbs, where the low limb is half the gap, the step goes over to the
//  pair of the other limb. Checked bit for bit at the three accuracy levels of
//  both types: the steps of a zero and a nonzero low limb, the steps onto and
//  past a midpoint on either side of a power of two, a walk from x to y, the
//  smallest binades, zero, the largest finite value and the infinities, NaN,
//  the two pairs of one value, and loose pairs at fpmp2_accuracy::low.
//
//===----------------------------------------------------------------------===//

#include <cuda/fpmp>
#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "test_macros.h"

TEST_HOST_DEVICE_FUNC bool same_bits(float a, float b)
{
  return cuda::std::bit_cast<cuda::std::uint32_t>(a) == cuda::std::bit_cast<cuda::std::uint32_t>(b);
}

TEST_HOST_DEVICE_FUNC bool same_bits(double a, double b)
{
  return cuda::std::bit_cast<cuda::std::uint64_t>(a) == cuda::std::bit_cast<cuda::std::uint64_t>(b);
}

// The limbs are compared on their bits: a comparison of subnormal limbs is not reliable with
// --use_fast_math on the device, and the sign of a zero limb counts.
template <class MP2, class L>
TEST_HOST_DEVICE_FUNC bool limbs(MP2 r, L hi, L lo)
{
  return same_bits(r.hi(), hi) && same_bits(r.lo(), lo);
}

template <class MP2>
TEST_HOST_DEVICE_FUNC bool same_limbs(MP2 a, MP2 b)
{
  return same_bits(a.hi(), b.hi()) && same_bits(a.lo(), b.lo());
}

// --use_fast_math flushes subnormal float limbs on the device; the fp64mp2 limbs keep them.
template <class L>
TEST_HOST_DEVICE_FUNC constexpr bool has_subnormal_limbs()
{
  return cuda::std::is_same_v<L, double> || !TEST_HAS_CUDA_FAST_MATH;
}

// ---- one step of the low limb ----------------------------------------------------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_steps()
{
  const L dm   = cuda::std::numeric_limits<L>::denorm_min();
  const L leps = cuda::std::numeric_limits<L>::epsilon(); // 2^(1-p)
  const L zero = L(0);
  const L one  = L(1);
  const L two  = L(2);

  // From a zero low limb the step is denorm_min of the limb type, in every binade and on either
  // side of a power of two.
  assert(limbs(nextafter(MP2(one), MP2(two)), one, dm));
  assert(limbs(nextafter(MP2(one), MP2(zero)), one, -dm));
  assert(limbs(nextafter(MP2(-one), MP2(-two)), -one, -dm));
  assert(limbs(nextafter(MP2(-one), MP2(zero)), -one, dm));
  assert(limbs(nextafter(MP2(two), MP2(L(3))), two, dm));
  assert(limbs(nextafter(MP2(two), MP2(one)), two, -dm));
  assert(limbs(nextafter(MP2(L(0x1p100)), MP2(zero)), L(0x1p100), -dm));
  assert(limbs(nextafter(MP2(L(-1.5)), MP2(L(7))), L(-1.5), dm));

  // And back onto the limb, whose low limb is +0.
  assert(limbs(nextafter(MP2(one, dm), MP2(zero)), one, zero));
  assert(limbs(nextafter(MP2(one, -dm), MP2(two)), one, zero));
  assert(limbs(nextafter(MP2(-one, dm), MP2(-two)), -one, zero));
  if (has_subnormal_limbs<L>())
  {
    assert(limbs(nextafter(MP2(one, dm), MP2(two)), one, 2 * dm));
    assert(limbs(nextafter(MP2(one, -dm), MP2(zero)), one, -2 * dm));
  }

  // A nonzero low limb moves to the limb next to it: by its ulp, and by half of that toward zero
  // from a power of two. It is far finer than epsilon(), the spacing of the 2p-digit numbers.
  const L t = cuda::std::ldexp(one, -70);
  assert(limbs(nextafter(MP2(one, t), MP2(two)), one, t * (one + leps)));
  assert(limbs(nextafter(MP2(one, t), MP2(zero)), one, t * (one - leps / 2)));
  assert(limbs(nextafter(MP2(one, -t), MP2(two)), one, -t * (one - leps / 2)));
  assert(limbs(nextafter(MP2(one, -t), MP2(zero)), one, -t * (one + leps)));
  assert(limbs(nextafter(MP2(-one, t), MP2(-two)), -one, t * (one - leps / 2)));
  assert(limbs(nextafter(MP2(-one, t), MP2(zero)), -one, t * (one + leps)));
  assert(limbs(nextafter(MP2(L(1.5), L(3) * t), MP2(two)), L(1.5), L(3) * t + 2 * t * leps));
  assert(limbs(nextafter(MP2(one, t * (one + leps)), MP2(zero)), one, t));
  const MP2 eps = cuda::std::numeric_limits<MP2>::epsilon();
  assert(limbs(nextafter(MP2(one, eps.hi()), MP2(two)), one, eps.hi() * (one + leps)));

  // Each step is undone by the step back.
  const MP2 x(L(1.5), L(3) * t);
  assert(same_limbs(nextafter(nextafter(x, MP2(two)), MP2(one)), x));
  assert(same_limbs(nextafter(nextafter(x, MP2(one)), MP2(two)), x));
  assert(same_limbs(nextafter(nextafter(MP2(one), MP2(two)), MP2(zero)), MP2(one)));
  assert(same_limbs(nextafter(nextafter(MP2(one), MP2(zero)), MP2(two)), MP2(one)));
}

// ---- the midpoint of two limbs -------------------------------------------------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_midpoints()
{
  const L leps = cuda::std::numeric_limits<L>::epsilon(); // 2^(1-p), the ulp of 1
  const L u    = leps / 2; // half the gap above 1
  const L pu   = u * (L(1) - u); // the limb before u
  const L zero = L(0);
  const L one  = L(1);
  const L two  = L(2);
  const L odd  = one + 2 * u; // the limb after 1
  const L even = one + 4 * u;

  // 1 + u is the midpoint of 1 and its successor, held by the even limb 1. One step further the
  // value is nearer the successor, which holds it with a low limb that shrinks.
  assert(limbs(nextafter(MP2(one, pu), MP2(two)), one, u));
  assert(limbs(nextafter(MP2(one, u), MP2(two)), odd, -pu));
  assert(limbs(nextafter(MP2(odd, -pu), MP2(zero)), one, u));
  assert(limbs(nextafter(MP2(one, u), MP2(zero)), one, pu));

  // 1 + 3u is the midpoint above an odd limb, so the step onto it lands on the pair of the even
  // limb after it.
  assert(limbs(nextafter(MP2(odd, pu), MP2(two)), even, -u));
  assert(limbs(nextafter(MP2(even, -u), MP2(two)), even, -pu));
  assert(limbs(nextafter(MP2(even, -u), MP2(zero)), odd, pu));
  assert(limbs(nextafter(MP2(even, -pu), MP2(zero)), even, -u));

  // Below a power of two the gap is half as wide: 1 - u/2 is the midpoint of 1 - u and 1.
  const L below = one - u;
  const L pv    = (u / 2) * (one - u); // the limb before u/2
  assert(limbs(nextafter(MP2(one, -pv), MP2(zero)), one, -u / 2));
  assert(limbs(nextafter(MP2(one, -u / 2), MP2(zero)), below, pv));
  assert(limbs(nextafter(MP2(below, pv), MP2(two)), one, -u / 2));
  assert(limbs(nextafter(MP2(one, -u / 2), MP2(two)), one, -pv));
  assert(limbs(nextafter(MP2(-one, u / 2), MP2(zero)), -below, -pv));

  // A walk from x to y passes every value between them once and ends on y.
  const MP2 y(even, -u * (one - 2 * u)); // two values past the midpoint 1 + 3u
  MP2 r(odd, u * (one - 2 * u)); // two values before it
  int steps = 0;
  while (!same_limbs(r, y) && steps < 10)
  {
    r = nextafter(r, y);
    ++steps;
  }
  assert(steps == 4);
  r     = y;
  steps = 0;
  while (!same_limbs(r, MP2(odd, u * (one - 2 * u))) && steps < 10)
  {
    r = nextafter(r, MP2(odd, u * (one - 2 * u)));
    ++steps;
  }
  assert(steps == 4);
}

// ---- zero, and the smallest binades ---------------------------------------------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_small()
{
  using nl     = cuda::std::numeric_limits<MP2>;
  const L zero = L(0);
  const L one  = L(1);
  const L dm   = cuda::std::numeric_limits<L>::denorm_min();

  // nextafter(x, y) is y where they are equal, so the sign of a zero y is the result's.
  assert(limbs(nextafter(MP2(zero), MP2(-zero)), -zero, zero));
  assert(limbs(nextafter(MP2(-zero), MP2(zero)), zero, zero));

  assert(same_limbs(nextafter(MP2(zero), MP2(one)), nl::denorm_min()));
  assert(limbs(nextafter(MP2(-zero), MP2(one)), dm, zero));
  assert(limbs(nextafter(MP2(zero), MP2(-one)), -dm, zero));

  // A zero result keeps the sign of x.
  assert(limbs(nextafter(MP2(-dm), MP2(one)), -zero, zero));
  assert(limbs(nextafter(MP2(dm), MP2(-one)), zero, zero));

  // min() of the pair type is far above the smallest binades of the limb: the step is denorm_min.
  const L min_hi = nl::min().hi();
  assert(limbs(nextafter(nl::min(), MP2(zero)), min_hi, -dm));
  assert(limbs(nextafter(nl::min(), MP2(one)), min_hi, dm));

  if (has_subnormal_limbs<L>())
  {
    // The subnormal limbs and the binade above them are denorm_min apart, half of which is not
    // a limb: the low limb is zero and the step is to the next limb.
    const L tiny = cuda::std::ldexp(one, cuda::std::numeric_limits<L>::min_exponent - 4);
    assert(limbs(nextafter(MP2(tiny), MP2(one)), tiny + dm, zero));
    assert(limbs(nextafter(MP2(tiny), MP2(zero)), tiny - dm, zero));
    const L lmin = (cuda::std::numeric_limits<L>::min)();
    assert(limbs(nextafter(MP2(lmin), MP2(one)), lmin + dm, zero));
    assert(limbs(nextafter(MP2(lmin), MP2(zero)), lmin - dm, zero));

    // In the next binade the limbs are 2 denorm_min apart, and denorm_min is the midpoint.
    const L mid = 2 * lmin;
    assert(limbs(nextafter(MP2(mid), MP2(one)), mid, dm));
    assert(limbs(nextafter(MP2(mid, dm), MP2(one)), mid + 2 * dm, zero));
    assert(limbs(nextafter(MP2(mid + 2 * dm), MP2(one)), mid + 4 * dm, -dm));
    assert(limbs(nextafter(MP2(mid + 4 * dm, -dm), MP2(one)), mid + 4 * dm, zero));
    assert(limbs(nextafter(MP2(mid + 4 * dm), MP2(zero)), mid + 4 * dm, -dm));
    assert(limbs(nextafter(MP2(mid), MP2(zero)), mid - dm, zero));
  }
}

// ---- the largest finite value, the infinities and NaN --------------------------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_ends()
{
  using nl         = cuda::std::numeric_limits<MP2>;
  const MP2 mx     = nl::max();
  const MP2 lowest = nl::lowest();
  const L inf      = cuda::std::numeric_limits<L>::infinity();
  const L zero     = L(0);

  // max() is the largest limb over the largest low limb below half its ulp: the next value is
  // the infinity, and the one before has the low limb before that one.
  const L ulp_lo = cuda::std::ldexp(L(1), nl::max_exponent - 1 - nl::digits); // 2^(emax-2p)
  const MP2 g(mx.hi(), mx.lo() - ulp_lo);
  assert(same_limbs(nextafter(mx, MP2(zero)), g));
  assert(same_limbs(nextafter(g, MP2(inf)), mx));
  assert(limbs(nextafter(mx, MP2(inf)), inf, zero));
  assert(same_limbs(nextafter(MP2(inf), MP2(zero)), mx));
  assert(same_limbs(nextafter(MP2(-inf), MP2(zero)), lowest));
  assert(limbs(nextafter(lowest, MP2(-inf)), -inf, zero));
  assert(same_limbs(nextafter(lowest, MP2(zero)), MP2(-g.hi(), -g.lo())));
  assert(limbs(nextafter(MP2(inf), MP2(inf)), inf, zero));
  assert(limbs(nextafter(MP2(mx.hi()), MP2(inf)), mx.hi(), cuda::std::numeric_limits<L>::denorm_min()));

  const MP2 qnan = nl::quiet_NaN();
  assert(cuda::std::isnan(nextafter(qnan, MP2(L(1))).hi()));
  assert(cuda::std::isnan(nextafter(MP2(L(1)), qnan).hi()));
  assert(cuda::std::isnan(nextafter(qnan, qnan).hi()));

  // A pair that fpmp_isnan reports is a NaN operand: a NaN in either limb, or two infinities of
  // opposite sign, which an overflowing product leaves at fpmp2_accuracy::low. Two infinities
  // of one sign are that infinity.
  const L nan = cuda::std::numeric_limits<L>::quiet_NaN();
  assert(cuda::std::isnan(nextafter(MP2(inf, -inf), MP2(L(1))).hi()));
  assert(cuda::std::isnan(nextafter(MP2(-inf, inf), MP2(L(1))).hi()));
  assert(cuda::std::isnan(nextafter(MP2(L(1)), MP2(inf, -inf)).hi()));
  assert(cuda::std::isnan(nextafter(MP2(inf, nan), MP2(L(1))).hi()));
  assert(cuda::std::isnan(nextafter(MP2(L(1), nan), MP2(L(2))).hi()));
  assert(cuda::std::isnan(nextafter(MP2(L(1)), MP2(L(2), nan)).hi()));
  assert(same_limbs(nextafter(MP2(inf, inf), MP2(zero)), mx));
  assert(same_limbs(nextafter(MP2(-inf, -inf), MP2(zero)), lowest));
}

// ---- the two pairs of one value within |lo| <= ulp(hi)/2 ------------------------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_two_forms()
{
  const L dm  = cuda::std::numeric_limits<L>::denorm_min();
  const L u   = cuda::std::ldexp(L(1), -cuda::std::numeric_limits<L>::digits); // half an ulp of 1
  const L pu  = u * (L(1) - u); // the limb before u
  const L one = L(1);
  const L two = L(2);

  // (1, -u) is the limb 1 - u.
  const L below = one - u;
  const MP2 x(one, -u);
  assert(limbs(nextafter(x, MP2(L(0))), below, -dm));
  assert(limbs(nextafter(x, MP2(two)), below, dm));
  assert(limbs(nextafter(x, MP2(below)), below, L(0)));
  assert(limbs(nextafter(MP2(below), x), below, L(0)));
  assert(limbs(nextafter(MP2(below, -dm), x), below, L(0)));

  // A midpoint: 1 + 3u is (1 + 2u, u) and (1 + 4u, -u), and the second is its normalized pair.
  const MP2 odd(one + 2 * u, u);
  const MP2 even(one + 4 * u, -u);
  assert(limbs(nextafter(odd, MP2(two)), one + 4 * u, -pu));
  assert(limbs(nextafter(odd, MP2(L(0))), one + 2 * u, pu));
  assert(same_limbs(nextafter(even, MP2(two)), nextafter(odd, MP2(two))));
  assert(same_limbs(nextafter(even, MP2(L(0))), nextafter(odd, MP2(L(0)))));
  assert(same_limbs(nextafter(odd, even), even));
  assert(same_limbs(nextafter(even, odd), even));
}

// ---- loose pairs of fpmp2_accuracy::low ----------------------------------------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_loose()
{
  const L dm  = cuda::std::numeric_limits<L>::denorm_min();
  const L one = L(1);
  const L two = L(2);
  const L t   = cuda::std::ldexp(one, -70);

  // The value is read from the renormalized pair, and the result is normalized.
  assert(limbs(nextafter(MP2(L(0), one), MP2(two)), one, dm));
  assert(limbs(nextafter(MP2(one, L(0.5)), MP2(two)), L(1.5), dm));
  assert(limbs(nextafter(MP2(two, L(-0.5)), MP2(L(0))), L(1.5), -dm));
  assert(same_limbs(nextafter(MP2(one, cuda::std::numeric_limits<L>::infinity()), MP2(L(0))),
                    cuda::std::numeric_limits<MP2>::max()));
  // A loose y, equal to x and next to it.
  assert(limbs(nextafter(MP2(one, t), MP2(t, one)), one, t));
  assert(limbs(nextafter(MP2(one), MP2(t, one)), one, dm));

  // The largest finite limb in either place of a loose pair, beside a limb that leaves the sum
  // finite: max - 1.5 ulp(max) is the midpoint below the even limb max - ulp(max). The largest limb
  // is read through a volatile, so that the pairs are renormalized when the test runs: on constants
  // nvcc 13.5 rounds that tie to the odd limb for some targets, where the device returns the even one.
  volatile L vmx = (cuda::std::numeric_limits<L>::max)();
  const L mx     = vmx;
  const L inf    = cuda::std::numeric_limits<L>::infinity();
  const L ulp =
    cuda::std::ldexp(one, cuda::std::numeric_limits<L>::max_exponent - cuda::std::numeric_limits<L>::digits);
  const L half = ulp / 2;
  const L ph   = half * (one - cuda::std::numeric_limits<L>::epsilon() / 2); // the limb before half
  const MP2 mid(mx - ulp, -half);
  const MP2 forms[2] = {MP2(mx, L(-1.5) * ulp), MP2(L(-1.5) * ulp, mx)};
  for (const MP2& x : forms)
  {
    const MP2 neg(-x.hi(), -x.lo());
    assert(limbs(nextafter(x, MP2(L(0))), mx - 2 * ulp, ph));
    assert(limbs(nextafter(x, MP2(inf)), mx - ulp, -ph));
    assert(limbs(nextafter(neg, MP2(L(0))), -(mx - 2 * ulp), -ph));
    assert(limbs(nextafter(neg, MP2(-inf)), -(mx - ulp), ph));
    assert(same_limbs(nextafter(mid, x), mid));
    assert(limbs(nextafter(MP2(mx - ulp, -ph), x), mx - ulp, -half));
  }
}

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_all()
{
  test_steps<MP2, L>();
  test_midpoints<MP2, L>();
  test_small<MP2, L>();
  test_ends<MP2, L>();
  test_two_forms<MP2, L>();
}

int main(int, char**)
{
  test_all<cuda::fp32mp2, float>();
  test_all<cuda::fp32mp2_low, float>();
  test_all<cuda::fp32mp2_high, float>();
  test_all<cuda::fp64mp2, double>();
  test_all<cuda::fp64mp2_low, double>();
  test_all<cuda::fp64mp2_high, double>();
  test_loose<cuda::fp32mp2_low, float>();
  test_loose<cuda::fp64mp2_low, double>();
  return 0;
}
