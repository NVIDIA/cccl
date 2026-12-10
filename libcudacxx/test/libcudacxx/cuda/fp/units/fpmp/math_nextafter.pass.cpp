// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: enable-tile
// UNSUPPORTED: force-tile
// error: device math intrinsics are unsupported in tile code

//===----------------------------------------------------------------------===//
//
//  Unit test: fpmp2 nextafter, exact on the limbs.
//
//  The result is the neighbor of x toward y in the format numeric_limits<fpmp2>
//  describes: 2p significand digits (p = 24 for fp32mp2, 53 for fp64mp2), so a
//  step of epsilon() at 1 and of denorm_min() below min(). Checked limb for limb
//  at the three accuracy levels of both types: the steps on either side of a
//  power of two, pairs between grid points (a sparse pair, 2p + 1 digits), a y
//  between x and its neighbor, the range below min(), zero, the largest finite
//  value and the infinities, NaN, the two pairs of one value, and loose pairs at
//  fpmp2_accuracy::low.
//
//===----------------------------------------------------------------------===//

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "test_macros.h"

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC bool limbs(MP2 r, L hi, L lo)
{
  return r.hi() == hi && r.lo() == lo;
}

template <class MP2>
TEST_HOST_DEVICE_FUNC bool same_limbs(MP2 a, MP2 b)
{
  return a.hi() == b.hi() && a.lo() == b.lo();
}

// --use_fast_math flushes subnormal float limbs on the device; the fp64mp2 limbs keep them.
template <class L>
TEST_HOST_DEVICE_FUNC constexpr bool has_subnormal_limbs()
{
  return cuda::std::is_same_v<L, double> || !TEST_HAS_CUDA_FAST_MATH;
}

// ---- the grid around 1 and 2 -------------------------------------------------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_steps()
{
  const L eps = cuda::std::numeric_limits<MP2>::epsilon().hi(); // 2^(1-2p)
  const L one = L(1);
  const L two = L(2);

  // One step of epsilon away from zero, half of it toward zero from a power of two.
  assert(limbs(nextafter(MP2(one), MP2(two)), one, eps));
  assert(limbs(nextafter(MP2(one), MP2(L(0))), one, -eps / 2));
  assert(limbs(nextafter(MP2(-one), MP2(-two)), -one, -eps));
  assert(limbs(nextafter(MP2(-one), MP2(L(0))), -one, eps / 2));

  // Across a power of two: the binade below 2 has the step of 1.
  assert(limbs(nextafter(MP2(two, -eps), MP2(L(3))), two, L(0)));
  assert(limbs(nextafter(MP2(two), MP2(one)), two, -eps));
  assert(limbs(nextafter(MP2(two), MP2(L(3))), two, 2 * eps));
  assert(limbs(nextafter(MP2(one, -eps / 2), MP2(two)), one, L(0)));

  // A step that is a subnormal number on its own, taken on a normal low limb: the step is made
  // on the bits of the limb, so --use_fast_math does not lose it on the device. The expected
  // limbs are products of normal numbers for the same reason.
  const int p   = cuda::std::numeric_limits<L>::digits;
  const int k   = cuda::std::numeric_limits<L>::min_exponent + p + 11;
  const L big   = cuda::std::ldexp(one, k);
  const L tail  = cuda::std::ldexp(one, k - p - 6);
  const L ratio = cuda::std::ldexp(one, 7 - p); // the step 2^(k-2p+1) over the tail
  assert(limbs(nextafter(MP2(big, tail), MP2(one)), big, tail * (one + ratio)));
  assert(limbs(nextafter(MP2(big, tail * (one + ratio)), MP2(L(0))), big, tail));
  assert(limbs(nextafter(MP2(L(1.5) * big, -tail), MP2(one)), L(1.5) * big, -tail * (one - ratio)));

  // Toward zero across a power of two in the low limb.
  assert(limbs(nextafter(MP2(one, 1024 * eps), MP2(L(0))), one, 1023 * eps));
  assert(limbs(nextafter(MP2(L(1.5), -1023 * eps), MP2(L(0))), L(1.5), -1024 * eps));

  // Each step is undone by the step back.
  const MP2 x(L(1.5), L(3) * eps);
  assert(same_limbs(nextafter(nextafter(x, MP2(two)), MP2(one)), x));
  assert(same_limbs(nextafter(nextafter(x, MP2(one)), MP2(two)), x));
}

// ---- pairs between grid points, and a y between x and its neighbor ----------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_off_grid()
{
  const L eps = cuda::std::numeric_limits<MP2>::epsilon().hi();
  const L one = L(1);
  const L two = L(2);

  // A sparse pair moves to the grid point on either side.
  const MP2 sparse(one, cuda::std::ldexp(eps, -20));
  assert(limbs(nextafter(sparse, MP2(two)), one, eps));
  assert(limbs(nextafter(sparse, MP2(L(0))), one, L(0)));

  // 2p + 1 digits: 1 + ulp(1) - eps/2 lies half a step off the grid.
  const L hi = one + 2 * cuda::std::ldexp(eps, cuda::std::numeric_limits<L>::digits - 1); // 1 + 2^(1-p)
  const MP2 wide(hi, -eps / 2);
  assert(limbs(nextafter(wide, MP2(two)), hi, L(0)));
  assert(limbs(nextafter(wide, MP2(one)), hi, -eps));

  // A y between x and the grid point is the result, so a loop toward y ends on it.
  const MP2 y(one, L(3) * eps + eps / 1024);
  assert(same_limbs(nextafter(MP2(one), MP2(one, eps / 4)), MP2(one, eps / 4)));
  assert(same_limbs(nextafter(MP2(one, eps), MP2(one, eps / 4)), MP2(one, eps / 4)));
  MP2 r(one);
  int steps = 0;
  while (!same_limbs(r, y) && steps < 10)
  {
    r = nextafter(r, y);
    ++steps;
  }
  assert(steps == 4);
}

// ---- zero, and the range below min() -------------------------------------------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_small()
{
  using nl     = cuda::std::numeric_limits<MP2>;
  const L zero = L(0);
  const L one  = L(1);

  // nextafter(x, y) is y where they are equal, so the sign of a zero y is the result's.
  assert(limbs(nextafter(MP2(zero), MP2(-zero)), -zero, zero));
  assert(cuda::std::signbit(nextafter(MP2(zero), MP2(-zero)).hi()));
  assert(!cuda::std::signbit(nextafter(MP2(-zero), MP2(zero)).hi()));

  if (has_subnormal_limbs<L>())
  {
    const L dm = cuda::std::numeric_limits<L>::denorm_min();
    assert(same_limbs(nextafter(MP2(zero), MP2(one)), nl::denorm_min()));
    assert(limbs(nextafter(MP2(-zero), MP2(one)), dm, zero));
    assert(limbs(nextafter(MP2(zero), MP2(-one)), -dm, zero));

    // A zero result keeps the sign of x.
    const MP2 up = nextafter(MP2(-dm), MP2(one));
    assert(up.hi() == zero && cuda::std::signbit(up.hi()));
    const MP2 down = nextafter(MP2(dm), MP2(-one));
    assert(down.hi() == zero && !cuda::std::signbit(down.hi()));

    // Below min() the step is denorm_min, with the low limb subnormal; above it, 2^(e-2p+1).
    const L min_hi = nl::min().hi();
    assert(limbs(nextafter(nl::min(), MP2(zero)), min_hi, -dm));
    assert(limbs(nextafter(nl::min(), MP2(one)), min_hi, dm));
    const L mid = cuda::std::ldexp(one, cuda::std::numeric_limits<L>::min_exponent);
    assert(limbs(nextafter(MP2(mid), MP2(one)), mid, dm));
    assert(limbs(nextafter(MP2(mid), MP2(zero)), mid - dm, zero));
    const L tiny = cuda::std::ldexp(one, cuda::std::numeric_limits<L>::min_exponent - 4);
    assert(limbs(nextafter(MP2(tiny), MP2(one)), tiny + dm, zero));
    const L above = 2 * min_hi;
    assert(limbs(nextafter(MP2(above), MP2(one)), above, 2 * dm));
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

  // max() lies half a step above the largest grid point G, which is its neighbor below.
  const L half_step = cuda::std::ldexp(L(1), nl::max_exponent - 1 - nl::digits); // 2^(emax-2p)
  const MP2 g(mx.hi(), mx.lo() - half_step);
  assert(same_limbs(nextafter(mx, MP2(zero)), g));
  assert(same_limbs(nextafter(g, MP2(inf)), mx));
  assert(limbs(nextafter(mx, MP2(inf)), inf, zero));
  assert(same_limbs(nextafter(MP2(inf), MP2(zero)), mx));
  assert(same_limbs(nextafter(MP2(-inf), MP2(zero)), lowest));
  assert(limbs(nextafter(lowest, MP2(-inf)), -inf, zero));
  assert(same_limbs(nextafter(lowest, MP2(zero)), MP2(-g.hi(), -g.lo())));
  assert(limbs(nextafter(MP2(inf), MP2(inf)), inf, zero));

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
  const L eps = cuda::std::numeric_limits<MP2>::epsilon().hi(); // 2^(1-2p)
  const L u   = cuda::std::ldexp(L(1), -cuda::std::numeric_limits<L>::digits); // half an ulp of 1
  const L one = L(1);
  const L two = L(2);

  // (1, -u) is the limb 1 - u, in the binade below 1: one step of eps/2 either way.
  const L below = one - u;
  const MP2 x(one, -u);
  assert(limbs(nextafter(x, MP2(L(0))), below, -eps / 2));
  assert(limbs(nextafter(x, MP2(two)), below, eps / 2));
  assert(limbs(nextafter(x, MP2(below)), below, L(0)));
  assert(limbs(nextafter(MP2(below), x), below, L(0)));
  assert(limbs(nextafter(MP2(below, -eps / 2), x), below, L(0)));

  // A tie: 1 + 3u is (1 + 2u, u) and (1 + 4u, -u), and rounds to the second.
  const MP2 odd(one + 2 * u, u);
  const MP2 even(one + 4 * u, -u);
  assert(limbs(nextafter(odd, MP2(two)), one + 4 * u, eps - u));
  assert(limbs(nextafter(odd, MP2(L(0))), one + 2 * u, u - eps));
  assert(same_limbs(nextafter(even, MP2(two)), nextafter(odd, MP2(two))));
  assert(same_limbs(nextafter(even, MP2(L(0))), nextafter(odd, MP2(L(0)))));
  assert(same_limbs(nextafter(odd, even), even));
  assert(same_limbs(nextafter(even, odd), even));
}

// ---- loose pairs of fpmp2_accuracy::low ----------------------------------------------

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_loose()
{
  const L eps = cuda::std::numeric_limits<MP2>::epsilon().hi();
  const L one = L(1);
  const L two = L(2);

  // The value is read from the renormalized pair, and the result is normalized.
  assert(limbs(nextafter(MP2(L(0), one), MP2(two)), one, eps));
  assert(limbs(nextafter(MP2(one, L(0.5)), MP2(two)), L(1.5), eps));
  assert(limbs(nextafter(MP2(two, L(-0.5)), MP2(L(0))), L(1.5), -eps));
  assert(same_limbs(nextafter(MP2(one, cuda::std::numeric_limits<L>::infinity()), MP2(L(0))),
                    cuda::std::numeric_limits<MP2>::max()));
  // A loose y between x and its neighbor.
  assert(same_limbs(nextafter(MP2(one), MP2(eps / 4, one)), MP2(one, eps / 4)));
}

template <class MP2, class L>
TEST_HOST_DEVICE_FUNC void test_all()
{
  test_steps<MP2, L>();
  test_off_grid<MP2, L>();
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
