// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: enable-tile
// UNSUPPORTED: force-tile
// error: device math intrinsics are unsupported in tile code

//===----------------------------------------------------------------------===//
//
//  Unit test: fp64mp2 sinpi, cospi and sincospi. Each limb of x is split into
//  its nearest integer and its fraction, so the result is exact at integers and
//  half-integers at every magnitude, including those whose parity or fraction
//  is held by the low limb, and the host and the device agree. Each result must
//  lie within 4u^2 (u = 2^-53) of a binary128 reference held as a double pair
//  (over 2^18 random arguments from 2^-1070 to 2^1022 the largest error is
//  3.6u^2), and sincospi must return the values of sinpi and cospi.
//
//===----------------------------------------------------------------------===//

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>

#include "test_macros.h"

struct pi_case
{
  double x_hi;
  double x_lo;
  double sin_hi;
  double sin_lo;
  double cos_hi;
  double cos_lo;
};

// Relative error of r in units of u^2 = 2^-106.
template <class MP2>
TEST_HOST_DEVICE_FUNC double rel_err_u2(MP2 r, double ref_hi, double ref_lo)
{
  const double d = ((static_cast<double>(r.hi()) - ref_hi) + static_cast<double>(r.lo())) - ref_lo;
  return cuda::std::fabs(d) / cuda::std::fabs(ref_hi) * 0x1p106;
}

template <class MP2>
TEST_HOST_DEVICE_FUNC bool same_value(MP2 a, MP2 b)
{
  return a.hi() == b.hi() && a.lo() == b.lo();
}

template <class MP2>
TEST_HOST_DEVICE_FUNC bool is_pos_zero(MP2 a)
{
  return a.hi() == 0.0 && !cuda::std::signbit(static_cast<double>(a.hi())) && a.lo() == 0.0;
}

template <class MP2>
TEST_HOST_DEVICE_FUNC bool is_neg_zero(MP2 a)
{
  return a.hi() == 0.0 && cuda::std::signbit(static_cast<double>(a.hi())) && a.lo() == 0.0;
}

template <class MP2>
TEST_HOST_DEVICE_FUNC bool is_value(MP2 a, double v)
{
  return a.hi() == v && a.lo() == 0.0;
}

template <class MP2>
TEST_HOST_DEVICE_FUNC void check_consistent(MP2 x)
{
  MP2 s, c;
  cuda::sincospi(x, &s, &c);
  assert(same_value(s, cuda::sinpi(x)));
  assert(same_value(c, cuda::cospi(x)));
}

template <class MP2>
TEST_HOST_DEVICE_FUNC void test_accuracy()
{
  // binary128 (libquadmath), each limb reduced mod 2 exactly: x, sinpi(x) and cospi(x).
  pi_case cases[] = {
    {0x1.4p-20, 0x1.2p-75, 0x1.f6a7a2954e7ap-19, -0x1.245f3ad0ccd31p-73, 0x1.fffffffff0943p-1, -0x1.df6724b1228b5p-55},
    {0x1.999999999999ap-4,
     -0x1.6p-58,
     0x1.3c6ef372fe95p-2,
     -0x1.c9ffd96f2d644p-56,
     0x1.e6f0e134454ffp-1,
     0x1.7290780285d87p-55},
    {-0x1.fp-3, 0x1.8p-57, -0x1.610b7551d2cdfp-1, 0x1.6cfb1d3518201p-55, 0x1.72d0837efff96p-1, 0x1.dd44d62b32bd3p-55},
    {0x1.2p-1, 0x1.cp-55, 0x1.f6297cff75cbp-1, -0x1.9e0b99c07dbefp-57, -0x1.8f8b83c69a61p-3, -0x1.aaf74a0eb312cp-59},
    {-0x1.d5p+0, -0x1.4p-53, 0x1.01cfc874c3eb3p-1, 0x1.d3709ee145252p-55, 0x1.ba5aa673590d4p-1, 0x1.677df8e2e2438p-55},
    // next to an integer and a half-integer, the fraction only in the low limb
    {0x1p+0, 0x1p-60, -0x1.921fb54442d18p-59, -0x1.1a62633145c07p-113, -0x1p+0, 0.0},
    {-0x1.8p+1, -0x1.8p-70, 0x1.2d97c7f3321d2p-68, 0x1.a79394c9e8a0ap-123, -0x1p+0, 0.0},
    {0x1p-1, 0x1p-58, 0x1p+0, -0x1p-113, -0x1.921fb54442d18p-57, -0x1.1a62633145c07p-111},
    {0x1.e848p+19, 0x1.9p-40, 0x1.3a28c59d5433bp-38, -0x1.1b191de758264p-95, 0x1p+0, -0x1.81880b445p-77},
    {0x1.6a09e667f3bcdp+40,
     -0x1.2p-15,
     -0x1.77f5116d88fc1p-1,
     0x1.9f3d5b0340e7cp-55,
     0x1.5b902787d58c7p-1,
     0x1.47a75728b2327p-55},
    // the fraction of x in the low limb: 2^52 + 1/4, 2^60 + 2.75, -2^70 + 37.03...
    {0x1p+52, 0x1p-2, 0x1.6a09e667f3bcdp-1, -0x1.bdd3413b26456p-55, 0x1.6a09e667f3bcdp-1, -0x1.bdd3413b26456p-55},
    {0x1p+60, 0x1.6p+1, 0x1.6a09e667f3bcdp-1, -0x1.bdd3413b26456p-55, -0x1.6a09e667f3bcdp-1, 0x1.bdd3413b26456p-55},
    {-0x1p+70, 0x1.2848p+5, -0x1.c3785c79ec2d5p-4, 0x1.4f39df133fb21p-61, -0x1.fce15fd6da67bp-1, 0x1.5dd6f830d4c09p-56},
    // below 2^-500: pi * x on a scaled argument
    {0x1.8p-700, 0x1.4p-756, 0x1.2d97c7f3321d2p-698, 0x1.129ebeb79ec11p-752, 0x1p+0, 0.0},
  };
  for (pi_case c : cases)
  {
    const MP2 x(c.x_hi, c.x_lo);
    assert(rel_err_u2(cuda::sinpi(x), c.sin_hi, c.sin_lo) <= 4.0);
    assert(rel_err_u2(cuda::cospi(x), c.cos_hi, c.cos_lo) <= 4.0);
    check_consistent(x);
  }
}

// sinpi of an integer is a zero with the sign of x, cospi of one is (-1)^n, and at a
// half-integer sinpi is (-1)^n and cospi is +0 (IEEE 754-2019, 9.2), at every magnitude.
template <class MP2>
TEST_HOST_DEVICE_FUNC void test_exact()
{
  using nl            = cuda::std::numeric_limits<double>;
  const double ints[] = {1.0, 2.0, 3.0, 1.0e6, 0x1p52 + 1.0, 0x1p53, 1.0e17, 1.0e300, nl::max()};
  for (double n : ints)
  {
    const bool odd = n == 1.0 || n == 3.0 || n == 0x1p52 + 1.0;
    assert(is_pos_zero(cuda::sinpi(MP2(n))) && is_neg_zero(cuda::sinpi(MP2(-n))));
    assert(is_value(cuda::cospi(MP2(n)), odd ? -1.0 : 1.0) && is_value(cuda::cospi(MP2(-n)), odd ? -1.0 : 1.0));
    check_consistent(MP2(n));
    check_consistent(MP2(-n));
  }
  assert(is_pos_zero(cuda::sinpi(MP2(0.0))) && is_neg_zero(cuda::sinpi(MP2(-0.0))));
  assert(is_value(cuda::cospi(MP2(0.0)), 1.0) && is_value(cuda::cospi(MP2(-0.0)), 1.0));

  const double halves[] = {0.5, 1.5, 2.5, 1.0e6 + 0.5, 0x1p51 + 0.5};
  for (double h : halves)
  {
    const double s = (h == 1.5) ? -1.0 : 1.0; // floor(h) is odd only for 1.5
    assert(is_value(cuda::sinpi(MP2(h)), s) && is_value(cuda::sinpi(MP2(-h)), -s));
    assert(is_pos_zero(cuda::cospi(MP2(h))) && is_pos_zero(cuda::cospi(MP2(-h))));
    check_consistent(MP2(h));
  }

  // The parity or the fraction of x held by the low limb.
  assert(is_pos_zero(cuda::sinpi(MP2(0x1p53, 1.0))) && is_value(cuda::cospi(MP2(0x1p53, 1.0)), -1.0));
  assert(is_pos_zero(cuda::sinpi(MP2(0x1p53, -1.0))) && is_value(cuda::cospi(MP2(0x1p53, -1.0)), -1.0));
  assert(is_neg_zero(cuda::sinpi(MP2(-0x1p53, 1.0))) && is_value(cuda::cospi(MP2(-0x1p53, 1.0)), -1.0));
  assert(is_value(cuda::cospi(MP2(0x1p60, 3.0)), -1.0) && is_value(cuda::cospi(MP2(0x1p60, 2.0)), 1.0));
  assert(is_value(cuda::sinpi(MP2(0x1p52, 0.5)), 1.0) && is_pos_zero(cuda::cospi(MP2(0x1p52, 0.5))));
  assert(is_value(cuda::sinpi(MP2(0x1p60, 2.5)), 1.0) && is_pos_zero(cuda::cospi(MP2(0x1p60, 2.5))));
  assert(is_value(cuda::sinpi(MP2(0x1p60, -0.5)), -1.0) && is_pos_zero(cuda::cospi(MP2(0x1p60, -0.5))));
  check_consistent(MP2(0x1p53, 1.0));
  check_consistent(MP2(0x1p60, -0.5));
}

template <class MP2>
TEST_HOST_DEVICE_FUNC void test_non_finite()
{
  using nl         = cuda::std::numeric_limits<double>;
  const double v[] = {nl::infinity(), -nl::infinity(), nl::quiet_NaN()};
  for (double x : v)
  {
    assert(cuda::std::isnan(static_cast<double>(cuda::sinpi(MP2(x)).hi())));
    assert(cuda::std::isnan(static_cast<double>(cuda::cospi(MP2(x)).hi())));
    MP2 s, c;
    cuda::sincospi(MP2(x), &s, &c);
    assert(cuda::std::isnan(static_cast<double>(s.hi())) && cuda::std::isnan(static_cast<double>(c.hi())));
  }
}

template <class MP2>
TEST_HOST_DEVICE_FUNC void test()
{
  test_accuracy<MP2>();
  test_exact<MP2>();
  test_non_finite<MP2>();
}

int main(int, char**)
{
  test<cuda::fp64mp2>();
  test<cuda::fp64mp2_low>();
  test<cuda::fp64mp2_high>();
  return 0;
}
