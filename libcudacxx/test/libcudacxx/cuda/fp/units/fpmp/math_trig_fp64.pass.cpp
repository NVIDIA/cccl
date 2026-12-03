// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: enable-tile
// UNSUPPORTED: force-tile
// error: device math intrinsics are unsupported in tile code

//===----------------------------------------------------------------------===//
//
//  Unit test: fp64mp2 sin, cos, tan and sincos across the argument reduction
//  (no reduction below pi/4, Cody-Waite up to 2^20, Payne-Hanek above, up to the
//  largest double), at arguments next to a multiple of pi/2 (where the reduced
//  argument is down to 2^-110 |x|), and the IEEE special values. Each result must
//  lie within 4u^2 (tan 8u^2; u = 2^-53) of a reference computed with exact
//  rational arithmetic and 3000 bits of pi, held as a double pair. The cases are
//  chosen by hand, one or more for each path; the largest error over random
//  arguments, 2.8u^2 (tan 6.9u^2), is measured outside this test. One kernel
//  serves every accuracy level of fp64mp2. sin and cos must return the values
//  sincos returns.
//
//===----------------------------------------------------------------------===//

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>

#include "test_macros.h"

struct trig_case
{
  double x_hi;
  double x_lo;
  double sin_hi;
  double sin_lo;
  double cos_hi;
  double cos_lo;
  double tan_hi;
  double tan_lo;
};

// Relative error of r in units of u^2 = 2^-106. The differences of the high and of the low
// limbs are exact, and so is their sum when the two cancel to the error.
template <class MP2>
TEST_HOST_DEVICE_FUNC double rel_err_u2(MP2 r, double ref_hi, double ref_lo)
{
  double d = (r.hi() - ref_hi) + (r.lo() - ref_lo);
  return cuda::std::fabs(d) / cuda::std::fabs(ref_hi) * 0x1p106;
}

template <class MP2>
TEST_HOST_DEVICE_FUNC bool same_value(MP2 a, MP2 b)
{
  return a.hi() == b.hi() && a.lo() == b.lo();
}

template <class MP2>
TEST_HOST_DEVICE_FUNC void test_accuracy()
{
  // x, sin(x), cos(x), tan(x): rounded from rational arithmetic with 3000 bits of pi.
  trig_case cases[] = {
    {0x1.4p-20,
     0x1.2p-74,
     0x1.3fffffffffacbp-20,
     -0x1.aaaaaa9dac5d5p-77,
     0x1.fffffffffe7p-1,
     0x1.a050aaaaaa951p-84,
     0x1.4000000000a6bp-20,
     -0x1.aaaaa9da47455p-77},
    {0x1.921fb54442d17p-1,
     0x1.8p-56,
     0x1.6a09e667f3bccp-1,
     -0x1.a3a0bb285d9dcp-56,
     0x1.6a09e667f3bcdp-1,
     0x1.5629db1de2441p-55,
     0x1.ffffffffffffep-1,
     -0x1.69898cc517012p-56},
    {-0x1.8p-1,
     -0x1.4p-55,
     -0x1.5cffc16bf8f0ep-1,
     0x1.7f10d531f73c3p-55,
     0x1.769fec655211fp-1,
     -0x1.3abf3021ad39ap-55,
     -0x1.dcfa36110eeecp-1,
     -0x1.d8c438accc561p-55},
    {0x1.921fb54442d19p-1,
     -0x1.4p-55,
     0x1.6a09e667f3bcdp-1,
     -0x1.276554b8a730fp-56,
     0x1.6a09e667f3bccp-1,
     0x1.180c27e6070dcp-55,
     0x1p+0,
     0x1.a59d9cceba3f9p-54},
    {0x1.8p+0,
     0x1p-54,
     0x1.feb7a9b2c6d8bp-1,
     -0x1.883fd5a705438p-57,
     0x1.21bd54fc5f9a3p-4,
     0x1.1a0e45d4e6226p-58,
     0x1.c33ed50b8877ep+3,
     -0x1.9b56ea7baf2ecp-51},
    {-0x1.3333333333333p+1,
     -0x1.9999999999999p-55,
     -0x1.59d64f5c3d19bp-1,
     -0x1.5d593200f73d3p-58,
     -0x1.798bab490d185p-1,
     -0x1.f4191aa4a493ap-56,
     0x1.d4ffd331a1c6bp-1,
     0x1.1f038b8f95b1cp-57},
    {0x1.fp+3,
     0x1.8p-52,
     0x1.a6d86c54e1e7fp-3,
     -0x1.b354aea88e416p-59,
     -0x1.f4f7da2eee1c5p-1,
     -0x1.de35a613d1e6p-55,
     -0x1.b02829c6ac394p-3,
     -0x1.223b9e9b82569p-60},
    {0x1.1c8f5c28f5c29p+19,
     0x1.8p-36,
     0x1.89700538810b5p-1,
     0x1.cb30ea63665cfp-55,
     0x1.47a4f9345659dp-1,
     0x1.eea7c20d6b4f1p-55,
     0x1.33680f1e57bd4p+0,
     -0x1.7d1c2b8347f1p-54},
    {0x1.fffffffffffffp+19,
     0x1.2p-35,
     0x1.526ccb2e6d131p-2,
     -0x1.de6c84528fe5ap-58,
     0x1.e33ada933afa7p-1,
     -0x1.2fe54b4970167p-55,
     0x1.6692e575f4e75p-2,
     -0x1.7604a25fe9b7p-56},
    {0x1p+20,
     0.0,
     0x1.526ccb2fc8656p-2,
     -0x1.312bfebafe1dfp-56,
     0x1.e33ada92fe2aep-1,
     -0x1.420bfaf737b2dp-57,
     0x1.6692e5779206fp-2,
     0x1.d2e6e7ad9a795p-56},
    {0x1.0000000000001p+20,
     -0x1p-33,
     0x1.526ccb31aba03p-2,
     0x1.7388f89657dbcp-56,
     0x1.e33ada92a98fbp-1,
     -0x1.038e9eea5638cp-55,
     0x1.6692e579d0ceep-2,
     -0x1.78b0777c17739p-57},
    {0x1.23456789abcdep+61,
     0x1.5p+7,
     -0x1.fcbaac381618dp-1,
     0x1.ba6e90e809affp-60,
     0x1.ce3ee6d93dd03p-4,
     -0x1.ffc9e028ab38ep-58,
     -0x1.19be4eb87e875p+3,
     -0x1.d294484a8754cp-51},
    {0x1.0f0cf064dd592p+73,
     0.0,
     -0x1.b453ab76bf397p-1,
     -0x1.f453790772648p-58,
     0x1.0be2cef01c8f4p-1,
     -0x1.b2d1bc8018c4fp-55,
     -0x1.a0f79c1b6b257p+0,
     -0x1.d27810f5737ddp-54},
    {-0x1.1p+500,
     0x1.2p+446,
     -0x1.c7aaa22ce24b4p-3,
     0x1.2cfdf4725d65ap-57,
     -0x1.f32a92fd6e0ccp-1,
     -0x1.688cd1174d231p-55,
     0x1.d361c05c3a168p-3,
     0x1.acfb1ffffde12p-57},
    {0x1.fffffffffffffp+1023,
     0x1p+969,
     0x1.db3753d45ef76p-2,
     -0x1.31199040086aap-56,
     0x1.c586d196125fcp-1,
     -0x1.173fb48c41ec1p-57,
     0x1.0c3e32abb207bp-1,
     0x1.499b7b4cec1dep-58},
    {0x1.921fb54442d18p+0,
     0x1.1a62633145c07p-54,
     0x1p+0,
     -0x1.e396a47941a45p-220,
     -0x1.f1976b7ed8fbcp-110,
     0x1.4cf98e804177dp-164,
     -0x1.0769b1bb38249p+109,
     0x1.ae96910fa0b1cp+54},
    {0x1.921fb54442d18p+1,
     0x1.1a62633145c07p-53,
     -0x1.f1976b7ed8fbcp-109,
     0x1.4cf98e804177dp-163,
     -0x1p+0,
     0x1.e396a47941a45p-218,
     0x1.f1976b7ed8fbcp-109,
     -0x1.4cf98e804177dp-163},
    {0x1.2d97c7f3321d2p+2,
     0x1.a79394c9e8a0ap-53,
     -0x1p+0,
     0x1.9d9f3d03d4fcap-215,
     -0x1.456737b06ea1ap-107,
     0x1.83226a8fe7731p-161,
     0x1.92cc7af68a6d4p+106,
     -0x1.65f19a2e6ab7ep+52},
    {0x1.5fdbbe9bba775p+3,
     0x1.ee2c2d963a10cp-52,
     -0x1p+0,
     0x1.6ecb39db51296p-219,
     -0x1.326e07c4088efp-109,
     -0x1.1ad2e581ca46dp-164,
     0x1.abbd33a40d55cp+108,
     -0x1.501b7d7c23749p+52},
    {0x1.16d0fc2ed4544p+9,
     0x1.53cb37c6a9dcfp-45,
     -0x1p+0,
     0x1.b40e6be3d2b0dp-200,
     0x1.d8813e8439b94p-100,
     0x1.40907bd9094dbp-154,
     -0x1.1565f0c0ee4c4p+99,
     -0x1.2c92bb618a715p+44},
    {0x1.7f7f10a07f45ep+20,
     0x1.0c9fb1535c027p-34,
     -0x1p+0,
     0x1.95d3db5376aefp-177,
     -0x1.425295bce5cc7p-88,
     -0x1.77ffed5913277p-144,
     0x1.96a603f351be1p+87,
     -0x1.422846fe81dd9p+33},
    {0x1.921fb5444463ap+40,
     0x1.07b373e5a6dadp-14,
     0x1p+0,
     -0x1.9349792410938p-144,
     0x1.c6676906544abp-72,
     0x1.c86761054b134p-126,
     0x1.2072bd2e10784p+71,
     -0x1.977b9d43d98c4p+17},
    {0x1.921fb54442d18p+80,
     0x1.1a6265f0fd3dap+26,
     -0x1p+0,
     0x1.e64cabf9f9d8fp-57,
     -0x1.60d5cf0e75eeap-28,
     -0x1.c5d542f5708bbp-82,
     0x1.737b72c881134p+27,
     -0x1.5f09b01427b72p-30},
    {0x1.921fb54442d18p+200,
     0x1.1a62633145c07p+146,
     0x1.e7609a4728e35p-1,
     0x1.08b6c591f5f78p-55,
     -0x1.39bc0015859efp-2,
     0x1.78acfc8db0f53p-61,
     -0x1.8db04bcd56bdbp+1,
     0x1.93feee1dc21cep-55},
    {0x1.921fb54442d18p+600,
     0x1.1a62633145c07p+546,
     0x1.5efb1ab5e2694p-1,
     -0x1.657ecfb08e089p-55,
     0x1.74c4c28eb81afp-1,
     0x1.d7828879f86bbp-57,
     0x1.e2130e1480d2ap-1,
     -0x1.da5cf24d94bbdp-56},
    {0x1.921fb54442d18p+1000,
     0x1.1a62633145c07p+946,
     -0x1.910ec539a2db3p-1,
     0x1.be7b1eff0b932p-59,
     0x1.3e457e8e698c4p-1,
     -0x1.a454bc0abebeep-55,
     -0x1.4296b3a0ad85p+0,
     0x1.430acbf9ed1c6p-54},
    {-0x1.921fb54442d18p+2,
     -0x1.1a62633145c07p-52,
     -0x1.f1976b7ed8fbcp-108,
     0x1.4cf98e804177dp-162,
     0x1p+0,
     -0x1.e396a47941a45p-216,
     -0x1.f1976b7ed8fbcp-108,
     0x1.4cf98e804177dp-162},
    {-0x1.921f69de50d4bp+20,
     -0x1.f8902e3ed3273p-34,
     -0x1p+0,
     0x1.e9901f9846fdep-182,
     0x1.f4a7e39b16582p-91,
     -0x1.0e735fdd12807p-145,
     -0x1.05ccf50278ed8p+90,
     0x1.507b5489cfe7cp+34},
    {-0x1.921fb54442d18p+70,
     -0x1.1a6a3dcfd015cp+16,
     -0x1p+0,
     0x1.dab5cee724c4ep-78,
     -0x1.ed00ade78c912p-39,
     -0x1.f0e0271361c12p-94,
     0x1.09dd5ca27f91dp+38,
     0x1.58113fa8dfb6ap-19},
    {0x1.921fb54a8b506p+30,
     -0x1.a15acb4a50b6p-24,
     0x1p+0,
     -0x1.ac4c086887299p-157,
     -0x1.4b201a71a7d66p-78,
     0x1.738824b15d578p-132,
     -0x1.8bd683b5c2aabp+77,
     0x1.ddae0a619a879p+19},
  };
  for (trig_case c : cases)
  {
    MP2 x(c.x_hi, c.x_lo);
    MP2 s  = cuda::sin(x);
    MP2 co = cuda::cos(x);
    assert(rel_err_u2(s, c.sin_hi, c.sin_lo) <= 4.0);
    assert(rel_err_u2(co, c.cos_hi, c.cos_lo) <= 4.0);
    assert(rel_err_u2(cuda::tan(x), c.tan_hi, c.tan_lo) <= 8.0);
    MP2 s2, co2;
    cuda::sincos(x, &s2, &co2);
    assert(same_value(s, s2));
    assert(same_value(co, co2));
  }
}

template <class MP2>
TEST_HOST_DEVICE_FUNC void test_zero(double zero)
{
  MP2 x(zero, 0.0);
  MP2 s = cuda::sin(x);
  MP2 t = cuda::tan(x);
  MP2 s2, co2;
  cuda::sincos(x, &s2, &co2);
  // sin and tan return the zero they are given, sign included.
  assert(s.hi() == 0.0 && cuda::std::signbit(s.hi()) == cuda::std::signbit(zero));
  assert(t.hi() == 0.0 && cuda::std::signbit(t.hi()) == cuda::std::signbit(zero));
  assert(s2.hi() == 0.0 && cuda::std::signbit(s2.hi()) == cuda::std::signbit(zero));
  assert(s.lo() == 0.0 && t.lo() == 0.0 && s2.lo() == 0.0);
  assert(same_value(cuda::cos(x), MP2(1.0, 0.0)));
  assert(same_value(co2, MP2(1.0, 0.0)));
}

// x^2 is below the smallest subnormal: sin(x) and tan(x) are x and cos(x) is 1, with a zero low limb.
template <class MP2>
TEST_HOST_DEVICE_FUNC void test_tiny(double tiny)
{
  MP2 x(tiny, 0.0);
  MP2 s2, co2;
  cuda::sincos(x, &s2, &co2);
  assert(same_value(cuda::sin(x), x));
  assert(same_value(cuda::tan(x), x));
  assert(same_value(s2, x));
  assert(same_value(cuda::cos(x), MP2(1.0, 0.0)));
  assert(same_value(co2, MP2(1.0, 0.0)));
}

template <class MP2>
TEST_HOST_DEVICE_FUNC void test_non_finite(double v)
{
  MP2 x(v, 0.0);
  MP2 s2, co2;
  cuda::sincos(x, &s2, &co2);
  assert(cuda::std::isnan(cuda::sin(x).hi()) && cuda::std::isnan(cuda::sin(x).lo()));
  assert(cuda::std::isnan(cuda::cos(x).hi()) && cuda::std::isnan(cuda::cos(x).lo()));
  assert(cuda::std::isnan(cuda::tan(x).hi()) && cuda::std::isnan(cuda::tan(x).lo()));
  assert(cuda::std::isnan(s2.hi()) && cuda::std::isnan(co2.hi()));
}

// A low limb that is not finite under a finite high limb: NaN on each path of the reduction.
template <class MP2>
TEST_HOST_DEVICE_FUNC void test_non_finite_low(double hi, double lo)
{
  MP2 x(hi, lo);
  MP2 s2, co2;
  cuda::sincos(x, &s2, &co2);
  assert(cuda::std::isnan(cuda::sin(x).hi()));
  assert(cuda::std::isnan(cuda::cos(x).hi()));
  assert(cuda::std::isnan(cuda::tan(x).hi()));
  assert(cuda::std::isnan(s2.hi()) && cuda::std::isnan(co2.hi()));
}

template <class MP2>
TEST_HOST_DEVICE_FUNC void test_special()
{
  test_zero<MP2>(0.0);
  test_zero<MP2>(-0.0);

  double denorm_min = cuda::std::numeric_limits<double>::denorm_min();
  double min        = (cuda::std::numeric_limits<double>::min)();
  double tiny[]     = {denorm_min, -denorm_min, 0x0.fffffffffffffp-1022, min, -min, 0x1p-600, -0x1.8p-570};
  for (double v : tiny)
  {
    test_tiny<MP2>(v);
  }

  double inf = cuda::std::numeric_limits<double>::infinity();
  test_non_finite<MP2>(inf);
  test_non_finite<MP2>(-inf);
  test_non_finite<MP2>(cuda::std::numeric_limits<double>::quiet_NaN());

  double nan    = cuda::std::numeric_limits<double>::quiet_NaN();
  double high[] = {0.5, -100.0, 1.0e10, -1.0e300};
  for (double v : high)
  {
    test_non_finite_low<MP2>(v, nan);
    test_non_finite_low<MP2>(v, inf);
    test_non_finite_low<MP2>(v, -inf);
  }
}

template <class MP2>
TEST_HOST_DEVICE_FUNC void test()
{
  test_accuracy<MP2>();
  test_special<MP2>();
}

int main(int, char**)
{
  test<cuda::fp64mp2>();
  test<cuda::fp64mp2_low>();
  test<cuda::fp64mp2_high>();
  return 0;
}
