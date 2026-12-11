// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: accuracy-explicit arithmetic free functions.
//
//  Tests the accuracy-explicit free functions add<m>, sub<m>, add_scaled<m>, mul<m>,
//  div<m>, fma<m>, mad<m> which override the arithmetic accuracy for a single operation
//  without changing the result type. Each must be bit-identical (tol == 0) to the
//  operator-based computation on the equivalently-tagged type, including
//  cross-accuracy calls; a large-cancellation case additionally checks that the
//  high-accuracy sum is at least as accurate as the low-accuracy one.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cmath>

#include "test_macros.h"

TEST_HOST_DEVICE_FUNC void run_test()
{
  // Near-cancelling pair for add/sub; normal-range values for mul/div/fma/mad.
  const double a = -2.7059461654979244e+033;
  const double b = +2.7059454398538426e+033;
  const double x = 1.234567890123456;
  const double y = 2.345678901234567;
  const double z = 0.567890123456789;

  cuda::fp32mp2 ad(a), bd(b), xd(x), yd(y), zd(z);
  cuda::fp32mp2_low af(a), bf(b), xf(x), yf(y), zf(z);
  cuda::fp32mp2_high aa(a), ba(b), xa(x), ya(y), za(z);

  // add<m> vs operator+ on the equivalently-tagged type.
  assert((double) cuda::add<cuda::fpmp2_accuracy::def>(ad, bd) == (double) (ad + bd));
  assert((double) cuda::add<cuda::fpmp2_accuracy::low>(ad, bd) == (double) (af + bf));
  assert((double) cuda::add<cuda::fpmp2_accuracy::high>(ad, bd) == (double) (aa + ba));

  // sub<m> vs operator-.
  assert((double) cuda::sub<cuda::fpmp2_accuracy::def>(ad, -bd) == (double) (ad - (-bd)));
  assert((double) cuda::sub<cuda::fpmp2_accuracy::low>(ad, -bd) == (double) (af - (-bf)));
  assert((double) cuda::sub<cuda::fpmp2_accuracy::high>(ad, -bd) == (double) (aa - (-ba)));

  // add_scaled<m> vs add_scaled() on the equivalently-tagged type, and vs operator+ and
  // operator- for the multipliers 1 and -1.
  assert((double) cuda::add_scaled<cuda::fpmp2_accuracy::def>(xd, yd, 2.0f) == (double) cuda::add_scaled(xd, yd, 2.0f));
  assert((double) cuda::add_scaled<cuda::fpmp2_accuracy::low>(xd, yd, 2.0f) == (double) cuda::add_scaled(xf, yf, 2.0f));
  assert((double) cuda::add_scaled<cuda::fpmp2_accuracy::high>(xd, yd, 2.0f)
         == (double) cuda::add_scaled(xa, ya, 2.0f));
  assert((double) cuda::add_scaled<cuda::fpmp2_accuracy::def>(ad, bd, 1.0f) == (double) (ad + bd));
  assert((double) cuda::add_scaled<cuda::fpmp2_accuracy::low>(ad, bd, 1.0f) == (double) (af + bf));
  assert((double) cuda::add_scaled<cuda::fpmp2_accuracy::high>(ad, bd, 1.0f) == (double) (aa + ba));
  assert((double) cuda::add_scaled<cuda::fpmp2_accuracy::high>(ad, -bd, -1.0f) == (double) (aa - (-ba)));

  // mul<m> vs operator*.
  assert((double) cuda::mul<cuda::fpmp2_accuracy::def>(xd, yd) == (double) (xd * yd));
  assert((double) cuda::mul<cuda::fpmp2_accuracy::low>(xd, yd) == (double) (xf * yf));
  // There is no dedicated accurate multiplication, so high resolves to the default path.
  assert((double) cuda::mul<cuda::fpmp2_accuracy::high>(xd, yd) == (double) (xd * yd));

  // div<m> vs operator/.
  assert((double) cuda::div<cuda::fpmp2_accuracy::def>(xd, yd) == (double) (xd / yd));
  assert((double) cuda::div<cuda::fpmp2_accuracy::low>(xd, yd) == (double) (xf / yf));
  assert((double) cuda::div<cuda::fpmp2_accuracy::high>(xd, yd) == (double) (xa / ya));

  // fma<m> vs fma().
  assert((double) cuda::fma<cuda::fpmp2_accuracy::def>(xd, yd, zd) == (double) fma(xd, yd, zd));
  assert((double) cuda::fma<cuda::fpmp2_accuracy::low>(xd, yd, zd) == (double) fma(xf, yf, zf));
  assert((double) cuda::fma<cuda::fpmp2_accuracy::high>(xd, yd, zd) == (double) fma(xa, ya, za));

  // mad<m> vs mad().
  assert((double) cuda::mad<cuda::fpmp2_accuracy::def>(xd, yd, zd) == (double) cuda::mad(xd, yd, zd));
  assert((double) cuda::mad<cuda::fpmp2_accuracy::low>(xd, yd, zd) == (double) cuda::mad(xf, yf, zf));
  assert((double) cuda::mad<cuda::fpmp2_accuracy::high>(xd, yd, zd) == (double) cuda::mad(xa, ya, za));

  // Cross-accuracy: op<m> on a differently-tagged operand.
  assert((double) cuda::sub<cuda::fpmp2_accuracy::high>(af, -bf) == (double) (aa - (-ba)));
  assert((double) cuda::add<cuda::fpmp2_accuracy::def>(af, bf) == (double) (ad + bd));
  assert((double) cuda::fma<cuda::fpmp2_accuracy::high>(xf, yf, zf) == (double) fma(xa, ya, za));
  assert((double) cuda::add_scaled<cuda::fpmp2_accuracy::high>(af, bf, 1.0f) == (double) (aa + ba));

  // Large cancellation: high accuracy must be at least as good as low.
  {
    cuda::fp32mp2_low ca(a), cb(b);
    const double exact = a + b;
    const double efast = ::cuda::std::fabs((double) cuda::add<cuda::fpmp2_accuracy::low>(ca, cb) - exact);
    const double eacc  = ::cuda::std::fabs((double) cuda::add<cuda::fpmp2_accuracy::high>(ca, cb) - exact);
    assert(eacc <= efast);
  }
}

TEST_HOST_DEVICE_FUNC void test()
{
  run_test();
}

int main(int, char**)
{
  test();

  return 0;
}
