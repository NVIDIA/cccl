//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error calling a __host__ __device__ function from a __host__ __device__ __tile__ function is not allowed

// <cuda/std/complex>

// exp(complex<double>) reduces its real part by multiples of ln(2), so an error in the
// constants grows with |real part|. Compare with exp(re) * (cos(im), sin(im)).

#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/limits>

#include "test_macros.h"

// distance between x and y in units in the last place of m
TEST_HOST_DEVICE_FUNC double ulps(double x, double y, double m)
{
  const double u = cuda::std::nextafter(m, cuda::std::numeric_limits<double>::infinity()) - m;
  return cuda::std::fabs(x - y) / u;
}

TEST_HOST_DEVICE_FUNC void test(double re, double im)
{
  const cuda::std::complex<double> r = cuda::std::exp(cuda::std::complex<double>(re, im));
  const double e                     = cuda::std::exp(re);
  const double want_re               = e * cuda::std::cos(im);
  const double want_im               = e * cuda::std::sin(im);
  const double m                     = cuda::std::fmax(cuda::std::fabs(want_re), cuda::std::fabs(want_im));
  assert(ulps(r.real(), want_re, m) <= 8);
  assert(ulps(r.imag(), want_im, m) <= 8);
}

int main(int, char**)
{
  const double re[] = {-700.0, -350.5, -45.5, -10.0, 1.0, 12.5, 100.75, 400.125, 700.5};
  const double im[] = {0.5, 1.25, -3.0, 100.0};
  for (double x : re)
  {
    for (double y : im)
    {
      test(x, y);
    }
  }
  return 0;
}
