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
// error: calling a __host__ __device__ function from a __host__ __device__ __tile__ function is not allowed

// complex division neither overflows nor loses precision when the dividend is very large or very small and the
// quotient is a normal number.

#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/limits>

#include "test_macros.h"

template <class T>
TEST_FUNC constexpr bool close(T got, T expected)
{
  return cuda::std::fabs(got - expected) <= T(4) * cuda::std::numeric_limits<T>::epsilon() * cuda::std::fabs(expected);
}

template <class T>
TEST_FUNC constexpr void test_subnormal()
{
  // all operands are small multiples of the smallest subnormal
  const T tiny = cuda::std::numeric_limits<T>::denorm_min();
  const cuda::std::complex<T> q =
    cuda::std::complex<T>(T(21) * tiny, T(29) * tiny) / cuda::std::complex<T>(T(7) * tiny, T(0));
  assert(q.real() == T(3));
  assert(q.imag() == T(29) / T(7));
}

TEST_FUNC void test_float()
{
  // b * d used to overflow, although the quotient is about 7.2e14
  const cuda::std::complex<float> q = cuda::std::complex<float>(-1.7737263e-11f, -3.14090799e+38f)
                                    / cuda::std::complex<float>(5.24680507e-23f, 4.35591939e+23f);
  assert(cuda::std::isfinite(q.real()) && cuda::std::isfinite(q.imag()));
  assert(close(q.real(), -7.21066601e+14f));

  // a subnormal dividend used to lose most of its bits
  const cuda::std::complex<float> r = cuda::std::complex<float>(2.66246708e-44f, -2.94272678e-44f)
                                    / cuda::std::complex<float>(-1.30856389e-23f, -3.84395492e-35f);
  assert(close(r.real(), -2.03464814e-21f));
  assert(close(r.imag(), 2.24882163e-21f));
}

TEST_FUNC void test_double()
{
  const cuda::std::complex<double> q = cuda::std::complex<double>(1.69725417e+308, -4.55830752e-287)
                                     / cuda::std::complex<double>(1.17963378e+105, 3.34123343e+180);
  assert(cuda::std::isfinite(q.real()) && cuda::std::isfinite(q.imag()));
  assert(close(q.imag(), -1.69725417e+308 / 3.34123343e+180));

  // a true overflow still gives infinity
  const cuda::std::complex<double> o =
    cuda::std::complex<double>(1e300, 1e300) / cuda::std::complex<double>(1e-300, 1e-300);
  assert(cuda::std::isinf(o.real()));
}

template <class T>
TEST_FUNC void test_wide_components()
{
  // components that differ by more than the exponent range of the scaled dividend are both kept
  constexpr int e               = cuda::std::numeric_limits<T>::max_exponent - 24;
  const T big                   = cuda::std::ldexp(T(1), e);
  const T small                 = cuda::std::ldexp(T(1), -e);
  const cuda::std::complex<T> q = cuda::std::complex<T>(big, small) / cuda::std::complex<T>(T(1), T(0));
  assert(q.real() == big);
  assert(q.imag() == small);
  const T huge                  = cuda::std::ldexp(T(1), cuda::std::numeric_limits<T>::max_exponent - 1);
  const cuda::std::complex<T> r = cuda::std::complex<T>(huge, small) / cuda::std::complex<T>(T(1), T(0));
  assert(r.real() == huge);
  assert(r.imag() == small);
}

template <class T>
TEST_FUNC constexpr void test_small_component()
{
  // the components of the dividend are too far apart to be scaled into the normal range together,
  // also next to the largest value, where scaling the dividend down would flush the small one
  using limits     = cuda::std::numeric_limits<T>;
  const T larges[] = {limits::max() / T(1024), limits::max()};
  const T smalls[] = {T(3) * limits::min(), T(3) * limits::denorm_min()};
  for (const T large : larges)
  {
    for (const T small : smalls)
    {
      const cuda::std::complex<T> z(large, small);
      const cuda::std::complex<T> q = z / cuda::std::complex<T>(T(1), T(0));
      assert(q.real() == large);
      assert(q.imag() == small);

      const cuda::std::complex<T> r = z / cuda::std::complex<T>(T(0), T(-2));
      assert(r.real() == -small / T(2));
      assert(r.imag() == large / T(2));
    }
  }
}

// A divisor with a zero component next to the ends of the range: each part of the quotient is one division
TEST_FUNC void test_one_component_divisor()
{
  const cuda::std::complex<double> q =
    cuda::std::complex<double>(0x1p1023, 0x1p-1074) / cuda::std::complex<double>(0x1p-1022, 0.0);
  assert(cuda::std::isinf(q.real()) && q.real() > 0);
  assert(q.imag() == 0x1p-52);
  const cuda::std::complex<double> r =
    cuda::std::complex<double>(0x1p-1074, 0x1p1023) / cuda::std::complex<double>(0.0, 0x1p-1022);
  assert(cuda::std::isinf(r.real()) && r.real() > 0);
  assert(r.imag() == -0x1p-52);
}

TEST_FUNC void test_scaled_divisor()
{
  // the divisor scaled to [1, 2) used to make these overflow or vanish
  const cuda::std::complex<float> q =
    cuda::std::complex<float>(0x1.8p127f, 0.f) / cuda::std::complex<float>(0.75f, 0.75f);
  assert(q.real() == 0x1p127f);
  assert(q.imag() == -0x1p127f);
  const float tiny = cuda::std::numeric_limits<float>::denorm_min();
  const cuda::std::complex<float> r =
    cuda::std::complex<float>(tiny, 0.f) / cuda::std::complex<float>(0x1.8p-128f, 0x1.8p-128f);
  assert(close(r.real(), 0x1p-21f / 3.f));
  assert(close(r.imag(), -0x1p-21f / 3.f));
}

template <class T>
TEST_FUNC constexpr bool test()
{
  test_subnormal<T>();
  test_small_component<T>();
  return true;
}

int main(int, char**)
{
  // Fast device math neither keeps float subnormals nor divides float exactly
  bool test_float_range = true;
  NV_IF_TARGET(NV_IS_DEVICE, (test_float_range = !TEST_HAS_CUDA_FAST_MATH;))
  if (test_float_range)
  {
    test<float>();
    test_float();
    test_wide_components<float>();
    test_scaled_divisor();
  }
  test<double>();
  test_double();
  test_wide_components<double>();
  test_one_component_divisor();
  // Without a constexpr bit_cast, logb is 0 for every value below 2, so small operands are not scaled
#if _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS() && _CCCL_HAS_CONSTEXPR_BIT_CAST()
  static_assert(test<float>());
  static_assert(test<double>());
#endif // _LIBCUDACXX_HAS_CONSTEXPR_COMPLEX_OPERATIONS() && _CCCL_HAS_CONSTEXPR_BIT_CAST()
  return 0;
}
