//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_OPTIONS_HOST: -fext-numeric-literals
// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_GCC_HAS_EXTENDED_NUMERIC_LITERALS

// UNSUPPORTED: force-tile
// nvbug6077402: Cannot invoke non-tile function '__builtin_ceilf' from tile code

// <cmath>

#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "comparison.h"
#include "test_macros.h"

#if _CCCL_HOSTED()
#  include <fenv.h>
#endif // _CCCL_HOSTED()

#include <nv/target>

TEST_DIAG_SUPPRESS_MSVC(4244) // conversion from 'double' to 'float', possible loss of data
TEST_DIAG_SUPPRESS_MSVC(4305) // 'argument': truncation from 'T' to 'float'
TEST_DIAG_SUPPRESS_MSVC(4146) // unary minus operator applied to unsigned type, result still unsigned

template <typename T>
TEST_FUNC void test_ceil(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::ceil(T{})), ret>);

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::ceil(val), val));
    assert(eq(cuda::std::ceil(-val), -val));
  }
  else
  {
    assert(eq(cuda::std::ceil(val), T(2)));
    assert(eq(cuda::std::ceil(-val), T(-1)));
  }
  assert(eq(cuda::std::ceil(T(-0.0)), T(-0.0)));
  assert(eq(cuda::std::ceil(T(0.0)), T(0.0)));
  assert(eq(cuda::std::ceil(T(-cuda::std::numeric_limits<T>::infinity())), -cuda::std::numeric_limits<T>::infinity()));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::ceilf(val), T(2)));
    assert(eq(cuda::std::ceilf(-val), T(-1)));
    assert(eq(cuda::std::ceilf(T(-0.0)), T(-0.0)));
    assert(eq(cuda::std::ceilf(T(0.0)), T(0.0)));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(eq(cuda::std::ceill(val), T(2)));
    assert(eq(cuda::std::ceill(-val), T(-1)));
    assert(eq(cuda::std::ceill(T(-0.0)), T(-0.0)));
    assert(eq(cuda::std::ceill(T(0.0)), T(0.0)));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_floor(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::floor(T{})), ret>);

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::floor(val), val));
    assert(eq(cuda::std::floor(-val), -val));
  }
  else
  {
    assert(eq(cuda::std::floor(val), T(1)));
    assert(eq(cuda::std::floor(-val), T(-2)));
  }
  assert(eq(cuda::std::floor(T(-0.0)), T(-0.0)));
  assert(eq(cuda::std::floor(T(0.0)), T(0.0)));
  assert(eq(cuda::std::floor(T(-cuda::std::numeric_limits<T>::infinity())), -cuda::std::numeric_limits<T>::infinity()));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::floorf(val), T(1)));
    assert(eq(cuda::std::floorf(-val), T(-2)));
    assert(eq(cuda::std::floorf(T(-0.0)), T(-0.0)));
    assert(eq(cuda::std::floorf(T(0.0)), T(0.0)));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(eq(cuda::std::floorl(val), T(1)));
    assert(eq(cuda::std::floorl(-val), T(-2)));
    assert(eq(cuda::std::floorl(T(-0.0)), T(-0.0)));
    assert(eq(cuda::std::floorl(T(0.0)), T(0.0)));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_llrint(T val)
{
  static_assert(cuda::std::is_same_v<decltype(cuda::std::llrint(T{})), long long>);

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::llrint(val), val));
  }
  else
  {
    assert(cuda::std::llrint(val) == 2);
    assert(cuda::std::llrint(-val) == -2);
    assert(cuda::std::llrint(val - T(0.2)) == 1);
    assert(cuda::std::llrint(-val + T(0.2)) == -1);
  }
  assert(cuda::std::llrint(T(-0.0)) == -0);
  assert(cuda::std::llrint(T(0.0)) == 0);
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(cuda::std::llrintf(val) == 2);
    assert(cuda::std::llrintf(-val) == -2);
    assert(cuda::std::llrintf(val - T(0.2)) == 1);
    assert(cuda::std::llrintf(-val + T(0.2)) == -1);
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(cuda::std::llrintl(val) == 2);
    assert(cuda::std::llrintl(-val) == -2);
    assert(cuda::std::llrintl(val - T(0.2)) == 1);
    assert(cuda::std::llrintl(-val + T(0.2)) == -1);
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_llround(T val)
{
  static_assert(cuda::std::is_same_v<decltype(cuda::std::llround(T{})), long long>);

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::llround(val), val));
  }
  else
  {
    assert(cuda::std::llround(val) == 2);
    assert(cuda::std::llround(-val) == -2);
    assert(cuda::std::llround(val - T(0.2)) == 1);
    assert(cuda::std::llround(-val + T(0.2)) == -1);
  }
  assert(cuda::std::llround(T(-0.0)) == -0);
  assert(cuda::std::llround(T(0.0)) == 0);
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(cuda::std::llroundf(val) == 2);
    assert(cuda::std::llroundf(-val) == -2);
    assert(cuda::std::llroundf(val - T(0.2)) == 1);
    assert(cuda::std::llroundf(-val + T(0.2)) == -1);
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(cuda::std::llroundl(val) == 2);
    assert(cuda::std::llroundl(-val) == -2);
    assert(cuda::std::llroundl(val - T(0.2)) == 1);
    assert(cuda::std::llroundl(-val + T(0.2)) == -1);
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_lrint(T val)
{
  static_assert(cuda::std::is_same_v<decltype(cuda::std::lrint(T{})), long>);

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::lrint(val), val));
  }
  else
  {
    assert(cuda::std::lrint(val) == 2);
    assert(cuda::std::lrint(-val) == -2);
    assert(cuda::std::lrint(val - T(0.2)) == 1);
    assert(cuda::std::lrint(-val + T(0.2)) == -1);
  }
  assert(cuda::std::lrint(T(-0.0)) == -0);
  assert(cuda::std::lrint(T(0.0)) == 0);
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(cuda::std::lrintf(val) == 2);
    assert(cuda::std::lrintf(-val) == -2);
    assert(cuda::std::lrintf(val - T(0.2)) == 1);
    assert(cuda::std::lrintf(-val + T(0.2)) == -1);
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(cuda::std::lrintl(val) == 2);
    assert(cuda::std::lrintl(-val) == -2);
    assert(cuda::std::lrintl(val - T(0.2)) == 1);
    assert(cuda::std::lrintl(-val + T(0.2)) == -1);
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_lround(T val)
{
  static_assert(cuda::std::is_same_v<decltype(cuda::std::lround(T{})), long>);

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::lround(val), val));
  }
  else
  {
    assert(cuda::std::lround(val) == 2);
    assert(cuda::std::lround(-val) == -2);
    assert(cuda::std::lround(val - T(0.2)) == 1);
    assert(cuda::std::lround(-val + T(0.2)) == -1);
  }
  assert(cuda::std::lround(T(-0.0)) == -0);
  assert(cuda::std::lround(T(0.0)) == 0);
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(cuda::std::lroundf(val) == 2);
    assert(cuda::std::lroundf(-val) == -2);
    assert(cuda::std::lroundf(val - T(0.2)) == 1);
    assert(cuda::std::lroundf(-val + T(0.2)) == -1);
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(cuda::std::lroundl(val) == 2);
    assert(cuda::std::lroundl(-val) == -2);
    assert(cuda::std::lroundl(val - T(0.2)) == 1);
    assert(cuda::std::lroundl(-val + T(0.2)) == -1);
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_nearbyint(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nearbyint(T{})), ret>);

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::nearbyint(val), val));
    assert(eq(cuda::std::nearbyint(-val), -val));
  }
  else
  {
    assert(eq(cuda::std::nearbyint(val), 2));
    assert(eq(cuda::std::nearbyint(-val), -2));
    assert(eq(cuda::std::nearbyint(val - T(0.2)), T(1)));
    assert(eq(cuda::std::nearbyint(-val + T(0.2)), T(-1)));
  }
  assert(eq(cuda::std::nearbyint(T(-0.0)), T(-0.0)));
  assert(eq(cuda::std::nearbyint(T(0.0)), T(0.0)));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::nearbyintf(val), T(2)));
    assert(eq(cuda::std::nearbyintf(-val), T(-2)));
    assert(eq(cuda::std::nearbyintf(val - T(0.2)), T(1)));
    assert(eq(cuda::std::nearbyintf(-val + T(0.2)), T(-1)));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(eq(cuda::std::nearbyintl(val), T(2)));
    assert(eq(cuda::std::nearbyintl(-val), T(-2)));
    assert(eq(cuda::std::nearbyintl(val - T(0.2)), T(1)));
    assert(eq(cuda::std::nearbyintl(-val + T(0.2)), T(-1)));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_nextafter_edge_cases(T val)
{
  // val is only known at run time, which keeps the calls from being evaluated by the compiler
  const T one  = val / val;
  const T zero = one - one;
  // When the result feeds a branch, ptxas can take the sign of -zero from an integer negation of zero's bits
  // and lose the sign, so build negative zero with copysign
  const T neg_zero = cuda::std::copysign(zero, -one);
  const T min      = one * cuda::std::numeric_limits<T>::min();
  const T max      = one * cuda::std::numeric_limits<T>::max();
  const T dmin     = one * cuda::std::numeric_limits<T>::denorm_min();
  const T eps      = one * cuda::std::numeric_limits<T>::epsilon();
  const T inf      = one * cuda::std::numeric_limits<T>::infinity();
  const T nan      = one * cuda::std::numeric_limits<T>::quiet_NaN();

  // The spacing below 1 is half the spacing above it.
  assert(eq(cuda::std::nextafter(one, T(2)), one + eps));
  assert(eq(cuda::std::nextafter(one + eps, zero), one));
  assert(eq(cuda::std::nextafter(one, zero), one - eps / T(2)));
  assert(eq(cuda::std::nextafter(-one, T(-2)), -one - eps));
  assert(eq(cuda::std::nextafter(-one, zero), -one + eps / T(2)));

  // Fast device math flushes float subnormals to zero
  bool test_subnormals = true;
  NV_IF_TARGET(NV_IS_DEVICE, (test_subnormals = !TEST_HAS_CUDA_FAST_MATH || !cuda::std::is_same_v<T, float>;))
  if (test_subnormals)
  {
    // zero steps to the smallest subnormal with the sign of y, and a subnormal steps back to zero keeping its sign
    assert(eq(cuda::std::nextafter(zero, one), dmin));
    assert(eq(cuda::std::nextafter(zero, -one), -dmin));
    assert(eq(cuda::std::nextafter(neg_zero, one), dmin));
    assert(eq(cuda::std::nextafter(dmin, zero), zero));
    assert(!cuda::std::signbit(cuda::std::nextafter(dmin, -one)));
    assert(cuda::std::signbit(cuda::std::nextafter(-dmin, zero)));
    assert(eq(cuda::std::nextafter(dmin, one), dmin * T(2)));

    // the boundary between normal and subnormal values
    assert(eq(cuda::std::nextafter(min, zero), min - dmin));
    assert(eq(cuda::std::nextafter(min - dmin, one), min));
    assert(eq(cuda::std::nextafter(-min, zero), -min + dmin));
  }

  // the largest finite value and infinity
  assert(eq(cuda::std::nextafter(max, inf), inf));
  assert(eq(cuda::std::nextafter(-max, -inf), -inf));
  assert(eq(cuda::std::nextafter(inf, zero), max));
  assert(eq(cuda::std::nextafter(-inf, zero), -max));
  assert(eq(cuda::std::nextafter(inf, inf), inf));
  assert(cuda::std::nextafter(max, zero) < max);
  assert(eq(cuda::std::nextafter(cuda::std::nextafter(max, zero), inf), max));

  // equal arguments return y, which gives the sign of zero
  assert(eq(cuda::std::nextafter(one, one), one));
  assert(cuda::std::signbit(cuda::std::nextafter(zero, neg_zero)));
  assert(!cuda::std::signbit(cuda::std::nextafter(neg_zero, zero)));

  // NaN in either argument returns NaN
  assert(cuda::std::isnan(cuda::std::nextafter(nan, one)));
  assert(cuda::std::isnan(cuda::std::nextafter(one, nan)));
  assert(cuda::std::isnan(cuda::std::nextafter(nan, nan)));
}

template <typename T>
TEST_FUNC void test_nextafter(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextafter(T{}, T{})), ret>);

  assert(eq(cuda::std::nextafter(val, val), ret(val)));

  // __half and __nv_bfloat16 are skipped. They step in float and round back, so they don't move by one ulp
  if constexpr (cuda::std::is_floating_point_v<T>
#if _CCCL_HAS_FLOAT128()
                || cuda::std::is_same_v<T, __float128>
#endif // _CCCL_HAS_FLOAT128()
  )
  {
    test_nextafter_edge_cases(val);
  }
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::nextafterf(cuda::std::nextafterf(val, T(10)), T(-10)), val));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(eq(cuda::std::nextafterl(cuda::std::nextafterl(val, T(10)), T(-10)), val));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

#if _CCCL_HAS_LONG_DOUBLE()
template <typename T>
TEST_FUNC void test_nexttoward(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nexttoward(T{}, 0.0L)), ret>);

  assert(eq(cuda::std::nexttoward(cuda::std::nexttoward(val, 10.0L), -10.0L), val));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::nexttowardf(cuda::std::nexttowardf(val, 10.0L), -10.0L), val));
  }
  else if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::nexttowardl(cuda::std::nexttowardl(val, 10.0L), -10.0L), val));
  }
}
#endif // _CCCL_HAS_LONG_DOUBLE()

template <typename T>
TEST_FUNC void test_nextup_nextdown(T val)
{
  using ret    = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  using limits = cuda::std::numeric_limits<ret>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextup(T{})), ret>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextdown(T{})), ret>);

  // val is only known at run time, which keeps the calls from being evaluated by the compiler
  const T one       = val / val;
  constexpr ret eps = limits::epsilon();

  // The spacing below 1 is half the spacing above it.
  assert(eq(cuda::std::nextup(one), ret(1) + eps));
  assert(eq(cuda::std::nextdown(one), ret(1) - eps / ret(2)));

  if constexpr (!cuda::std::is_integral_v<T>)
  {
    constexpr T dmin = limits::denorm_min();
    constexpr T inf  = limits::infinity();
    constexpr T max  = limits::max();

    assert(eq(cuda::std::nextup(-one), -one + eps / T(2)));
    assert(eq(cuda::std::nextdown(-one), -one - eps));

    // Fast device math flushes float subnormals to zero
    bool test_subnormals = true;
    NV_IF_TARGET(NV_IS_DEVICE, (test_subnormals = !TEST_HAS_CUDA_FAST_MATH || !cuda::std::is_same_v<T, float>;))
    if (test_subnormals)
    {
      // both zeros step to the smallest subnormal, which steps back to a zero of its own sign
      const T zero     = one - one;
      const T neg_zero = cuda::std::copysign(zero, -one);
      assert(eq(cuda::std::nextup(zero), dmin));
      assert(eq(cuda::std::nextup(neg_zero), dmin));
      assert(eq(cuda::std::nextdown(zero), -dmin));
      assert(eq(cuda::std::nextdown(neg_zero), -dmin));
      assert(eq(cuda::std::nextup(-dmin * one), zero));
      assert(cuda::std::signbit(cuda::std::nextup(-dmin * one)));
      assert(eq(cuda::std::nextdown(dmin * one), zero));
      assert(!cuda::std::signbit(cuda::std::nextdown(dmin * one)));
    }

    // the largest finite value and infinity
    assert(eq(cuda::std::nextup(max * one), inf));
    assert(eq(cuda::std::nextdown(-max * one), -inf));
    assert(eq(cuda::std::nextup(-inf * one), -max));
    assert(eq(cuda::std::nextdown(inf * one), max));
    assert(eq(cuda::std::nextup(inf * one), inf));
    assert(eq(cuda::std::nextdown(-inf * one), -inf));

    assert(cuda::std::isnan(cuda::std::nextup(limits::quiet_NaN() * one)));
    assert(cuda::std::isnan(cuda::std::nextdown(limits::quiet_NaN() * one)));
  }
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    static_assert(cuda::std::is_same_v<decltype(cuda::std::nextupf(T{})), float>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::nextdownf(T{})), float>);
    assert(eq(cuda::std::nextupf(one), one + eps));
    assert(eq(cuda::std::nextdownf(one), one - eps / T(2)));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    static_assert(cuda::std::is_same_v<decltype(cuda::std::nextupl(T{})), long double>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::nextdownl(T{})), long double>);
    assert(eq(cuda::std::nextupl(one), one + eps));
    assert(eq(cuda::std::nextdownl(one), one - eps / T(2)));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_rint(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::rint(T{})), ret>);

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::rint(val), val));
    assert(eq(cuda::std::rint(-val), -val));
  }
  else
  {
    assert(eq(cuda::std::rint(val), 2));
    assert(eq(cuda::std::rint(-val), -2));
    assert(eq(cuda::std::rint(val - T(0.2)), T(1)));
    assert(eq(cuda::std::rint(-val + T(0.2)), T(-1)));
  }
  assert(eq(cuda::std::rint(T(-0.0)), T(-0.0)));
  assert(eq(cuda::std::rint(T(0.0)), T(0.0)));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::rintf(val), T(2)));
    assert(eq(cuda::std::rintf(-val), T(-2)));
    assert(eq(cuda::std::rintf(val - T(0.2)), T(1)));
    assert(eq(cuda::std::rintf(-val + T(0.2)), T(-1)));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(eq(cuda::std::rintl(val), T(2)));
    assert(eq(cuda::std::rintl(-val), T(-2)));
    assert(eq(cuda::std::rintl(val - T(0.2)), T(1)));
    assert(eq(cuda::std::rintl(-val + T(0.2)), T(-1)));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_round(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::round(T{})), ret>);

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::round(val), val));
    assert(eq(cuda::std::round(-val), -val));
  }
  else
  {
    assert(eq(cuda::std::round(val), 2));
    assert(eq(cuda::std::round(-val), -2));
    assert(eq(cuda::std::round(val - T(0.2)), T(1)));
    assert(eq(cuda::std::round(-val + T(0.2)), T(-1)));
  }
  assert(eq(cuda::std::round(T(-0.0)), T(-0.0)));
  assert(eq(cuda::std::round(T(0.0)), T(0.0)));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::roundf(val), T(2)));
    assert(eq(cuda::std::roundf(-val), T(-2)));
    assert(eq(cuda::std::roundf(val - T(0.2)), T(1)));
    assert(eq(cuda::std::roundf(-val + T(0.2)), T(-1)));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(eq(cuda::std::roundl(val), T(2)));
    assert(eq(cuda::std::roundl(-val), T(-2)));
    assert(eq(cuda::std::roundl(val - T(0.2)), T(1)));
    assert(eq(cuda::std::roundl(-val + T(0.2)), T(-1)));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

template <typename T>
TEST_FUNC void test_trunc(T val)
{
  using ret = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;
  static_assert(cuda::std::is_same_v<decltype(cuda::std::trunc(T{})), ret>);
  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(eq(cuda::std::trunc(val), val));
    assert(eq(cuda::std::trunc(-val), -val));
  }
  else
  {
    assert(eq(cuda::std::trunc(val), T(1)));
    assert(eq(cuda::std::trunc(-val), T(-1)));
  }
  assert(eq(cuda::std::trunc(T(-0.0)), T(-0.0)));
  assert(eq(cuda::std::trunc(T(0.0)), T(0.0)));
  assert(eq(cuda::std::trunc(T(-cuda::std::numeric_limits<T>::infinity())), -cuda::std::numeric_limits<T>::infinity()));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    assert(eq(cuda::std::truncf(val), T(1)));
    assert(eq(cuda::std::truncf(-val), T(-1)));
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    assert(eq(cuda::std::truncl(val), T(1)));
    assert(eq(cuda::std::truncl(-val), T(-1)));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

#if _CCCL_HAS_FLOAT128()
TEST_FUNC void test_float128_edge_cases()
{
  using T = __float128;

  // binary128 keeps fractional bits well beyond the 64-bit integer range
  const T big = T(1ull << 63) * T(4) + T(0.5); // 2^65 + 0.5
  assert(eq(cuda::std::trunc(big), big - T(0.5)));
  assert(eq(cuda::std::floor(big), big - T(0.5)));
  assert(eq(cuda::std::ceil(big), big + T(0.5)));
  assert(eq(cuda::std::round(big), big + T(0.5)));
  assert(eq(cuda::std::trunc(-big), -big + T(0.5)));
  assert(eq(cuda::std::floor(-big), -big - T(0.5)));
  assert(eq(cuda::std::ceil(-big), -big + T(0.5)));
  assert(eq(cuda::std::round(-big), -big - T(0.5)));

  // the largest exponent that still has a fractional bit
  const T huge = T(1ull << 63) * T(1ull << 48) + T(0.5); // 2^111 + 0.5
  assert(eq(cuda::std::trunc(huge), huge - T(0.5)));
  assert(eq(cuda::std::floor(huge), huge - T(0.5)));
  assert(eq(cuda::std::ceil(huge), huge + T(0.5)));
  assert(eq(cuda::std::round(huge), huge + T(0.5)));

  // halfway cases round away from zero
  assert(eq(cuda::std::round(T(0.5)), T(1)));
  assert(eq(cuda::std::round(T(2.5)), T(3)));
  assert(eq(cuda::std::round(T(-2.5)), T(-3)));

  // results that are zero keep the sign of the argument
  assert(cuda::std::signbit(cuda::std::ceil(T(-0.5))));
  assert(cuda::std::signbit(cuda::std::trunc(T(-0.5))));
  assert(cuda::std::signbit(cuda::std::round(T(-0.25))));
  assert(!cuda::std::signbit(cuda::std::floor(T(0.5))));
  assert(eq(cuda::std::floor(T(-0.5)), T(-1)));

  const T nan = cuda::std::numeric_limits<T>::quiet_NaN();
  assert(cuda::std::isnan(cuda::std::ceil(nan)));
  assert(cuda::std::isnan(cuda::std::floor(nan)));
  assert(cuda::std::isnan(cuda::std::round(nan)));
  assert(cuda::std::isnan(cuda::std::trunc(nan)));
}

TEST_FUNC void test_float128_rint_edge_cases()
{
  using T = __float128;

  // halfway cases round to even in the default rounding mode
  assert(eq(cuda::std::rint(T(0.5)), T(0)));
  assert(eq(cuda::std::rint(T(1.5)), T(2)));
  assert(eq(cuda::std::rint(T(2.5)), T(2)));
  assert(eq(cuda::std::rint(T(-2.5)), T(-2)));
  assert(eq(cuda::std::rint(T(-3.5)), T(-4)));
  assert(eq(cuda::std::nearbyint(T(2.5)), T(2)));
  assert(eq(cuda::std::nearbyint(T(-3.5)), T(-4)));
  assert(cuda::std::lrint(T(2.5)) == 2);
  assert(cuda::std::lrint(T(-3.5)) == -4);
  assert(cuda::std::llrint(T(2.5)) == 2);
  assert(cuda::std::llrint(T(-3.5)) == -4);

  // results that are zero keep the sign of the argument
  assert(cuda::std::signbit(cuda::std::rint(T(-0.5))));
  assert(cuda::std::signbit(cuda::std::rint(T(-0.25))));
  assert(cuda::std::signbit(cuda::std::rint(T(-0.0))));
  assert(!cuda::std::signbit(cuda::std::rint(T(0.5))));
  assert(cuda::std::signbit(cuda::std::nearbyint(T(-0.5))));
  assert(!cuda::std::signbit(cuda::std::nearbyint(T(0.25))));

  // binary128 keeps fractional bits well beyond the 64-bit integer range
  const T big = T(1ull << 63) * T(4) + T(0.5); // 2^65 + 0.5
  assert(eq(cuda::std::rint(big), big - T(0.5)));
  assert(eq(cuda::std::rint(big + T(1)), big + T(1.5)));
  assert(eq(cuda::std::rint(-big), -big + T(0.5)));
  assert(eq(cuda::std::nearbyint(big + T(1)), big + T(1.5)));

  // the largest exponent that still has a fractional bit
  const T huge = T(1ull << 63) * T(1ull << 48) + T(0.5); // 2^111 + 0.5
  assert(eq(cuda::std::rint(huge), huge - T(0.5)));
  assert(eq(cuda::std::rint(huge + T(1)), huge + T(1.5)));
  assert(eq(cuda::std::rint(-huge), -huge + T(0.5)));

  // from 2^112 on every value is an integer
  const T integral = T(1ull << 56) * T(1ull << 56) + T(1); // 2^112 + 1
  assert(eq(cuda::std::rint(integral), integral));
  assert(eq(cuda::std::rint(-integral), -integral));

  // the integer conversions are exact at the limits of the result type
  assert(cuda::std::llrint(T(cuda::std::numeric_limits<long long>::max()))
         == cuda::std::numeric_limits<long long>::max());
  assert(cuda::std::llrint(T(cuda::std::numeric_limits<long long>::min()))
         == cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::llrint(T(cuda::std::numeric_limits<long long>::max()) - T(0.5))
         == cuda::std::numeric_limits<long long>::max() - 1);
  assert(cuda::std::llrint(T(cuda::std::numeric_limits<long long>::min()) + T(0.5))
         == cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::lrint(T(cuda::std::numeric_limits<long>::max())) == cuda::std::numeric_limits<long>::max());
  assert(cuda::std::lrint(T(cuda::std::numeric_limits<long>::min())) == cuda::std::numeric_limits<long>::min());

  const T inf = cuda::std::numeric_limits<T>::infinity();
  assert(eq(cuda::std::rint(inf), inf));
  assert(eq(cuda::std::rint(-inf), -inf));
  assert(eq(cuda::std::nearbyint(-inf), -inf));

  const T nan = cuda::std::numeric_limits<T>::quiet_NaN();
  assert(cuda::std::isnan(cuda::std::rint(nan)));
  assert(cuda::std::isnan(cuda::std::nearbyint(nan)));
}

#  if _CCCL_HOSTED()
// nearbyint must not raise FE_INEXACT, nor clear it when it was already raised
TEST_FUNC void test_float128_nearbyint_inexact(float val)
{
  unused(val);
  NV_IF_TARGET(NV_IS_HOST, ({
                 using T = __float128;

                 feclearexcept(FE_INEXACT);
                 assert(eq(cuda::std::nearbyint(T(val)), T(2)));
                 assert(!fetestexcept(FE_INEXACT));

                 feraiseexcept(FE_INEXACT);
                 assert(eq(cuda::std::nearbyint(T(val)), T(2)));
                 assert(fetestexcept(FE_INEXACT));
                 feclearexcept(FE_INEXACT);
               }))
}
#  endif // _CCCL_HOSTED()

TEST_FUNC void test_float128_lround_edge_cases()
{
  using T = __float128;

  // halfway cases round away from zero
  assert(cuda::std::lround(T(0.5)) == 1);
  assert(cuda::std::lround(T(-0.5)) == -1);
  assert(cuda::std::lround(T(2.5)) == 3);
  assert(cuda::std::lround(T(-2.5)) == -3);
  assert(cuda::std::llround(T(2.5)) == 3);
  assert(cuda::std::llround(T(-2.5)) == -3);
  assert(cuda::std::llround(T(0.49)) == 0);
  assert(cuda::std::llround(T(-0.49)) == 0);

  // binary128 keeps a fractional bit next to 2^62, where double does not
  T big = T(1ull << 62) + T(0.5);
  assert(cuda::std::llround(big) == (1ll << 62) + 1);
  assert(cuda::std::llround(-big) == -(1ll << 62) - 1);

  // values that round to the limits of the result type convert exactly
  T max_val = T(cuda::std::numeric_limits<long long>::max());
  T min_val = T(cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::llround(max_val) == cuda::std::numeric_limits<long long>::max());
  assert(cuda::std::llround(min_val) == cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::llround(max_val + T(0.25)) == cuda::std::numeric_limits<long long>::max());
  assert(cuda::std::llround(min_val - T(0.25)) == cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::lround(T(cuda::std::numeric_limits<long>::max())) == cuda::std::numeric_limits<long>::max());
  assert(cuda::std::lround(T(cuda::std::numeric_limits<long>::min())) == cuda::std::numeric_limits<long>::min());

  // out of range values, infinity and NaN return min()
  assert(cuda::std::llround(max_val + T(0.5)) == cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::llround(min_val - T(0.5)) == cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::llround(T(1ull << 63) * T(4)) == cuda::std::numeric_limits<long long>::min());
  T inf = cuda::std::numeric_limits<T>::infinity();
  T nan = cuda::std::numeric_limits<T>::quiet_NaN();
  assert(cuda::std::llround(inf) == cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::llround(-inf) == cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::llround(nan) == cuda::std::numeric_limits<long long>::min());
  assert(cuda::std::lround(inf) == cuda::std::numeric_limits<long>::min());
  assert(cuda::std::lround(nan) == cuda::std::numeric_limits<long>::min());
}

TEST_FUNC void test_float128_nextafter_mixed(float val)
{
  using T     = __float128;
  const T one = T(val) / T(val);
  const T eps = cuda::std::numeric_limits<T>::epsilon();

  // mixed arguments are promoted to __float128 in either order
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextafter(T{}, double{})), T>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextafter(double{}, T{})), T>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextafter(T{}, float{})), T>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextafter(int{}, T{})), T>);
  assert(eq(cuda::std::nextafter(one, 2.0), one + eps));
  assert(eq(cuda::std::nextafter(1, one + one), one + eps));
  assert(eq(cuda::std::nextafter(one + one, 1.0f), one + one - eps));

  // the __float128 overload does not change how the other types resolve
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextafter(double{}, float{})), double>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextafter(int{}, int{})), double>);
#  if _LIBCUDACXX_HAS_NVFP16() && _LIBCUDACXX_HAS_NVBF16()
  static_assert(cuda::std::is_same_v<decltype(cuda::std::nextafter(__half{}, __nv_bfloat16{})), float>);
#  endif // _LIBCUDACXX_HAS_NVFP16() && _LIBCUDACXX_HAS_NVBF16()
}

// nexttoward does not support __float128 yet, so the generic driver can not be used
TEST_FUNC void test_float128(const float val)
{
  test_ceil<__float128>(val);
  test_floor<__float128>(val);
  test_llrint<__float128>(val);
  test_llround<__float128>(val);
  test_lrint<__float128>(val);
  test_lround<__float128>(val);
  test_nearbyint<__float128>(val);
  test_nextafter<__float128>(val);
  test_nextup_nextdown<__float128>(val);
  test_rint<__float128>(val);
  test_round<__float128>(val);
  test_trunc<__float128>(val);
  test_float128_edge_cases();
  test_float128_rint_edge_cases();
#  if _CCCL_HOSTED()
  test_float128_nearbyint_inexact(val);
#  endif // _CCCL_HOSTED()
  test_float128_lround_edge_cases();
  test_float128_nextafter_mixed(val);
}
#endif // _CCCL_HAS_FLOAT128()

template <typename T>
TEST_FUNC void test(const T val)
{
  test_ceil<T>(val);
  test_floor<T>(val);
  test_llrint<T>(val);
  test_llround<T>(val);
  test_lrint<T>(val);
  test_lround<T>(val);
  test_nearbyint<T>(val);
  test_nextafter<T>(val);
#if _CCCL_HAS_LONG_DOUBLE()
  test_nexttoward<T>(val);
#endif // _CCCL_HAS_LONG_DOUBLE()
  // nextafter can't step __half and __nv_bfloat16 by one ulp, so they have no nextup and nextdown
  if constexpr (cuda::std::is_arithmetic_v<T>)
  {
    test_nextup_nextdown<T>(val);
  }
  test_rint<T>(val);
  test_round<T>(val);
  test_trunc<T>(val);
}

TEST_FUNC void test(const float val)
{
  test<float>(val);
  test<double>(val);
#if _CCCL_HAS_LONG_DOUBLE()
  test<long double>(val);
#endif // _CCCL_HAS_LONG_DOUBLE()

#if !_CCCL_TILE_COMPILATION()
#  if _LIBCUDACXX_HAS_NVFP16()
  test<__half>(val);
#  endif // _LIBCUDACXX_HAS_NVFP16()
#  if _LIBCUDACXX_HAS_NVBF16()
  test<__nv_bfloat16>(val);
#  endif // _LIBCUDACXX_HAS_NVBF16()
#  if _CCCL_HAS_FLOAT128()
  test_float128(val);
#  endif // _CCCL_HAS_FLOAT128()
#endif // !_CCCL_TILE_COMPILATION()

  test<unsigned short>(static_cast<unsigned short>(val));
  test<int>(static_cast<int>(val));
  test<unsigned int>(static_cast<unsigned int>(val));
  test<long>(static_cast<long>(val));
  test<unsigned long>(static_cast<unsigned long>(val));
  test<long long>(static_cast<long long>(val));
  test<unsigned long long>(static_cast<unsigned long long>(val));
#if _CCCL_HAS_INT128()
  test_nextup_nextdown<__int128_t>(static_cast<__int128_t>(val));
#endif // _CCCL_HAS_INT128()
}

__global__ void test_global_kernel(float* val)
{
  test(*val);
}

int main(int, char**)
{
  volatile float val = 1.6f;
  test(val);
  return 0;
}
