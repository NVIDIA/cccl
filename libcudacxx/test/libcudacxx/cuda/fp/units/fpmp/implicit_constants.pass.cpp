// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: CCCL_FPMP_IMPLICIT_CONSTANTS.
//
//  With the macro a double constant converts to fp32mp2 implicitly while
//  CCCL_FPMP_EXPLICIT_CASTS stays 1, in every place copy-initialization occurs:
//  a declaration, an argument, a return value, a braced list. The value is the one
//  the written-out cast gives. Assignment follows initialization: it takes a
//  constant. Everything else keeps its behavior: the other narrowing sources stay
//  explicit, a run-time double still converts through the cast and in mixed
//  arithmetic, and fp64mp2 is not affected.
//
//  That a run-time double is rejected is checked in implicit_constants.fail.cpp
//  for initialization and in implicit_constants_assign.fail.cpp for assignment.
//
//===----------------------------------------------------------------------===//

// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_FPMP_IMPLICIT_CONSTANTS=1

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <nv/target>

#include "test_macros.h"

using ddouble = cuda::fp64mp2;

template <class A, class B>
TEST_HOST_DEVICE_FUNC constexpr bool same(const A& a, const B& b)
{
  return a.hi() == b.hi() && a.lo() == b.lo();
}

// ============================ conversions ============================

template <class _Tp, class _Up, class = void>
inline constexpr bool has_plus_equal_v = false;
template <class _Tp, class _Up>
inline constexpr bool
  has_plus_equal_v<_Tp, _Up, decltype(void(::cuda::std::declval<_Tp&>() += ::cuda::std::declval<_Up>()))> = true;

template <class ffloat>
TEST_HOST_DEVICE_FUNC constexpr bool test_traits()
{
  // The macro adds this conversion and nothing else.
  static_assert(::cuda::std::is_convertible_v<double, ffloat>);
  static_assert(::cuda::std::is_constructible_v<ffloat, double>);
  static_assert(::cuda::std::is_assignable_v<ffloat&, double>);

  // The other narrowing sources stay explicit.
  static_assert(!::cuda::std::is_convertible_v<long long, ffloat>);
  static_assert(!::cuda::std::is_convertible_v<unsigned long long, ffloat>);
  static_assert(::cuda::std::is_constructible_v<ffloat, long long>);

  // The sources that were implicit stay implicit.
  static_assert(::cuda::std::is_convertible_v<float, ffloat>);
  static_assert(::cuda::std::is_convertible_v<int, ffloat>);

  // The compound operators take a double, as the binary ones do, with the macro or without.
  static_assert(has_plus_equal_v<ffloat, double>);
  return true;
}

// ========================= compile-time value ========================

inline constexpr double kPi = 3.14159265358979323846;

template <class ffloat>
struct pair_of
{
  ffloat first;
  ffloat second;
};

template <class ffloat>
TEST_HOST_DEVICE_FUNC constexpr ffloat by_value(ffloat x)
{
  return x;
}

template <class ffloat>
TEST_HOST_DEVICE_FUNC constexpr ffloat returns_constant()
{
  return 0.1;
}

template <class ffloat>
TEST_HOST_DEVICE_FUNC constexpr ffloat defaulted(ffloat x = 0.5)
{
  return x;
}

template <class ffloat>
TEST_HOST_DEVICE_FUNC constexpr ffloat assigned()
{
  ffloat x(1.5f);
  x = 0.1;
  return x;
}

template <class ffloat>
TEST_HOST_DEVICE_FUNC constexpr bool test_constexpr()
{
  // Both limbs are populated, exactly as by the cast.
  constexpr ffloat implicit = 1.2345678901234567;
  constexpr ffloat cast     = static_cast<ffloat>(1.2345678901234567);
  static_assert(implicit.hi() == 1.23456788f);
  static_assert(implicit.lo() != 0.0f);
  static_assert(same(implicit, cast));

  // A constexpr variable and an expression of constants are constants too.
  constexpr ffloat pi     = kPi;
  constexpr ffloat two_pi = 2.0 * kPi;
  static_assert(same(pi, ffloat(kPi)));
  static_assert(same(two_pi, ffloat(2.0 * kPi)));

  // Arguments, default arguments, return values and braced lists are copy-initialization
  // as well.
  static_assert(same(by_value<ffloat>(0.1), ffloat(0.1)));
  static_assert(same(defaulted<ffloat>(), ffloat(0.5)));
  static_assert(same(returns_constant<ffloat>(), ffloat(0.1)));
  static_assert(same(assigned<ffloat>(), ffloat(0.1)));
  constexpr ffloat table[3] = {0.1, 1.0 / 3.0, -0.5};
  static_assert(same(table[0], ffloat(0.1)) && same(table[1], ffloat(1.0 / 3.0)) && same(table[2], ffloat(-0.5)));
  constexpr pair_of<ffloat> p = {kPi, 0.25};
  static_assert(same(p.first, ffloat(kPi)) && same(p.second, ffloat(0.25)));

  // A constant beyond the float range is the infinity with a zero tail, not an error.
  constexpr ffloat huge = 1e300;
  constexpr ffloat ninf = -::cuda::std::numeric_limits<double>::infinity();
  static_assert(huge.hi() == ::cuda::std::numeric_limits<float>::infinity() && huge.lo() == 0.0f);
  static_assert(ninf.hi() == -::cuda::std::numeric_limits<float>::infinity() && ninf.lo() == 0.0f);
  return true;
}

// A float keeps its own constructor: lo is zero, not the residue of a double.
static_assert(cuda::fp32mp2{0.1f}.lo() == 0.0f);

// A double is the limb of fp64mp2, so nothing changes there.
static_assert(::cuda::std::is_convertible_v<double, ddouble>);

// ============================== runtime ==============================

template <class ffloat>
TEST_HOST_DEVICE_FUNC void test_runtime(double d)
{
  // The conversion gives the cast's value where it is not a constant expression either.
  ffloat a = 0.1;
  assert(same(a, ffloat(0.1)));
  ffloat table[3] = {0.1, kPi, 1.0 / 3.0};
  assert(same(table[0], ffloat(0.1)));
  assert(same(table[1], ffloat(kPi)));
  assert(same(table[2], ffloat(1.0 / 3.0)));
  pair_of<ffloat> p = {0.7, -2.5};
  assert(same(p.first, ffloat(0.7)));
  assert(same(p.second, ffloat(-2.5)));
  assert(same(by_value<ffloat>(0.3), ffloat(0.3)));
  assert(same(returns_constant<ffloat>(), ffloat(0.1)));
  ffloat huge = 1e300;
  assert(huge.hi() == ::cuda::std::numeric_limits<float>::infinity() && huge.lo() == 0.0f);

  // Assignment follows initialization: it takes a constant and gives the cast's value.
  // A run-time double needs the cast; implicit_constants_assign.fail.cpp checks that.
  ffloat x(1.5f);
  x = 0.1;
  assert(same(x, ffloat(0.1)));
  x = kPi;
  assert(same(x, ffloat(kPi)));
  x = ffloat(d);
  assert(same(x, ffloat(d)));

  // A float and an integer still reach their own conversions through assignment.
  x = 0.1f;
  assert(x.hi() == 0.1f && x.lo() == 0.0f);
  x = 3;
  assert(x.hi() == 3.0f && x.lo() == 0.0f);

  // Compound assignment is the binary operator followed by an assignment.
  ffloat y(1.5f);
  y += 0.1;
  assert(same(y, ffloat(1.5f) + 0.1));
  y -= d;
  assert(same(y, (ffloat(1.5f) + 0.1) - d));
  y *= 0.3;
  assert(same(y, ((ffloat(1.5f) + 0.1) - d) * 0.3));
  y /= d;
  assert(same(y, (((ffloat(1.5f) + 0.1) - d) * 0.3) / d));

  // A run-time double keeps every explicit path it had.
  const ffloat direct(d);
  const ffloat cast = static_cast<ffloat>(d);
  assert(same(direct, cast));
  assert(direct.lo() != 0.0f);
  assert(same(direct * d, direct * cast));
  assert(direct < 2.0 * d);
  assert(d == direct);
}

template <cuda::fpmp2_accuracy Acc>
TEST_HOST_DEVICE_FUNC void test(double d)
{
  using ffloat = cuda::fpmp2<float, Acc>;
  static_assert(!::cuda::std::is_convertible_v<cuda::fpmp2<double, Acc>, ffloat>);
  static_assert(test_traits<ffloat>());
  static_assert(test_constexpr<ffloat>());
  test_runtime<ffloat>(d);
}

TEST_HOST_DEVICE_FUNC void run_test(double d)
{
  test<cuda::fpmp2_accuracy::low>(d);
  test<cuda::fpmp2_accuracy::mid>(d);
  test<cuda::fpmp2_accuracy::high>(d);

  // fp64mp2 takes a double as its limb, with or without the macro.
  ddouble w = 0.1;
  assert(w.hi() == 0.1 && w.lo() == 0.0);
  w = d;
  assert(w.hi() == d && w.lo() == 0.0);
}

int main(int, char**)
{
  // Not a constant the compiler may fold in the host pass at any optimization level.
  volatile double d = 1.2345678901234567;
  run_test(d);
  return 0;
}
