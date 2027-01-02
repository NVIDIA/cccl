//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: fast-math
// --use_fast_math flushes subnormal float results to zero on device

// <cmath>

// constexpr float       ldexp(float x, int exp) noexcept;
// constexpr double      ldexp(double x, int exp) noexcept;
// constexpr long double ldexp(long double x, int exp) noexcept;
// constexpr float       ldexpf(float x, int exp) noexcept;
// constexpr long double ldexpl(long double x, int exp) noexcept;
// template <class Integer>
//   constexpr double    ldexp(Integer x, int exp) noexcept;
//
// The same for scalbn, and for scalbln with an exponent of type long.

#include <cuda/std/cassert>
#include <cuda/std/climits>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/type_traits>

#include "test_macros.h"

struct ldexp_fn
{
  template <class T>
  TEST_FUNC constexpr auto operator()(T val, int exp) const
  {
    return cuda::std::ldexp(val, exp);
  }
};

struct scalbn_fn
{
  template <class T>
  TEST_FUNC constexpr auto operator()(T val, int exp) const
  {
    return cuda::std::scalbn(val, exp);
  }
};

struct scalbln_fn
{
  template <class T>
  TEST_FUNC constexpr auto operator()(T val, int exp) const
  {
    return cuda::std::scalbln(val, static_cast<long>(exp));
  }
};

template <class T>
TEST_FUNC constexpr bool is_zero(T val, bool negative)
{
  return val == T(0) && cuda::std::signbit(val) == negative;
}

template <class T, class Fn>
TEST_FUNC constexpr void test_finite(Fn fn)
{
  using limits = cuda::std::numeric_limits<T>;

  // exponents of the smallest subnormal, the smallest normal and the largest power of two
  constexpr int exp_denorm = limits::min_exponent - limits::digits;
  constexpr int exp_min    = limits::min_exponent - 1;
  constexpr int exp_max    = limits::max_exponent - 1;

  { // results that are exact
    assert(fn(T(1), 0) == T(1));
    assert(fn(T(1), 3) == T(8));
    assert(fn(T(-3), -1) == T(-1.5));
    assert(fn(T(1), exp_min) == limits::min());
    assert(fn(T(1), exp_denorm) == limits::denorm_min());
    assert(fn(limits::max(), -exp_max) == T(2) - limits::epsilon());
    assert(fn(T(2) - limits::epsilon(), exp_max) == limits::max());
  }

  { // exponents that are larger than the exponent range of the type
    assert(fn(limits::denorm_min(), exp_max - exp_denorm) * (T(2) - limits::epsilon()) == limits::max());
    assert(fn(-limits::max(), exp_min - exp_max) == (limits::epsilon() - T(2)) * limits::min());
    assert(fn(limits::min(), -2 * exp_min) * limits::min() == T(1));
  }

  { // results that are rounded exactly once
    // (1 - epsilon / 2) * denorm_min
    assert(fn(limits::max(), exp_denorm - exp_max - 1) == limits::denorm_min());
    // 0.625 * denorm_min, which becomes zero if 1.25 * denorm_min is rounded first
    assert(fn(T(5), exp_denorm - 3) == limits::denorm_min());
    assert(fn(T(-5), exp_denorm - 3) == -limits::denorm_min());
    // 1.5 * denorm_min and 2.5 * denorm_min are ties, which are rounded to even
    assert(fn(T(3), exp_denorm - 1) == T(2) * limits::denorm_min());
    assert(fn(T(5), exp_denorm - 1) == T(2) * limits::denorm_min());
  }

  { // zero keeps its sign, whatever the exponent
    assert(is_zero(fn(T(0), 5), false));
    assert(is_zero(fn(-T(0), -5), true));
    assert(is_zero(fn(T(0), INT_MAX), false));
    assert(is_zero(fn(-T(0), INT_MIN), true));
  }

  { // infinity and NaN
    assert(fn(limits::infinity(), 5) == limits::infinity());
    assert(fn(limits::infinity(), INT_MIN) == limits::infinity());
    assert(fn(-limits::infinity(), INT_MAX) == -limits::infinity());
    assert(cuda::std::isnan(fn(limits::quiet_NaN(), 5)));
    assert(cuda::std::isnan(fn(limits::quiet_NaN(), INT_MIN)));
  }
}

// gcc does not accept an overflow and nvcc does not accept an underflow to zero in a constant expression
template <class T, class Fn>
TEST_FUNC void test_out_of_range(Fn fn)
{
  using limits = cuda::std::numeric_limits<T>;

  constexpr int exp_denorm = limits::min_exponent - limits::digits;
  constexpr int exp_max    = limits::max_exponent - 1;

  { // overflow
    assert(fn(T(1), exp_max + 1) == limits::infinity());
    assert(fn(limits::max(), 1) == limits::infinity());
    assert(fn(-limits::max(), 1) == -limits::infinity());
    assert(fn(limits::denorm_min(), exp_max - exp_denorm + 1) == limits::infinity());
    assert(fn(limits::denorm_min(), INT_MAX) == limits::infinity());
    assert(fn(-limits::denorm_min(), INT_MAX) == -limits::infinity());
  }

  { // underflow
    // (0.5 - epsilon / 4) * denorm_min
    assert(is_zero(fn(limits::max(), exp_denorm - exp_max - 2), false));
    assert(is_zero(fn(limits::denorm_min(), -1), false));
    assert(is_zero(fn(-limits::denorm_min(), -2), true));
    assert(is_zero(fn(limits::max(), INT_MIN), false));
    assert(is_zero(fn(-limits::max(), INT_MIN), true));
  }
}

template <class T>
TEST_FUNC constexpr void test_signatures()
{
  using limits = cuda::std::numeric_limits<T>;
  using ret    = cuda::std::conditional_t<cuda::std::is_integral_v<T>, double, T>;

  static_assert(cuda::std::is_same_v<decltype(cuda::std::ldexp(T{}, int{})), ret>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::scalbn(T{}, int{})), ret>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::scalbln(T{}, long{})), ret>);
  static_assert(noexcept(cuda::std::ldexp(T{}, int{})));
  static_assert(noexcept(cuda::std::scalbn(T{}, int{})));
  static_assert(noexcept(cuda::std::scalbln(T{}, long{})));

  if constexpr (cuda::std::is_integral_v<T>)
  {
    assert(cuda::std::ldexp(T(3), 2) == 12.0);
    assert(cuda::std::scalbn(T(5), -1) == 2.5);
    assert(cuda::std::scalbln(T(1), -1074L) == cuda::std::numeric_limits<double>::denorm_min());
  }
  else
  { // an exponent of scalbln that does not fit into int
    assert(is_zero(cuda::std::scalbln(-T(0), LONG_MAX), true));
    assert(cuda::std::scalbln(limits::infinity(), LONG_MIN) == limits::infinity());
  }

  if constexpr (cuda::std::is_same_v<T, float>)
  {
    static_assert(cuda::std::is_same_v<decltype(cuda::std::ldexpf(T{}, int{})), T>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::scalbnf(T{}, int{})), T>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::scalblnf(T{}, long{})), T>);
    assert(cuda::std::ldexpf(T(5), -150) == T(2) * limits::denorm_min());
    assert(cuda::std::scalbnf(T(5), -150) == T(2) * limits::denorm_min());
    assert(cuda::std::scalblnf(T(5), -150L) == T(2) * limits::denorm_min());
  }
#if _CCCL_HAS_LONG_DOUBLE()
  else if constexpr (cuda::std::is_same_v<T, long double>)
  {
    static_assert(cuda::std::is_same_v<decltype(cuda::std::ldexpl(T{}, int{})), T>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::scalbnl(T{}, int{})), T>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::scalblnl(T{}, long{})), T>);
    assert(cuda::std::ldexpl(T(3), -1) == T(1.5));
    assert(cuda::std::scalbnl(T(3), -1) == T(1.5));
    assert(cuda::std::scalblnl(T(3), -1L) == T(1.5));
  }
#endif // _CCCL_HAS_LONG_DOUBLE()
}

struct converts_to_double
{
  TEST_FUNC constexpr operator double() const
  {
    return 3.0;
  }
};

// the functions are overloaded for the floating point types, so an argument that converts to one of them is accepted
TEST_FUNC constexpr void test_implicit_conversion()
{
  static_assert(cuda::std::is_same_v<decltype(cuda::std::ldexp(converts_to_double{}, int{})), double>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::scalbn(converts_to_double{}, int{})), double>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::scalbln(converts_to_double{}, long{})), double>);
  assert(cuda::std::ldexp(converts_to_double{}, 2) == 12.0);
  assert(cuda::std::scalbn(converts_to_double{}, -1) == 1.5);
  assert(cuda::std::scalbln(converts_to_double{}, 1L) == 6.0);
}

template <class T>
TEST_FUNC constexpr void test_type()
{
  test_signatures<T>();
  test_finite<T>(ldexp_fn{});
  test_finite<T>(scalbn_fn{});
  test_finite<T>(scalbln_fn{});
}

TEST_FUNC constexpr bool test()
{
  test_type<float>();
  test_type<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test_type<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()
  test_signatures<int>();
  test_signatures<unsigned short>();
  test_implicit_conversion();

  return true;
}

template <class T>
TEST_FUNC void test_type_out_of_range()
{
  using limits = cuda::std::numeric_limits<T>;

  test_out_of_range<T>(ldexp_fn{});
  test_out_of_range<T>(scalbn_fn{});
  test_out_of_range<T>(scalbln_fn{});

  // an exponent of scalbln that does not fit into int
  assert(cuda::std::scalbln(limits::denorm_min(), LONG_MAX) == limits::infinity());
  assert(is_zero(cuda::std::scalbln(-limits::max(), LONG_MIN), true));
}

int main(int, char**)
{
  test();
  test_type_out_of_range<float>();
  test_type_out_of_range<double>();
#if _CCCL_HAS_LONG_DOUBLE()
  test_type_out_of_range<long double>();
#endif // _CCCL_HAS_LONG_DOUBLE()

  static_assert(test());

  return 0;
}
