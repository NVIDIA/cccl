// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: arithmetic between a pair and a scalar that one limb holds exactly.
//
//  At every accuracy level: x + c and x * c within 2u^2 of the exact result,
//  x + c and x / c equal to the pair operation with c promoted, x * y within
//  its documented bound (6u^2 at low and mid, 5u^2 at high), and the compound forms
//  and integer scalars equal to the operators. A scalar of a wider type (double
//  next to a float limb, a 32- or 64-bit integer) whose value fits one limb gives
//  the result of the limb-typed scalar, or for a product that of the promoted pair
//  where the compiler does not know the value; any other gives the promoted pair's.
//
//  add_scaled(x, y, m), x + m * y for a multiplier whose products are exact, has
//  at every level the bits of the addition of x and the pair (m * y.hi, m * y.lo):
//  those of x + y for m == 1, of x - y for m == -1, and x for m == 0.
//
//  scale_exact(x, m), m * x for such a multiplier, is the pair (m * x.hi, m * x.lo)
//  at every level. For a multiplier of 0, +-1 or another power of two that is the
//  bits of x * m for an x whose hi is hi + lo rounded, as after any mid or high
//  operation, and the limbs as they are, not renormalized, for any other x: one whose
//  limbs overlap, or a normalized one on the half-ulp tie that rounds away from hi. A
//  multiplier of another kind whose products are exact scales the value exactly too,
//  but can leave the limbs of a normalized x overlapping.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

// a + b = s + e exactly.
template <typename T>
TEST_HOST_DEVICE_FUNC T two_sum(T a, T b, T& e)
{
  T s  = a + b;
  T ap = s - b;
  T bp = s - ap;
  e    = (a - ap) + (b - bp);
  return s;
}

// a * b = p + e exactly.
template <typename T>
TEST_HOST_DEVICE_FUNC T two_prod(T a, T b, T& e)
{
  T p = a * b;
  e   = cuda::std::fma(a, b, -p);
  return p;
}

// An exact sum of up to 16 terms, kept as a nonoverlapping expansion.
template <typename T>
struct expansion
{
  T comp[16];
  int n = 0;

  TEST_HOST_DEVICE_FUNC void add(T t)
  {
    int m = 0;
    for (int i = 0; i < n; ++i)
    {
      T e;
      t = two_sum(t, comp[i], e);
      if (e != T(0))
      {
        comp[m++] = e;
      }
    }
    if (t != T(0))
    {
      comp[m++] = t;
    }
    n = m;
  }
  // Components are in increasing magnitude, so this is accurate to a few units of the
  // last place of the result.
  TEST_HOST_DEVICE_FUNC T value() const
  {
    T s = T(0);
    for (int i = 0; i < n; ++i)
    {
      s += comp[i];
    }
    return s;
  }
};

template <typename T>
TEST_HOST_DEVICE_FUNC T unit_roundoff()
{
  return cuda::std::ldexp(T(1), -cuda::std::numeric_limits<T>::digits);
}

// Deterministic generator of normalized pairs and scalars.
template <typename T>
struct generator
{
  cuda::std::uint64_t state;

  TEST_HOST_DEVICE_FUNC double uniform()
  {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) * 0x1.0p-53;
  }
  TEST_HOST_DEVICE_FUNC T sign()
  {
    return uniform() < 0.5 ? T(-1) : T(1);
  }
  // Significand in [1, 2); regime 2 concentrates near the binade boundaries.
  TEST_HOST_DEVICE_FUNC T significand(int regime)
  {
    if (regime == 2)
    {
      double d = cuda::std::ldexp(uniform(), -static_cast<int>(uniform() * cuda::std::numeric_limits<T>::digits) - 1);
      T m      = static_cast<T>(uniform() < 0.5 ? 1.0 + d : 2.0 - d);
      return m < T(2) ? m : T(1);
    }
    T m = static_cast<T>(1.0 + uniform());
    return m < T(2) ? m : T(1);
  }
  TEST_HOST_DEVICE_FUNC T scalar(int regime)
  {
    return sign() * cuda::std::ldexp(significand(regime), static_cast<int>(uniform() * 9) - 4);
  }
  // Regime 0 draws the low limb uniformly; regimes 1 and 2 near its largest magnitude.
  TEST_HOST_DEVICE_FUNC void pair(int regime, T& hi, T& lo)
  {
    int e = static_cast<int>(uniform() * 9) - 4;
    hi    = sign() * cuda::std::ldexp(significand(regime), e);
    T r   = static_cast<T>(regime == 0 ? uniform() : 1.0 - cuda::std::ldexp(uniform(), -8));
    lo    = sign() * cuda::std::ldexp(r, e - cuda::std::numeric_limits<T>::digits);
    T s   = hi + lo;
    lo    = lo - (s - hi);
    hi    = s;
  }
};

template <typename T>
TEST_HOST_DEVICE_FUNC T relative_error(const expansion<T>& error, const expansion<T>& exact)
{
  return cuda::std::fabs(error.value()) / cuda::std::fabs(exact.value());
}

// x * c within 2u^2 of the exact product.
template <typename P, typename T>
TEST_HOST_DEVICE_FUNC void check_scalar_product(const P& x, T c)
{
  const T u2  = unit_roundoff<T>() * unit_roundoff<T>();
  const T tol = T(1) + T(64) * unit_roundoff<T>();
  const P r   = x * c;
  expansion<T> exact, error;
  T e1, e2;
  const T p1 = two_prod(x.hi(), c, e1);
  const T p2 = two_prod(x.lo(), c, e2);
  exact.add(p1);
  exact.add(e1);
  exact.add(p2);
  exact.add(e2);
  error.add(r.hi());
  error.add(r.lo());
  error.add(-p1);
  error.add(-e1);
  error.add(-p2);
  error.add(-e2);
  assert(relative_error(error, exact) <= T(2) * u2 * tol);
}

template <typename P>
TEST_HOST_DEVICE_FUNC void test_accuracy()
{
  using T     = decltype(P{}.hi());
  const T u2  = unit_roundoff<T>() * unit_roundoff<T>();
  const T tol = T(1) + T(64) * unit_roundoff<T>();
  // Operands on which promoting c to the pair errs by 2.9u^2.
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    check_scalar_product(P(0x1.03e8fcp+0f, -0x1.ffc7b8p-25f), 0x1.02f33ap+0f);
  }
  else
  {
    check_scalar_product(P(0x1.007a6d0ffa6e7p+0, -0x1.fee1ab634ap-54), 0x1.059a003e98835p+0);
  }
  generator<T> gen{12345};
  for (int regime = 0; regime < 3; ++regime)
  {
    for (int i = 0; i < 512; ++i)
    {
      T xh, xl, yh, yl;
      gen.pair(regime, xh, xl);
      gen.pair(regime, yh, yl);
      const T c = gen.scalar(regime);
      const P x(xh, xl);
      const P y(yh, yl);

      // x + c: within 2u^2 of the exact sum, and equal to the promoted pair addition.
      {
        const P r = x + c;
        expansion<T> exact, error;
        exact.add(xh);
        exact.add(xl);
        exact.add(c);
        error.add(r.hi());
        error.add(r.lo());
        error.add(-xh);
        error.add(-xl);
        error.add(-c);
        if (exact.n == 0)
        {
          assert(error.n == 0);
        }
        else
        {
          assert(relative_error(error, exact) <= T(2) * u2 * tol);
        }
        const P promoted = x + P(c);
        assert(r.hi() == promoted.hi() && r.lo() == promoted.lo());
      }
      // x - c and c - x: within 2u^2 of the exact difference, computed independently.
      for (int order = 0; order < 2; ++order)
      {
        const P r    = order == 0 ? x - c : c - x;
        const T sign = order == 0 ? T(1) : T(-1);
        expansion<T> exact, error;
        exact.add(sign * xh);
        exact.add(sign * xl);
        exact.add(-sign * c);
        error.add(r.hi());
        error.add(r.lo());
        error.add(-sign * xh);
        error.add(-sign * xl);
        error.add(sign * c);
        if (exact.n == 0)
        {
          assert(error.n == 0);
        }
        else
        {
          assert(relative_error(error, exact) <= T(2) * u2 * tol);
        }
      }
      check_scalar_product(x, c);
      // x / c: the promoted pair division without the term on the divisor's zero low limb.
      {
        const P r        = x / c;
        const P promoted = x / P(c);
        assert(r.hi() == promoted.hi() && r.lo() == promoted.lo());
      }
      // x * y: within its documented bound, 6u^2 at low and mid and 5u^2 at high.
      {
        const P r = x * y;
        expansion<T> exact, error;
        T e[4];
        T p[4] = {two_prod(xh, yh, e[0]), two_prod(xh, yl, e[1]), two_prod(xl, yh, e[2]), two_prod(xl, yl, e[3])};
        error.add(r.hi());
        error.add(r.lo());
        for (int k = 0; k < 4; ++k)
        {
          exact.add(p[k]);
          exact.add(e[k]);
          error.add(-p[k]);
          error.add(-e[k]);
        }
        const T bound = cuda::std::is_same_v<P, cuda::fpmp2<T, cuda::fpmp2_accuracy::high>> ? T(5) : T(6);
        assert(relative_error(error, exact) <= bound * u2 * tol);
      }
    }
  }
}

// Scalar-first subtraction on fixed operands with results computed by hand.
template <typename P>
TEST_HOST_DEVICE_FUNC void test_scalar_minus_pair()
{
  using T   = decltype(P{}.hi());
  const T u = unit_roundoff<T>();
  // 3 - (1 + u/2) = 2 - u/2: the high limb rounds to 2, and the low limb is exactly -u/2.
  {
    const P r = T(3) - P(T(1), u / T(2));
    expansion<T> error;
    error.add(r.hi());
    error.add(r.lo());
    error.add(T(-2));
    error.add(u / T(2));
    assert(error.n == 0);
    if (!cuda::std::is_same_v<P, cuda::fpmp2<T, cuda::fpmp2_accuracy::low>>)
    {
      assert(r.hi() == T(2) && r.lo() == -u / T(2));
    }
  }
  // A low limb of 4u overlaps a high limb of 1 (half its ulp is u): 3 - (1 + 4u) = 2 - 4u,
  // which one limb holds.
  {
    const P r = T(3) - P(T(1), T(4) * u);
    expansion<T> error;
    error.add(r.hi());
    error.add(r.lo());
    error.add(T(-2));
    error.add(T(4) * u);
    assert(error.n == 0);
  }
}

// The compound forms, both operand orders and the integer scalars reach the same kernels.
template <typename P>
TEST_HOST_DEVICE_FUNC void test_forms()
{
  using T = decltype(P{}.hi());
  generator<T> gen{777};
  for (int i = 0; i < 64; ++i)
  {
    T xh, xl;
    gen.pair(i % 3, xh, xl);
    const P x(xh, xl);
    const T c = gen.scalar(i % 3);

    const P sum = x + c;
    const P dif = x - c;
    const P rdf = c - x;
    const P prd = x * c;
    const P quo = x / c;
    assert((c + x).hi() == sum.hi() && (c + x).lo() == sum.lo());
    assert((c * x).hi() == prd.hi() && (c * x).lo() == prd.lo());
    assert(dif.hi() == (x + (-c)).hi() && dif.lo() == (x + (-c)).lo());
    assert(rdf.hi() == ((-x) + c).hi() && rdf.lo() == ((-x) + c).lo());

    P a = x;
    a += c;
    assert(a.hi() == sum.hi() && a.lo() == sum.lo());
    a = x;
    a -= c;
    assert(a.hi() == dif.hi() && a.lo() == dif.lo());
    a = x;
    a *= c;
    assert(a.hi() == prd.hi() && a.lo() == prd.lo());
    a = x;
    a /= c;
    assert(a.hi() == quo.hi() && a.lo() == quo.lo());

    // A 16-bit integer fits one limb of either element type.
    const cuda::std::int16_t k = static_cast<cuda::std::int16_t>(i - 32);
    assert((x * k).hi() == (x * static_cast<T>(k)).hi() && (x * k).lo() == (x * static_cast<T>(k)).lo());
    assert((x + k).hi() == (x + static_cast<T>(k)).hi() && (x + k).lo() == (x + static_cast<T>(k)).lo());
    a = x;
    a *= k;
    assert(a.hi() == (x * static_cast<T>(k)).hi() && a.lo() == (x * static_cast<T>(k)).lo());
  }

  // Increments go through the single-limb addition.
  P a(T(1.5), T(0));
  ++a;
  assert(a.hi() == T(2.5) && a.lo() == T(0));
  a--;
  assert(a.hi() == T(1.5) && a.lo() == T(0));
}

// The accuracy-selecting functions take the same kernels with a scalar operand.
template <typename P>
TEST_HOST_DEVICE_FUNC void test_accuracy_selecting()
{
  using T = decltype(P{}.hi());
  generator<T> gen{4242};
  T xh, xl;
  gen.pair(0, xh, xl);
  const P x(xh, xl);
  const T c = gen.scalar(0);

  const P m = cuda::mul<cuda::fpmp2_accuracy::high>(x, c);
  const P n = cuda::mul<cuda::fpmp2_accuracy::high>(c, x);
  assert(m.hi() == n.hi() && m.lo() == n.lo());
  const P s = cuda::sub<cuda::fpmp2_accuracy::low>(c, x);
  const P t = cuda::add<cuda::fpmp2_accuracy::low>(-x, c);
  assert(s.hi() == t.hi() && s.lo() == t.lo());
  const P d = cuda::div<cuda::fpmp2_accuracy::mid>(x, c);
  const P e = cuda::div<cuda::fpmp2_accuracy::mid>(x, P(c));
  assert(d.hi() == e.hi() && d.lo() == e.lo());
}

template <typename P>
TEST_HOST_DEVICE_FUNC bool same(const P& a, const P& b)
{
  return a.hi() == b.hi() && a.lo() == b.lo();
}

// A wide scalar whose value one limb holds. The single-limb kernels are taken where the
// compiler knows the value, which a test cannot tell. Sums, differences and quotients are
// the same either way; a product is the single-limb one or that of the promoted pair.
template <typename P, typename C>
TEST_HOST_DEVICE_FUNC void check_fits_limb(const P& x, C c)
{
  using T   = decltype(P{}.hi());
  using acc = cuda::fpmp2_accuracy;
  const T f = static_cast<T>(c);
  const P y(c);
  assert(same(x + c, x + f));
  assert(same(c + x, f + x));
  assert(same(x - c, x - f));
  assert(same(c - x, f - x));
  assert(same(x * c, x * f) || same(x * c, x * y));
  assert(same(c * x, x * c));
  assert(same(x / c, x / f));
  // A scalar dividend has no single-limb kernel.
  assert(same(c / x, y / x));
  assert(same(cuda::add<acc::high>(x, c), cuda::add<acc::high>(x, f)));
  assert(same(cuda::sub<acc::high>(c, x), cuda::sub<acc::high>(f, x)));
  assert(same(cuda::mul<acc::high>(c, x), cuda::mul<acc::high>(f, x))
         || same(cuda::mul<acc::high>(c, x), cuda::mul<acc::high>(y, x)));
  assert(same(cuda::div<acc::low>(x, c), cuda::div<acc::low>(x, f)));
  // The compound forms exist for the scalars the pair converts from implicitly.
  if constexpr (cuda::std::is_convertible_v<C, P>)
  {
    P a = x;
    a += c;
    assert(same(a, x + f));
    a = x;
    a -= c;
    assert(same(a, x - f));
    a = x;
    a *= c;
    assert(same(a, x * f) || same(a, x * y));
    a = x;
    a /= c;
    assert(same(a, x / f));
  }
}

// A wide scalar whose value needs both limbs is converted to the pair.
template <typename P, typename C>
TEST_HOST_DEVICE_FUNC void check_needs_pair(const P& x, C c)
{
  const P y(c);
  assert(same(x + c, x + y));
  assert(same(c + x, y + x));
  assert(same(x - c, x - y));
  assert(same(c - x, y - x));
  assert(same(x * c, x * y));
  assert(same(c * x, y * x));
  assert(same(x / c, x / y));
  assert(same(c / x, y / x));
  assert(same(cuda::mul<cuda::fpmp2_accuracy::high>(x, c), cuda::mul<cuda::fpmp2_accuracy::high>(x, y)));
  if constexpr (cuda::std::is_convertible_v<C, P>)
  {
    P a = x;
    a += c;
    assert(same(a, x + y));
    a = x;
    a *= c;
    assert(same(a, x * y));
  }
}

template <typename P>
TEST_HOST_DEVICE_FUNC void test_wide_scalars()
{
  using T = decltype(P{}.hi());
  generator<T> gen{2024};
  for (int i = 0; i < 48; ++i)
  {
    T xh, xl;
    gen.pair(i % 3, xh, xl);
    const P x(xh, xl);
    if constexpr (cuda::std::is_same_v<T, float>)
    {
      const double fits[]  = {2.0, -3.0, 0.5, 2.5, 16777215.0, 0x1.fffffep+60, 0x1.0p-60, gen.scalar(i % 3)};
      const double pairs[] = {0.1, -1.0 / 3.0, 1.0 + 0x1.0p-30, 16777217.0};
      for (const double c : fits)
      {
        check_fits_limb(x, c);
      }
      for (const double c : pairs)
      {
        check_needs_pair(x, c);
      }
      // The ends of the normal float range fit one limb; a value below it is converted.
      assert(same(x + 0x1.fffffep+127, x + 0x1.fffffep+127f));
      assert(same(x * 0x1.0p-126, x * 0x1.0p-126f));
      assert(same(x + 0x1.0p-130, x + P(0x1.0p-130)));
      const cuda::std::int32_t fits32[]  = {1, 2, -3, 1000, 16777216, -16777216};
      const cuda::std::int32_t pairs32[] = {16777217, -16777217, 2147483647, -2147483647 - 1};
      for (const cuda::std::int32_t c : fits32)
      {
        check_fits_limb(x, c);
        check_fits_limb(x, static_cast<cuda::std::int64_t>(c));
        if (c > 0)
        {
          check_fits_limb(x, static_cast<cuda::std::uint32_t>(c));
          check_fits_limb(x, static_cast<cuda::std::uint64_t>(c));
        }
      }
      for (const cuda::std::int32_t c : pairs32)
      {
        check_needs_pair(x, c);
        check_needs_pair(x, static_cast<cuda::std::int64_t>(c));
      }
      check_needs_pair(x, cuda::std::uint32_t{4294967295u});
      // 2^40 is a float, but past the magnitude one significand covers.
      check_needs_pair(x, cuda::std::int64_t{1} << 40);
    }
    else
    {
      constexpr cuda::std::int64_t two53 = cuda::std::int64_t{1} << 53;
      const cuda::std::int64_t fits64[]  = {1, 2, -3, 1000, two53, -two53};
      const cuda::std::int64_t pairs64[] = {two53 + 1, -two53 - 1, (cuda::std::int64_t{1} << 60) + 1};
      for (const cuda::std::int64_t c : fits64)
      {
        check_fits_limb(x, c);
        if (c > 0)
        {
          check_fits_limb(x, static_cast<cuda::std::uint64_t>(c));
        }
      }
      for (const cuda::std::int64_t c : pairs64)
      {
        check_needs_pair(x, c);
      }
    }
  }
}

// Literal scalars, the case the single-limb kernels are selected for at compile time.
template <typename P>
TEST_HOST_DEVICE_FUNC void test_literal_scalars()
{
  using T = decltype(P{}.hi());
  generator<T> gen{31337};
  for (int i = 0; i < 48; ++i)
  {
    T xh, xl;
    gen.pair(i % 3, xh, xl);
    const P x(xh, xl);
    assert(same(x + 2, x + T(2)));
    assert(same(2 + x, x + T(2)));
    assert(same(x - 3, x - T(3)));
    assert(same(1 - x, T(1) - x));
    assert(same(x / 4, x / T(4)));
    assert(same(x * 2, x * T(2)));
    assert(same(x * 3, x * T(3)) || same(x * 3, x * P(3)));
    assert(same(x + 2.0, x + T(2)));
    assert(same(x - 0.5, x - T(0.5)));
    assert(same(1.0 - x, T(1) - x));
    assert(same(x / 2.0, x / T(2)));
    assert(same(x * 0.5, x * T(0.5)));
    assert(same(x * 1.5, x * T(1.5)) || same(x * 1.5, x * P(1.5)));
    // 0.1 needs both limbs of a float pair; for a double pair it is the limb type.
    if constexpr (cuda::std::is_same_v<T, float>)
    {
      assert(same(x * 0.1, x * P(0.1)));
    }
    P a = x;
    a += 2;
    assert(same(a, x + T(2)));
    a = x;
    a *= 2;
    assert(same(a, x * T(2)));
  }
}

// add_scaled takes two pairs of one type and a multiplier that one limb holds exactly by its
// type: the limb type, a float next to a double limb, an integer no wider than a significand.
template <typename X, typename Y, typename M>
using add_scaled_t =
  decltype(cuda::add_scaled(cuda::std::declval<X>(), cuda::std::declval<Y>(), cuda::std::declval<M>()));
template <typename X, typename Y, typename M, typename = void>
inline constexpr bool has_add_scaled = false;
template <typename X, typename Y, typename M>
inline constexpr bool has_add_scaled<X, Y, M, cuda::std::void_t<add_scaled_t<X, Y, M>>> = true;

static_assert(has_add_scaled<cuda::fp32mp2, cuda::fp32mp2, float>);
static_assert(has_add_scaled<cuda::fp64mp2, cuda::fp64mp2, double>);
static_assert(has_add_scaled<cuda::fp64mp2, cuda::fp64mp2, float>);
static_assert(has_add_scaled<cuda::fp32mp2, cuda::fp32mp2, cuda::std::int16_t>);
static_assert(has_add_scaled<cuda::fp64mp2, cuda::fp64mp2, cuda::std::int32_t>);
static_assert(!has_add_scaled<cuda::fp32mp2, cuda::fp32mp2, double>);
static_assert(!has_add_scaled<cuda::fp32mp2, cuda::fp32mp2, cuda::std::int32_t>);
static_assert(!has_add_scaled<cuda::fp32mp2, cuda::fp32mp2, cuda::fp32mp2>);
// The pairs are of one type: neither the level nor the limb differs.
static_assert(!has_add_scaled<cuda::fp32mp2, cuda::fp32mp2_low, float>);
static_assert(!has_add_scaled<cuda::fp64mp2, cuda::fp32mp2, float>);
static_assert(!has_add_scaled<float, float, float>);

// x + m * y: at every level the bits of the addition of x and the exactly scaled y, in the
// form that names the level and in the one that takes it from the type.
template <typename P>
TEST_HOST_DEVICE_FUNC void test_add_scaled()
{
  using T   = decltype(P{}.hi());
  using acc = cuda::fpmp2_accuracy;
  static_assert(cuda::std::is_same_v<decltype(cuda::add_scaled(P{}, P{}, T(1))), P>);
  static_assert(cuda::std::is_same_v<decltype(cuda::add_scaled<acc::low>(P{}, P{}, T(1))), P>);
  static_assert(cuda::std::is_same_v<decltype(cuda::add_scaled<acc::high>(P{}, P{}, T(1))), P>);
  static_assert(noexcept(cuda::add_scaled(P{}, P{}, T(1))));
  static_assert(noexcept(cuda::add_scaled<acc::mid>(P{}, P{}, T(1))));

  generator<T> gen{8086};
  const T multipliers[] = {T(0), T(1), T(-1), T(2), T(-2), T(0.5), T(-0.25), T(1024), T(0x1.0p-10)};
  for (int i = 0; i < 192; ++i)
  {
    T xh, xl, yh, yl;
    gen.pair(i % 3, xh, xl);
    gen.pair(i % 3, yh, yl);
    const P x(xh, xl);
    const P y(yh, yl);
    for (const T m : multipliers)
    {
      const P scaled(m * yh, m * yl);
      assert(same(cuda::add_scaled(x, y, m), x + scaled));
      assert(same(cuda::add_scaled<acc::low>(x, y, m), cuda::add<acc::low>(x, scaled)));
      assert(same(cuda::add_scaled<acc::mid>(x, y, m), cuda::add<acc::mid>(x, scaled)));
      assert(same(cuda::add_scaled<acc::high>(x, y, m), cuda::add<acc::high>(x, scaled)));
    }
    // The addition, the subtraction, and a term left out: x is normalized, so the levels
    // that renormalize return it as it is.
    assert(same(cuda::add_scaled(x, y, T(1)), x + y));
    assert(same(cuda::add_scaled(x, y, T(-1)), x - y));
    assert(same(cuda::add_scaled(x, y, T(0)), x));
    // A multiplier of another type that one limb holds.
    assert(same(cuda::add_scaled(x, y, cuda::std::int16_t{-2}), cuda::add_scaled(x, y, T(-2))));
    assert(same(cuda::add_scaled(x, y, 0.5f), cuda::add_scaled(x, y, T(0.5))));
    // A multiplier that is no power of two, on a y of 12 bits, short enough for an exact product.
    const T few = gen.sign() * cuda::std::ldexp(static_cast<T>(1 + static_cast<int>(gen.uniform() * 4095.0)), -6);
    assert(same(cuda::add_scaled(x, P(few), T(3)), x + P(T(3) * few)));
  }

  // A zero multiplier leaves out a finite term only, and operands that are not finite are
  // not reported, whatever the multiplier: the result is not finite, as that of + is.
  const T inf = cuda::std::numeric_limits<T>::infinity();
  assert(cuda::std::isnan(cuda::add_scaled(P(T(1)), P(inf), T(0)).hi()));
  assert(!cuda::std::isfinite(cuda::add_scaled(P(inf), P(T(0.1)), T(3)).hi()));
  assert(!cuda::std::isfinite((P(inf) + P(T(0.1))).hi()));
}

// scale_exact takes a pair and a multiplier that one limb holds exactly by its type, as
// add_scaled does.
template <typename X, typename M>
using scale_exact_t = decltype(cuda::scale_exact(cuda::std::declval<X>(), cuda::std::declval<M>()));
template <typename X, typename M, typename = void>
inline constexpr bool has_scale_exact = false;
template <typename X, typename M>
inline constexpr bool has_scale_exact<X, M, cuda::std::void_t<scale_exact_t<X, M>>> = true;

static_assert(has_scale_exact<cuda::fp32mp2, float>);
static_assert(has_scale_exact<cuda::fp64mp2, double>);
static_assert(has_scale_exact<cuda::fp64mp2, float>);
static_assert(has_scale_exact<cuda::fp32mp2, cuda::std::int16_t>);
static_assert(has_scale_exact<cuda::fp64mp2, cuda::std::int32_t>);
static_assert(!has_scale_exact<cuda::fp32mp2, double>);
static_assert(!has_scale_exact<cuda::fp32mp2, cuda::std::int32_t>);
static_assert(!has_scale_exact<cuda::fp32mp2, cuda::fp32mp2>);
static_assert(!has_scale_exact<float, float>);

// m * x: the two limbs scaled and nothing else, whatever the level of the pair.
template <typename P>
TEST_HOST_DEVICE_FUNC void test_scale_exact()
{
  using T = decltype(P{}.hi());
  static_assert(cuda::std::is_same_v<decltype(cuda::scale_exact(P{}, T(1))), P>);
  static_assert(noexcept(cuda::scale_exact(P{}, T(1))));

  generator<T> gen{6502};
  const T multipliers[] = {T(0), T(1), T(-1), T(2), T(-2), T(0.5), T(-0.25), T(1024), T(0x1.0p-10)};
  for (int i = 0; i < 192; ++i)
  {
    T xh, xl, yh, yl;
    gen.pair(i % 3, xh, xl);
    gen.pair(i % 3, yh, yl);
    const P x(xh, xl);
    const P y(yh, yl);
    // Limbs that overlap: the low one is a few bits below the high one.
    const P raw(xh, gen.scalar(i % 3) * cuda::std::ldexp(xh, -12));
    for (const T m : multipliers)
    {
      const P r = cuda::scale_exact(x, m);
      assert(r.hi() == m * xh && r.lo() == m * xl);
      // x.hi is x.hi + x.lo rounded, as after any mid or high operation: the product by a
      // one-limb scalar has the same bits at every level.
      assert(same(r, x * m));
      // The limbs of raw stay as they are, where x * m renormalizes them unless the level is low.
      assert(same(cuda::scale_exact(raw, m), P(m * raw.hi(), m * raw.lo())));
      // What add_scaled adds.
      assert(same(cuda::add_scaled(x, y, m), x + cuda::scale_exact(y, m)));
    }
    // A term left out, kept, negated and doubled.
    assert(same(cuda::scale_exact(x, T(0)), P(T(0))));
    assert(same(cuda::scale_exact(x, T(1)), x));
    assert(same(cuda::scale_exact(x, T(-1)), -x));
    assert(same(cuda::scale_exact(x, T(2)), x + x));
    // A multiplier of another type that one limb holds.
    assert(same(cuda::scale_exact(x, cuda::std::int16_t{-2}), cuda::scale_exact(x, T(-2))));
    assert(same(cuda::scale_exact(x, 0.5f), cuda::scale_exact(x, T(0.5))));
    // A multiplier that is no power of two, on a pair of 12 bits, short enough for an exact product.
    const T few = gen.sign() * cuda::std::ldexp(static_cast<T>(1 + static_cast<int>(gen.uniform() * 4095.0)), -6);
    assert(same(cuda::scale_exact(P(few), T(3)), P(T(3) * few)));
  }

  // A multiplier whose products are exact but that is no power of two. The limbs are scaled
  // exactly, as for any multiplier that passes the check, but they do not stay normalized:
  // 1.5 * (1, 0.75 h) is (1.5, 1.125 h), h being half a unit in the last place of 1 and of 1.5.
  // Renormalized, the result is the product by a one-limb scalar, renormalized.
  {
    const T tail = T(1.5) * cuda::std::ldexp(T(1), -cuda::std::numeric_limits<T>::digits - 1);
    const P x(T(1), tail);
    assert(x.hi() + x.lo() == x.hi());
    const P r = cuda::scale_exact(x, T(1.5));
    assert(r.hi() == T(1.5) && r.lo() == T(1.5) * tail);
    assert(r.hi() + r.lo() != r.hi());
    assert(same(cuda::renormalize(r), cuda::renormalize(x * T(1.5))));
  }

  // A normalized pair on the tie: lo is exactly half a unit in the last place of an odd hi, so
  // hi + lo rounds to the neighbor of hi. fast_two_fma can return such a pair. scale_exact
  // keeps its limbs, as the product does at low; at mid and high the product renormalizes
  // them to the other pair of the same value, so the bits of the two differ there. The sums
  // are taken by renormalize, not written out: --use_fast_math may rewrite a plain one.
  {
    const T eps = cuda::std::numeric_limits<T>::epsilon();
    const P x(T(1) + eps, -eps / T(2));
    const P even(T(1), eps / T(2));
    assert(same(cuda::renormalize(x), even));
    const P r = cuda::scale_exact(x, T(1));
    assert(same(r, x));
    const P p = x * T(1);
    if (cuda::std::is_same_v<P, cuda::fpmp2<T, cuda::fpmp2_accuracy::low>>)
    {
      assert(same(p, r));
    }
    else
    {
      assert(same(p, even));
    }
    assert(same(cuda::renormalize(r), cuda::renormalize(p)));
  }

  // A zero multiplier zeroes a finite pair only, and an operand that is not finite is not
  // reported, whatever the multiplier.
  const T inf = cuda::std::numeric_limits<T>::infinity();
  assert(cuda::std::isnan(cuda::scale_exact(P(inf), T(0)).hi()));
  assert(cuda::std::isinf(cuda::scale_exact(P(inf), T(3)).hi()));
}

template <typename P>
TEST_HOST_DEVICE_FUNC void test_type()
{
  test_accuracy<P>();
  test_scalar_minus_pair<P>();
  test_forms<P>();
  test_accuracy_selecting<P>();
  test_wide_scalars<P>();
  test_literal_scalars<P>();
  test_add_scaled<P>();
  test_scale_exact<P>();
}

TEST_HOST_DEVICE_FUNC void test()
{
  test_type<cuda::fp32mp2_low>();
  test_type<cuda::fp32mp2_mid>();
  test_type<cuda::fp32mp2_high>();
  test_type<cuda::fp64mp2_low>();
  test_type<cuda::fp64mp2_mid>();
  test_type<cuda::fp64mp2_high>();
}

int main(int, char**)
{
  test();

  return 0;
}
