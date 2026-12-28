// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: the error-free transformations of limbs.
//
//  two_sum, fast_two_sum, two_prod, two_sum_scaled and fast_two_fma take float or
//  double limbs and return one rounded operation in hi() and its rounding error in
//  lo(). For both limb types: hi() is the operation rounded once, the pair is
//  normalized, and hi() + lo() is the exact result, checked on an expansion built
//  from plain arithmetic (for fast_two_fma, whose lo() is rounded, within u * |lo()|
//  and exact where the error fits one limb; that lo() can reach half a unit in the
//  last place of hi(), the bound of a normalized pair, where hi() + lo() is a tie).
//  fast_two_sum equals two_sum wherever its precondition holds, subnormal operands
//  included, two_sum_scaled equals two_sum of a and the exact m * b, and the low
//  addition built from it has the bits of operator+ of the low type and of
//  cuda::add_scaled.
//
//  Where the suite is built with the CCCL assertions, which is the default, every call
//  below also passes the precondition check of its function; the eft_*.runfail.cpp
//  tests cover the calls that must not.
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

// a + b = s + e exactly, in plain arithmetic.
template <typename T>
TEST_HOST_DEVICE_FUNC T ref_two_sum(T a, T b, T& e)
{
  T s  = a + b;
  T bp = s - a;
  T ap = s - bp;
  e    = (a - ap) + (b - bp);
  return s;
}

// a * b rounded once. A plain product whose result is then added may be contracted into an
// fma, which rounds the sum instead.
template <typename T>
TEST_HOST_DEVICE_FUNC T product(T a, T b)
{
  return cuda::std::fma(a, b, T(0));
}

// a * b = p + e exactly.
template <typename T>
TEST_HOST_DEVICE_FUNC T ref_two_prod(T a, T b, T& e)
{
  T p = product(a, b);
  e   = cuda::std::fma(a, b, -p);
  return p;
}

// An exact sum of terms, kept as a nonoverlapping expansion.
template <typename T>
struct expansion
{
  static constexpr int capacity = 128;
  T comp[capacity];
  int n = 0;

  TEST_HOST_DEVICE_FUNC void add(T t)
  {
    int m = 0;
    for (int i = 0; i < n; ++i)
    {
      T e;
      t = ref_two_sum(t, comp[i], e);
      if (e != T(0))
      {
        comp[m++] = e;
      }
    }
    if (t != T(0))
    {
      assert(m < capacity);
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

// The same limbs, whatever the accuracy tags.
template <typename P, typename Q>
TEST_HOST_DEVICE_FUNC bool same(const P& a, const Q& b)
{
  return a.hi() == b.hi() && a.lo() == b.lo();
}

// hi + lo rounds to hi: the limbs do not overlap. This holds for a pair whose lo is the exact
// error of hi, and is stricter than the invariant |lo| <= ulp(hi) / 2 by the ties.
template <typename P>
TEST_HOST_DEVICE_FUNC bool normalized(const P& a)
{
  return a.hi() + a.lo() == a.hi();
}

// |lo| is at most half a unit in the last place of hi, the bound itself included: the invariant
// of a normalized pair. A lo that was rounded can sit on the bound, where hi + lo is a tie
// that rounds to the neighbor of an odd hi.
template <typename P>
TEST_HOST_DEVICE_FUNC bool within_half_ulp(const P& a)
{
  using T = decltype(a.hi());
  if (a.hi() == T(0))
  {
    return a.lo() == T(0);
  }
  T half = cuda::std::ldexp(T(1), cuda::std::ilogb(a.hi()) - cuda::std::numeric_limits<T>::digits);
  return cuda::std::fabs(a.lo()) <= half;
}

// Deterministic generator of limbs.
template <typename T>
struct generator
{
  static constexpr int digits = cuda::std::numeric_limits<T>::digits;
  cuda::std::uint64_t state;

  TEST_HOST_DEVICE_FUNC double uniform()
  {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) * 0x1.0p-53;
  }
  // Uniform in [first, last].
  TEST_HOST_DEVICE_FUNC int integer(int first, int last)
  {
    return first + static_cast<int>(uniform() * (last - first + 1));
  }
  TEST_HOST_DEVICE_FUNC T sign()
  {
    return uniform() < 0.5 ? T(-1) : T(1);
  }
  // A significand in [1, 2) of at most `bits` bits; regime 1 puts it next to a binade
  // boundary, where sums and products round to a power of two.
  TEST_HOST_DEVICE_FUNC T significand(int regime, int bits = digits)
  {
    if (regime == 1)
    {
      double d = cuda::std::ldexp(1.0, -integer(1, bits - 1));
      return static_cast<T>(uniform() < 0.5 ? 1.0 + d : 2.0 - d);
    }
    double scale = cuda::std::ldexp(1.0, bits - 1);
    return static_cast<T>(1.0 + cuda::std::floor(uniform() * scale) / scale);
  }
  // +-significand * 2^e, with e uniform in [emin, emax].
  TEST_HOST_DEVICE_FUNC T value(int regime, int emin, int emax, int bits = digits)
  {
    return sign() * cuda::std::ldexp(significand(regime, bits), integer(emin, emax));
  }
};

// The functions exist for float and double limbs and for nothing else.
template <typename A, typename B>
using two_sum_t = decltype(cuda::two_sum(cuda::std::declval<A>(), cuda::std::declval<B>()));
template <typename A, typename B, typename = void>
inline constexpr bool has_two_sum = false;
template <typename A, typename B>
inline constexpr bool has_two_sum<A, B, cuda::std::void_t<two_sum_t<A, B>>> = true;

template <typename A, typename B, typename C>
using fast_two_fma_t =
  decltype(cuda::fast_two_fma(cuda::std::declval<A>(), cuda::std::declval<B>(), cuda::std::declval<C>()));
template <typename A, typename B, typename C, typename = void>
inline constexpr bool has_fast_two_fma = false;
template <typename A, typename B, typename C>
inline constexpr bool has_fast_two_fma<A, B, C, cuda::std::void_t<fast_two_fma_t<A, B, C>>> = true;

// The result is the pair of the limb type, at the default accuracy unless one is named.
template <typename T>
TEST_HOST_DEVICE_FUNC void test_signatures()
{
  using acc = cuda::fpmp2_accuracy;
  T a       = T(1);
  static_assert(cuda::std::is_same_v<decltype(cuda::two_sum(a, a)), cuda::fpmp2<T, acc::def>>);
  static_assert(cuda::std::is_same_v<decltype(cuda::fast_two_sum(a, a)), cuda::fpmp2<T, acc::def>>);
  static_assert(cuda::std::is_same_v<decltype(cuda::two_prod(a, a)), cuda::fpmp2<T, acc::def>>);
  static_assert(cuda::std::is_same_v<decltype(cuda::two_sum_scaled(a, a, a)), cuda::fpmp2<T, acc::def>>);
  static_assert(cuda::std::is_same_v<decltype(cuda::fast_two_fma(a, a, a)), cuda::fpmp2<T, acc::def>>);

  static_assert(cuda::std::is_same_v<decltype(cuda::two_sum<acc::low>(a, a)), cuda::fpmp2<T, acc::low>>);
  static_assert(cuda::std::is_same_v<decltype(cuda::fast_two_sum<acc::mid>(a, a)), cuda::fpmp2<T, acc::mid>>);
  static_assert(cuda::std::is_same_v<decltype(cuda::two_prod<acc::high>(a, a)), cuda::fpmp2<T, acc::high>>);
  static_assert(cuda::std::is_same_v<decltype(cuda::two_sum_scaled<acc::low>(a, a, a)), cuda::fpmp2<T, acc::low>>);
  static_assert(cuda::std::is_same_v<decltype(cuda::fast_two_fma<acc::high>(a, a, a)), cuda::fpmp2<T, acc::high>>);

  static_assert(noexcept(cuda::two_sum(a, a)));
  static_assert(noexcept(cuda::fast_two_sum(a, a)));
  static_assert(noexcept(cuda::two_prod(a, a)));
  static_assert(noexcept(cuda::two_sum_scaled(a, a, a)));
  static_assert(noexcept(cuda::fast_two_fma(a, a, a)));

  // The tag only names the type: the limbs are the same at every level.
  T b = T(1) + cuda::std::ldexp(T(1), 1 - cuda::std::numeric_limits<T>::digits);
  assert(same(cuda::two_prod<acc::low>(b, b), cuda::two_prod(b, b)));
  assert(same(cuda::two_prod<acc::high>(b, b), cuda::two_prod(b, b)));
  assert(same(cuda::two_sum<acc::low>(a, b), cuda::two_sum<acc::mid>(a, b)));
}

static_assert(has_two_sum<float, float>);
static_assert(has_two_sum<double, double>);
static_assert(has_two_sum<const float&, float>);
// Limbs of two types, integers and pairs are not converted.
static_assert(!has_two_sum<float, double>);
static_assert(!has_two_sum<double, float>);
static_assert(!has_two_sum<int, int>);
static_assert(!has_two_sum<float, int>);
static_assert(!has_two_sum<cuda::fp32mp2, cuda::fp32mp2>);
static_assert(has_fast_two_fma<double, double, double>);
static_assert(!has_fast_two_fma<float, float, double>);
static_assert(!has_fast_two_fma<float, float, int>);

template <typename T>
TEST_HOST_DEVICE_FUNC void check_two_sum(T a, T b)
{
  auto r = cuda::two_sum(a, b);
  assert(r.hi() == a + b);
  assert(normalized(r));
  expansion<T> error;
  error.add(r.hi());
  error.add(r.lo());
  error.add(-a);
  error.add(-b);
  assert(error.n == 0);
  assert(same(r, cuda::two_sum(b, a)));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    // The operands are close enough for a double to hold their sum.
    assert(static_cast<double>(r.hi()) + static_cast<double>(r.lo())
           == static_cast<double>(a) + static_cast<double>(b));
  }
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test_two_sum()
{
  generator<T> gen{12345};
  for (int regime = 0; regime < 2; ++regime)
  {
    for (int i = 0; i < 512; ++i)
    {
      int ea = gen.integer(-12, 12);
      T a    = gen.value(regime, ea, ea);
      T b    = gen.value(regime, -12, 12);
      check_two_sum(a, b);
      // A term below half a unit in the last place of a: the sum is a, and the term the error.
      T c = gen.value(regime, ea - generator<T>::digits - 2, ea - generator<T>::digits - 2);
      check_two_sum(a, c);
      assert(same(cuda::two_sum(a, c), cuda::fpmp2<T>(a, c)));
      // Cancellation.
      assert(same(cuda::two_sum(a, -a), cuda::fpmp2<T>(T(0), T(0))));
      assert(same(cuda::two_sum(a, T(0)), cuda::fpmp2<T>(a, T(0))));
    }
  }
  assert(same(cuda::two_sum(T(0), T(0)), cuda::fpmp2<T>(T(0), T(0))));
}

// fast_two_sum of operands that meet its precondition is two_sum.
template <typename T>
TEST_HOST_DEVICE_FUNC void check_fast_two_sum(T a, T b)
{
  auto r = cuda::fast_two_sum(a, b);
  assert(same(r, cuda::two_sum(a, b)));
  assert(normalized(r));
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test_fast_two_sum()
{
  generator<T> gen{2468};
  for (int regime = 0; regime < 2; ++regime)
  {
    for (int i = 0; i < 512; ++i)
    {
      int ea = gen.integer(-12, 12);
      T a    = gen.value(regime, ea, ea);
      T b    = gen.value(regime, -12, 12);
      // The larger magnitude first.
      if (cuda::std::fabs(a) < cuda::std::fabs(b))
      {
        check_fast_two_sum(b, a);
      }
      else
      {
        check_fast_two_sum(a, b);
      }
      // Equal exponents are enough: the smaller magnitude may come first.
      T c = gen.value(regime, ea, ea);
      check_fast_two_sum(a, c);
      check_fast_two_sum(c, a);
      // A zero comes first before anything.
      check_fast_two_sum(T(0), a);
      check_fast_two_sum(-T(0), a);
      check_fast_two_sum(a, T(0));
    }
  }

#if !TEST_HAS_CUDA_FAST_MATH
  // Subnormal numbers have the exponent of the smallest normal one, so two of them come in
  // either order, and so do a subnormal number and one of the first normal binade.
  // --use_fast_math flushes float subnormals to zero on the device (FTZ), where the sums below
  // would only be checked as far as the compiler folds them, so they are left to the IEEE build.
  T tiny = cuda::std::numeric_limits<T>::denorm_min();
  T low  = cuda::std::numeric_limits<T>::min();
  check_fast_two_sum(tiny, T(3) * tiny);
  check_fast_two_sum(T(3) * tiny, tiny);
  check_fast_two_sum(T(5) * tiny, low);
  check_fast_two_sum(T(5) * tiny, T(1.5) * low);
  // (2^digits + 1) * tiny, halfway between two numbers of the second normal binade.
  T below = T(2) * low - tiny;
  check_fast_two_sum(T(2) * tiny, below);
  assert(same(cuda::fast_two_sum(T(2) * tiny, below), cuda::fpmp2<T>(T(2) * low, tiny)));
#endif // !TEST_HAS_CUDA_FAST_MATH
}

template <typename T>
TEST_HOST_DEVICE_FUNC void check_two_prod(T a, T b)
{
  auto r = cuda::two_prod(a, b);
  T p    = product(a, b);
  assert(r.hi() == p);
  assert(r.lo() == cuda::std::fma(a, b, -p));
  assert(normalized(r));
  assert(same(r, cuda::two_prod(b, a)));
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    // A double holds the product of two floats.
    double exact = static_cast<double>(a) * static_cast<double>(b);
    assert(static_cast<double>(r.hi()) + static_cast<double>(r.lo()) == exact);
    assert(r.hi() == static_cast<float>(exact));
  }
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test_two_prod()
{
  generator<T> gen{13579};
  for (int regime = 0; regime < 2; ++regime)
  {
    for (int i = 0; i < 512; ++i)
    {
      T a = gen.value(regime, -12, 12);
      T b = gen.value(regime, -12, 12);
      check_two_prod(a, b);
      assert(same(cuda::two_prod(a, T(0)), cuda::fpmp2<T>(T(0), T(0))));
      // A power of two only moves the exponent.
      assert(same(cuda::two_prod(a, T(-0.25)), cuda::fpmp2<T>(T(-0.25) * a, T(0))));
    }
  }

  // (1 + s * 2^-i) * (1 + 2^-j) = 1 + s * 2^-i + 2^-j + s * 2^-(i + j), four terms known
  // without a product.
  for (int i = 1; i < generator<T>::digits; ++i)
  {
    for (int j = 1; j < generator<T>::digits; ++j)
    {
      for (int negative = 0; negative < 2; ++negative)
      {
        T s    = negative ? T(-1) : T(1);
        T di   = s * cuda::std::ldexp(T(1), -i);
        T dj   = cuda::std::ldexp(T(1), -j);
        auto r = cuda::two_prod(T(1) + di, T(1) + dj);
        expansion<T> error;
        error.add(r.hi());
        error.add(r.lo());
        error.add(T(-1));
        error.add(-di);
        error.add(-dj);
        error.add(-s * cuda::std::ldexp(T(1), -i - j));
        assert(error.n == 0);
      }
    }
  }
}

// With an exact m * b, two_sum_scaled is two_sum of a and that product.
template <typename T>
TEST_HOST_DEVICE_FUNC void check_two_sum_scaled(T a, T b, T m)
{
  auto r = cuda::two_sum_scaled(a, b, m);
  T c    = product(m, b);
  assert(r.hi() == cuda::std::fma(b, m, a));
  assert(same(r, cuda::two_sum(a, c)));
  assert(normalized(r));
  expansion<T> error;
  error.add(r.hi());
  error.add(r.lo());
  error.add(-a);
  error.add(-c);
  assert(error.n == 0);
}

// The accumulation two_sum_scaled is meant for, written out: x + m * y at low accuracy, the
// multiplier in the place of a branch. cuda::add_scaled is the library's form of it.
template <typename P, typename T>
TEST_HOST_DEVICE_FUNC P low_add_scaled(const P& x, const P& y, T m)
{
  auto t = cuda::two_sum_scaled(x.hi(), y.hi(), m);
  return P(t.hi(), t.lo() + cuda::std::fma(y.lo(), m, x.lo()));
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test_two_sum_scaled()
{
  using low = cuda::fpmp2<T, cuda::fpmp2_accuracy::low>;
  generator<T> gen{424242};
  T multipliers[] = {T(0), T(1), T(-1), T(2), T(-2), T(0.5), T(-0.25), T(1024), T(0x1.0p-10)};
  for (int regime = 0; regime < 2; ++regime)
  {
    for (int i = 0; i < 256; ++i)
    {
      int ea = gen.integer(-12, 12);
      int eb = gen.integer(-12, 12);
      T a    = gen.value(regime, ea, ea);
      T b    = gen.value(regime, eb, eb);
      for (T m : multipliers)
      {
        check_two_sum_scaled(a, b, m);
      }
      assert(same(cuda::two_sum_scaled(a, b, T(1)), cuda::two_sum(a, b)));
      assert(same(cuda::two_sum_scaled(a, b, T(-1)), cuda::two_sum(a, -b)));
      assert(same(cuda::two_sum_scaled(a, b, T(0)), cuda::fpmp2<T>(a, T(0))));
      // A multiplier that is no power of two is exact on a b with few enough bits.
      T few = gen.value(regime, -12, 12, generator<T>::digits - 2);
      check_two_sum_scaled(a, few, T(3));
      check_two_sum_scaled(a, few, T(-1.5));

      // x + m * y on pairs: the bits of the low addition for m == 1, of the low subtraction
      // for m == -1 and of the addition of 2 * y for m == 2, and x itself for m == 0.
      low x(a, gen.value(regime, ea - generator<T>::digits, ea - generator<T>::digits));
      low y(b, gen.value(regime, eb - generator<T>::digits, eb - generator<T>::digits));
      assert(same(low_add_scaled(x, y, T(1)), x + y));
      assert(same(low_add_scaled(x, y, T(-1)), x - y));
      assert(same(low_add_scaled(x, y, T(2)), x + low(T(2) * y.hi(), T(2) * y.lo())));
      assert(same(low_add_scaled(x, y, T(0)), x));
      for (T m : multipliers)
      {
        assert(same(low_add_scaled(x, y, m), cuda::add_scaled(x, y, m)));
      }
    }
  }
}

// hi is the fma, and lo its error rounded once: exactly the error where `exact` says that
// one limb holds it, and within u * |lo| of it otherwise.
template <typename T>
TEST_HOST_DEVICE_FUNC void check_fast_two_fma(T x, T y, T s, bool exact)
{
  auto r = cuda::fast_two_fma(x, y, s);
  assert(r.hi() == cuda::std::fma(x, y, s));
  assert(within_half_ulp(r));
  T e;
  T p = ref_two_prod(x, y, e);
  expansion<T> error;
  error.add(r.hi());
  error.add(r.lo());
  error.add(-s);
  error.add(-p);
  error.add(-e);
  if (exact)
  {
    assert(error.n == 0);
  }
  else
  {
    T tol = T(1) + T(64) * unit_roundoff<T>();
    assert(cuda::std::fabs(error.value()) <= unit_roundoff<T>() * cuda::std::fabs(r.lo()) * tol);
  }
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test_fast_two_fma()
{
  generator<T> gen{97531};
  for (int regime = 0; regime < 2; ++regime)
  {
    for (int i = 0; i < 512; ++i)
    {
      int es = gen.integer(-8, 8);
      T s    = gen.value(regime, es, es);
      // A product of at most |s| / 2, down to far below the last place of s.
      {
        int ex = gen.integer(-8, 8);
        int ey = es - 3 - ex - gen.integer(0, 2 * generator<T>::digits);
        check_fast_two_fma(gen.value(regime, ex, ex), gen.value(regime, ey, ey), s, false);
      }
      // Factors of 8 bits whose product is at least 2^-20 of |s|: one limb holds the error.
      {
        int ex = gen.integer(-8, 8);
        int ey = es - 3 - ex - gen.integer(0, 17);
        check_fast_two_fma(gen.value(regime, ex, ex, 8), gen.value(regime, ey, ey, 8), s, true);
      }
      // A product of up to 0.49 * |s|, of either sign: the sum leaves the binade of s on
      // both sides and stays within a factor of two of it.
      {
        T x = s * static_cast<T>(0.49 * (2.0 * gen.uniform() - 1.0));
        T y = static_cast<T>(0.75 + 0.25 * gen.uniform());
        check_fast_two_fma(x, y, s, false);
      }
      // Nothing to add to: the transformation of the product alone.
      {
        T x = gen.value(regime, -12, 12);
        T y = gen.value(regime, -12, 12);
        check_fast_two_fma(x, y, T(0), true);
        assert(same(cuda::fast_two_fma(x, y, T(0)), cuda::two_prod(x, y)));
        assert(same(cuda::fast_two_fma(T(0), y, s), cuda::fpmp2<T>(s, T(0))));
      }
    }
  }

  // An error that rounds onto half a unit in the last place of hi. The sum is a little above
  // 1 + 2^-24 and rounds to 1 + 2^-23; its error, just short of -2^-24, takes more than one
  // limb and rounds to -2^-24. A normalized pair allows that lo, and hi + lo is then a tie
  // that rounds to 1, not to hi.
  if constexpr (cuda::std::is_same_v<T, float>)
  {
    auto r = cuda::fast_two_fma(0x1.001p0f, 0x1.ffe002p-25f, 1.0f);
    assert(r.hi() == 0x1.000002p0f && r.lo() == -0x1.0p-24f);
    assert(!normalized(r) && within_half_ulp(r));
    check_fast_two_fma(0x1.001p0f, 0x1.ffe002p-25f, 1.0f, false);
  }
}

// The accumulation fast_two_fma is meant for: a seed above every partial sum keeps the
// accumulator in one binade, and the errors are summed on the side. The sum of products is
// then right to the square of the unit roundoff, where a single limb stops at the first power.
template <typename T>
TEST_HOST_DEVICE_FUNC void test_fused_accumulation()
{
  constexpr int count = 64;
  generator<T> gen{31337};
  // Each product is below 4 in magnitude, so the partial sums stay within 256 of the seed,
  // 1.5 * 2^10, and with it in [2^10, 2^11).
  T seed = T(1536);
  T acc  = seed;
  T tail = T(0);
  expansion<T> exact;
  for (int i = 0; i < count; ++i)
  {
    T x    = gen.value(i % 2, -4, 0);
    T y    = gen.value(i % 2, -4, 0);
    auto r = cuda::fast_two_fma(x, y, acc);
    acc    = r.hi();
    tail += r.lo();
    T e;
    T p = ref_two_prod(x, y, e);
    exact.add(p);
    exact.add(e);
  }
  // The sum of the products is (acc - seed) + tail.
  expansion<T> difference = exact;
  difference.add(seed);
  difference.add(-acc);
  difference.add(-tail);
  // Each lo is at most u * 1024 and wrong by at most u times itself, and each addition into
  // the tail rounds a partial sum of at most count such terms: count * (count + 1) * u^2 * 1024
  // in all, taken with a factor of two to spare.
  T u     = unit_roundoff<T>();
  T bound = T(count) * T(count + 1) * u * u * T(2048);
  assert(cuda::std::fabs(difference.value()) <= bound);
}

// Operands that are not finite give a result that is not finite, and no precondition is
// reported for them; neither is one for a result that overflows.
template <typename T>
TEST_HOST_DEVICE_FUNC void test_special_values()
{
  T inf = cuda::std::numeric_limits<T>::infinity();
  T nan = cuda::std::numeric_limits<T>::quiet_NaN();
  T big = cuda::std::numeric_limits<T>::max();

  assert(cuda::std::isinf(cuda::two_sum(inf, T(1)).hi()));
  assert(cuda::std::isnan(cuda::two_sum(inf, T(1)).lo()));
  assert(cuda::std::isnan(cuda::two_sum(T(1), nan).hi()));
  assert(cuda::std::isinf(cuda::fast_two_sum(T(1), inf).hi()));
  assert(cuda::std::isnan(cuda::fast_two_sum(T(1), inf).lo()));
  assert(cuda::std::isnan(cuda::fast_two_sum(T(1), nan).hi()));
  assert(cuda::std::isinf(cuda::two_prod(inf, T(2)).hi()));
  assert(cuda::std::isnan(cuda::two_prod(nan, T(2)).hi()));
  // A zero multiplier masks a finite b only.
  assert(cuda::std::isnan(cuda::two_sum_scaled(T(1), inf, T(0)).hi()));
  assert(cuda::std::isnan(cuda::two_sum_scaled(T(1), T(3), nan).hi()));
  assert(cuda::std::isinf(cuda::two_sum_scaled(inf, T(0.1), T(3)).hi()));
  assert(cuda::std::isinf(cuda::fast_two_fma(T(2), T(3), inf).hi()));
  assert(cuda::std::isnan(cuda::fast_two_fma(nan, T(3), T(1)).hi()));
  assert(cuda::std::isinf(cuda::fast_two_fma(inf, T(3), T(1)).hi()));

  assert(cuda::std::isinf(cuda::two_sum(big, big).hi()));
  assert(!cuda::std::isfinite(cuda::two_sum(big, big).lo()));
  assert(cuda::std::isinf(cuda::fast_two_sum(big, big).hi()));
  assert(!cuda::std::isfinite(cuda::fast_two_sum(big, big).lo()));
  assert(cuda::std::isinf(cuda::two_prod(big, T(2)).hi()));
  assert(!cuda::std::isfinite(cuda::two_prod(big, T(2)).lo()));
  assert(cuda::std::isinf(cuda::two_sum_scaled(big, T(0.5) * big, T(2)).hi()));
  assert(!cuda::std::isfinite(cuda::two_sum_scaled(big, T(0.5) * big, T(2)).lo()));
  assert(cuda::std::isinf(cuda::fast_two_fma(big, T(2), big).hi()));
  assert(!cuda::std::isfinite(cuda::fast_two_fma(big, T(2), big).lo()));
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test()
{
  test_signatures<T>();
  test_two_sum<T>();
  test_fast_two_sum<T>();
  test_two_prod<T>();
  test_two_sum_scaled<T>();
  test_fast_two_fma<T>();
  test_fused_accumulation<T>();
  test_special_values<T>();
}

int main(int, char**)
{
  test<float>();
  test<double>();
  return 0;
}
