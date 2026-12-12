// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//===----------------------------------------------------------------------===//
//
//  Unit test: rounding corners of the double <-> fp32mp2 conversions, per
//  accuracy level.
//
//  fp32mp2_high (exact conversions):
//    fp32mp2 -> double is the correctly rounded value of hi + lo, what the FP64
//    sum (double) hi + (double) lo gives: ties included, and the binade below
//    a power-of-two head included ({1, -2^-53} is 1 - 2^-53).
//    double -> fp32mp2 stays finite for every finite double that rounds to a
//    finite float head: just below the float overflow threshold the head is
//    FLT_MAX and the tail +ulp/2. A double at or beyond the threshold converts
//    to {+-inf, +-0}, the infinities to {+-inf, +-0} and -0 to {-0, -0}. Below
//    the float range the head is the correctly rounded float denormal (what
//    the cast gives) with a zero tail, and the conversion back is exact. A
//    tail that is a float denormal is rounded once. The sign of a zero tail is
//    the head's on the integer path; the cast-based path that
//    CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP=0 selects does not fix it.
//
//  fp32mp2 (the default level) and fp32mp2_low (the fast conversions):
//    fp32mp2 -> double can be one double ulp off the correctly rounded value,
//    to either side, below a power-of-two head ({1, -2^-53} gives 1,
//    {1, -3 * 2^-53} gives 1 - 2^-51), and is exact otherwise.
//    double -> fp32mp2 gives {+-inf, 0} for the infinities and from 2^128 on,
//    -0 gives {-0, +0}, and a tail that is a float denormal can be one 2^-149
//    off. The doubles from 8 below the float overflow threshold up to 2^128,
//    where these levels give a tail that is not finite, are left out here.
//    The exact corners are reachable from these levels through fp32mp2_high:
//    a level change out of it copies the pair, and fp32mp2_high built from
//    the limbs of a pair converts it exactly.
//
//  In a constant expression the constructor from double uses the FP64 casts at
//  every level; static_asserts check that it stays usable there.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

#include <cuda/fpmp>
#include <cuda/std/bit>
#include <cuda/std/cassert>
#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include "test_macros.h"

TEST_HOST_DEVICE_FUNC double ref_to_double(float hi, float lo)
{
  return static_cast<double>(hi) + static_cast<double>(lo);
}

TEST_HOST_DEVICE_FUNC bool same_bits(double a, double b)
{
  return ::cuda::std::bit_cast<::cuda::std::uint64_t>(a) == ::cuda::std::bit_cast<::cuda::std::uint64_t>(b);
}

// The constructor from double is constexpr: it calls the conversion kernels at
// run time and uses plain FP64 casts during constant evaluation. A compiler
// without __builtin_is_constant_evaluated (GCC 7 and 8) cannot tell the two
// apart and takes the casts at run time as well, at every level. The casts give
// the value of the exact level's pair for a double that rounds to a finite
// float, a +0 tail for a zero, and a tail that is not finite from the float
// overflow threshold on, for the infinities and for NaN. Those corners are
// checked only where the constructor reaches the kernels.
#if defined(_CCCL_BUILTIN_IS_CONSTANT_EVALUATED)
constexpr bool ctor_calls_kernels = true;
#else // ^^^ _CCCL_BUILTIN_IS_CONSTANT_EVALUATED ^^^ / vvv !_CCCL_BUILTIN_IS_CONSTANT_EVALUATED vvv
constexpr bool ctor_calls_kernels = false;
#endif // ^^^ !_CCCL_BUILTIN_IS_CONSTANT_EVALUATED ^^^

// The integer double -> fp32mp2 path of the exact level gives a zero tail the
// sign of the head. The cast-based path (CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP=0)
// and the constructor's casts leave that sign to the FP64 subtraction, so it
// is not checked there.
constexpr bool integer_from_double = CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP == 1 && ctor_calls_kernels;

// --use_fast_math flushes float denormals to zero in device code (FTZ), in the
// conversions and in the casts they are checked against, so the denormal
// corners are left to the host and to the IEEE build.
TEST_HOST_DEVICE_FUNC bool device_flushes_denormals()
{
  bool flushes = false;
  NV_IF_TARGET(NV_IS_DEVICE, (flushes = TEST_HAS_CUDA_FAST_MATH;))
  return flushes;
}

TEST_HOST_DEVICE_FUNC bool is_pow2(float x)
{
  const auto b = ::cuda::std::bit_cast<::cuda::std::uint32_t>(x);
  return (b & 0x7FFFFFu) == 0u && (b & 0x7F800000u) != 0u;
}

// fp32mp2 -> double: exact for the exact level; for the fast one, exact unless
// the head is a power of two with a tail of the other sign, where one double
// ulp of the lower binade is allowed (the result is on the upper binade's
// grid).
template <typename MP2, bool Exact>
TEST_HOST_DEVICE_FUNC void check_to_double(float hi, float lo)
{
  const double got = static_cast<double>(MP2(hi, lo));
  const double ref = ref_to_double(hi, lo);
  if (Exact || !(is_pow2(hi) && lo != 0.0f && (lo < 0.0f) != (hi < 0.0f)))
  {
    assert(same_bits(got, ref));
  }
  else
  {
    const double diff = got > ref ? got - ref : ref - got;
    assert(diff <= ::cuda::std::ldexp(1.0, ::cuda::std::ilogb(ref) - 52));
  }
}

// fp32mp2 -> double: the binade below a power-of-two head, the ties.
template <typename MP2, bool Exact>
TEST_HOST_DEVICE_FUNC void test_to_double_corners()
{
  const float pairs[][2] = {
    {1.0f, -0x1p-53f}, // 1 - 2^-53 exactly in the exact level, 1 in the fast ones
    {1.0f, -0x1.8p-52f}, // 1 - 3 * 2^-53 exactly in the exact level, 1 - 2^-51 in the fast ones
    {1.0f, 0x1p-53f}, // tie: 1
    {1.0f, -0x1p-54f}, // below the lower binade's half ulp: 1
    {1.0f, -0x1p-30f},
    {2.0f, -0x1p-52f},
    {0.5f, -0x1p-54f},
    {1.5f, 0x1p-53f}, // tie in the upper binade: 1.5
    {-1.0f, 0x1p-53f},
    {0x1p+84f, -0x1.f9d176p+42f},
    {0x1p-26f, -0x1.41c644p-80f},
    {3.0f, 0x1p-23f},
    {0x1.fffffep+0f, 0x1p-24f},
  };
  for (const auto& p : pairs)
  {
    check_to_double<MP2, Exact>(p[0], p[1]);
  }
  if constexpr (Exact)
  {
    assert(same_bits(static_cast<double>(MP2(1.0f, -0x1p-53f)), 1.0 - 0x1p-53));
  }
}

// fp32mp2 -> double on the limbs that leave the hot path: special limbs
// (hi + lo in IEEE terms, in both levels, a NaN limb giving a NaN), and finite
// limbs whose float sum overflows, canonical ({FLT_MAX, 2^103}) or not
// ({FLT_MAX, 2^104}, {FLT_MAX, FLT_MAX}), whose value is a finite double.
template <typename MP2>
TEST_HOST_DEVICE_FUNC void test_to_double_specials()
{
  const float inf = ::cuda::std::numeric_limits<float>::infinity();
  const float nan = ::cuda::std::numeric_limits<float>::quiet_NaN();
  const float fm  = 0x1.fffffep+127f;
  assert(same_bits(static_cast<double>(MP2(inf, 0.0f)), ref_to_double(inf, 0.0f)));
  assert(same_bits(static_cast<double>(MP2(-inf, 1.0f)), ref_to_double(-inf, 1.0f)));
  assert(same_bits(static_cast<double>(MP2(0.0f, inf)), ref_to_double(0.0f, inf)));
  assert(same_bits(static_cast<double>(MP2(1.0f, -inf)), ref_to_double(1.0f, -inf)));
  assert(::cuda::std::isnan(static_cast<double>(MP2(inf, -inf))));
  assert(::cuda::std::isnan(static_cast<double>(MP2(nan, 0.0f))));
  assert(::cuda::std::isnan(static_cast<double>(MP2(0.0f, nan))));
  assert(::cuda::std::isnan(static_cast<double>(MP2(inf, nan))));
  assert(same_bits(static_cast<double>(MP2(fm, 0x1p+103f)), ref_to_double(fm, 0x1p+103f)));
  assert(same_bits(static_cast<double>(MP2(fm, 0x1p+104f)), ref_to_double(fm, 0x1p+104f)));
  assert(same_bits(static_cast<double>(MP2(-fm, -0x1p+104f)), ref_to_double(-fm, -0x1p+104f)));
  assert(same_bits(static_cast<double>(MP2(fm, fm)), ref_to_double(fm, fm)));
  assert(same_bits(static_cast<double>(MP2(fm, -fm)), 0.0));
  assert(same_bits(static_cast<double>(MP2(0x1p+127f, 0x1p+127f)), 0x1p+128));
}

// xorshift32, the generator of the sweep below
TEST_HOST_DEVICE_FUNC ::cuda::std::uint32_t next(::cuda::std::uint32_t& s)
{
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

// fp32mp2 -> double: a deterministic sweep of canonical pairs, including
// heads that are powers of two with tails of either sign and tails at exactly
// half an ulp.
template <typename MP2, bool Exact>
TEST_HOST_DEVICE_FUNC void test_to_double_sweep()
{
  ::cuda::std::uint32_t s = 0x9E3779B9u;
  for (int i = 0; i < 20000; ++i)
  {
    const ::cuda::std::uint32_t r = next(s);
    const int e                   = static_cast<int>(r % 200u) - 100;
    float hi                      = ::cuda::std::ldexp(1.0f + static_cast<float>(next(s) & 0xFFFFFFu) * 0x1p-24f, e);
    if ((r & 0x300u) == 0u)
    {
      hi = ::cuda::std::ldexp(1.0f, e); // a power of two one time in four
    }
    if (r & 0x400u)
    {
      hi = -hi;
    }
    const float ulp = ::cuda::std::ldexp(1.0f, ::cuda::std::ilogb(hi) - 23);
    float lo;
    switch ((r >> 11) & 3u)
    {
      case 0:
        lo = (static_cast<float>(next(s) & 0xFFFFFFu) * 0x1p-24f - 0.5f) * ulp;
        break;
      case 1: {
        const float frac = static_cast<float>(next(s) & 0xFFFFFFu) * 0x1p-24f - 0.5f;
        lo               = ::cuda::std::ldexp(frac, e - 30 - static_cast<int>(next(s) % 50u));
        break;
      }
      default:
        lo = ((r & 0x2000u) ? -0.5f : 0.5f) * ulp;
        break;
    }
    check_to_double<MP2, Exact>(hi, lo);
  }
}

// double -> fp32mp2 around the float overflow threshold, the infinities, the
// zeros and below the float range.
template <typename MP2, bool Exact>
TEST_HOST_DEVICE_FUNC void test_from_double_corners()
{
  constexpr float flt_max  = (::cuda::std::numeric_limits<float>::max)();
  const double dbl_flt_max = static_cast<double>(flt_max);

  // The 8 doubles right below the threshold: a finite pair in the exact level
  // (the fast levels have a tail that is not finite there).
  if constexpr (Exact)
  {
    const double just_below = 3.40282356779733624e+38; // the double right below the threshold

    const MP2 a(just_below);
    assert(a.hi() == flt_max);
    assert(a.lo() == 0x1p103f);
    assert(static_cast<double>(a) == dbl_flt_max + 0x1p103);

    const MP2 b(-just_below);
    assert(b.hi() == -flt_max);
    assert(b.lo() == -0x1p103f);
  }

  // The results that are not finite: {+-inf, +-0} from the threshold on in the
  // exact level (the fast levels have a tail that is not finite up to 2^128),
  // and in every level {+-inf, 0} from 2^128 on and for the infinities and
  // {NaN, 0} for NaN. They come from the kernels, see ctor_calls_kernels.
  if constexpr (ctor_calls_kernels)
  {
    constexpr float inf    = ::cuda::std::numeric_limits<float>::infinity();
    const double way_above = 3.5e38; // beyond 2^128

    if constexpr (Exact)
    {
      const double threshold = 0x1.ffffffp+127; // 2^128 - 2^103: rounds to even, i.e. to 2^128

      const MP2 c(threshold);
      assert(c.hi() == inf && c.lo() == 0.0f);

      const MP2 c2(-0x1.fffffff8p+127); // between the threshold and 2^128
      assert(c2.hi() == -inf && c2.lo() == 0.0f);
      if constexpr (integer_from_double)
      {
        assert(::cuda::std::signbit(c2.lo()));
      }
    }

    const MP2 d(way_above);
    assert(d.hi() == inf && d.lo() == 0.0f);

    const MP2 e(-way_above);
    assert(e.hi() == -inf && e.lo() == 0.0f);

    const MP2 g(static_cast<double>(inf));
    assert(g.hi() == inf && g.lo() == 0.0f);

    const MP2 h(static_cast<double>(-inf));
    assert(h.hi() == -inf && h.lo() == 0.0f);

    const MP2 n(::cuda::std::numeric_limits<double>::quiet_NaN());
    assert(n.hi() != n.hi() && n.lo() == 0.0f);
  }

  const MP2 f(dbl_flt_max);
  assert(f.hi() == flt_max && f.lo() == 0.0f);

  const MP2 z(-0.0);
  assert(z.hi() == 0.0f && ::cuda::std::signbit(z.hi()) && z.lo() == 0.0f);
  if constexpr (Exact && integer_from_double)
  {
    assert(::cuda::std::signbit(z.lo()));
  }

  // The top binade keeps its tail in every level. The inputs are pair
  // representable (a float head plus a float tail), so the round trip is exact.
  const double top[] = {
    0x1.8p+127,
    0x1.fffffcp+127, // a float one ulp below FLT_MAX: a zero tail
    0x1.ffffp+127 + 0x1p+80,
    -(0x1.8p+127 + 0x1p+95),
    0x1.fffffp+127 - 0x1p+75,
    0x1.fffffep+127 + 0x1p+80, // FLT_MAX with a tail
  };
  for (double x : top)
  {
    const MP2 q(x);
    assert(q.hi() == static_cast<float>(x));
    assert(static_cast<double>(q.hi()) + static_cast<double>(q.lo()) == x);
  }
  const MP2 cut(0x1.fffffp+127); // a float: {x, 0}
  assert(cut.hi() == 0x1.fffffp+127f && cut.lo() == 0.0f);

  // The rest is about float denormals, which --use_fast_math flushes to zero
  // in device code.
  if (device_flushes_denormals())
  {
    return;
  }

  // Below the float range: the head is the cast (a float denormal, rounded to
  // nearest even), the tail 0; converting back gives the head exactly.
  const double tiny[] = {1.0e-40, -1.0e-40, 1.4e-45, 7.0e-46, 2.1e-45, 1.1754942e-38, -3.0e-39, 5.0e-324, 1.0e-310};
  for (double x : tiny)
  {
    const MP2 q(x);
    const float c = static_cast<float>(x);
    assert(q.hi() == c && ::cuda::std::signbit(q.hi()) == ::cuda::std::signbit(c));
    assert(q.lo() == 0.0f);
    if constexpr (Exact && integer_from_double)
    {
      assert(::cuda::std::signbit(q.lo()) == ::cuda::std::signbit(c));
    }
    assert(same_bits(static_cast<double>(q), static_cast<double>(c)));
  }

  // Doubles whose tail is a float denormal (2^-126 <= |x| < 2^-98): the exact
  // level gives the value of the cast's pair (head and tail each rounded
  // once) in canonical form; the fast levels may be one 2^-149 off.
  const double denormal_tails[] = {
    0x1.40a6aaa000000p-121, // tail -10 * 2^-149 exactly
    -0x1.40a6aaa000000p-121,
    0x1.ba636333e7ea7p-103, // tails the hot path rounds twice
    0x1.34e6e94142f7bp-105,
    -0x1.4bf0c4be52502p-106,
    0x1.5263017bdeb56p-102,
    0x1.ffffffp-101, // head rounds up into the next binade
    0x1.000001p-126,
    -0x1.0000018p-126,
    0x1.fffffep-99 + 0x1p-123, // tie at half an ulp
    0x1.0000008p-126,
    0x1.0000008000001p-120,
  };
  for (double x : denormal_tails)
  {
    const MP2 q(x);
    const double v = static_cast<double>(q.hi()) + static_cast<double>(q.lo());
    if constexpr (Exact)
    {
      // the value of the cast's pair, in canonical form (fl(hi + lo) == hi)
      const float cast_hi = static_cast<float>(x);
      const float cast_lo = static_cast<float>(x - static_cast<double>(cast_hi));
      assert(v == static_cast<double>(cast_hi) + static_cast<double>(cast_lo));
      assert(q.hi() + q.lo() == q.hi());
    }
    else
    {
      // the fast levels round the tail twice, and a tail that underflows to
      // zero no longer renormalizes a head rounded half away: the pair is
      // within one 2^-149 of x
      const double err = v > x ? v - x : x - v;
      assert(err <= 0x1p-149);
    }
  }

  // Pair -> double with a denormal or tiny head (the cold path of both levels).
  const float cold[][2] = {
    {0x1p-149f, 0.0f},
    {-0x1p-149f, 0.0f},
    {1.0e-40f, 0.0f},
    {0.0f, 3.0e-39f},
    {0x1p-126f, 0.0f},
    {0x1.fffffcp-127f, 0.0f},
    {1.0e-30f, 1.0e-45f},
    {0x1p-100f, 0x1p-130f},
    {0x1p-75f, 0x1p-100f},
    {0x1.8p-76f, -0x1p-101f}};
  for (const auto& p : cold)
  {
    check_to_double<MP2, Exact>(p[0], p[1]);
  }
}

// The routes through fp32mp2_high that the docs give for a value of the
// default or the low level. double -> pair: the level change out of high
// copies the pair. pair -> double: fp32mp2_high built from the limbs, which
// involves no arithmetic. (A level change out of low renormalizes with a float
// sum, which is not finite for an infinite head or right below the float
// overflow threshold, so it is not the route there.)
template <typename MP2>
TEST_HOST_DEVICE_FUNC void test_routes_through_high()
{
  constexpr float flt_max = (::cuda::std::numeric_limits<float>::max)();
  constexpr float inf     = ::cuda::std::numeric_limits<float>::infinity();
  const double dbl_inf    = static_cast<double>(inf);
  const double just_below = 3.40282356779733624e+38; // the double right below the threshold

  // double -> pair through the level change
  const MP2 top{cuda::fp32mp2_high{just_below}};
  assert(top.hi() == flt_max && top.lo() == 0x1p103f);
  if constexpr (ctor_calls_kernels) // the infinite pairs come from the kernels
  {
    const MP2 over{cuda::fp32mp2_high{0x1.ffffffp+127}}; // the threshold
    assert(over.hi() == inf && over.lo() == 0.0f);

    const MP2 from_minus_inf{cuda::fp32mp2_high{-dbl_inf}};
    assert(from_minus_inf.hi() == -inf && from_minus_inf.lo() == 0.0f);
  }

  // pair -> double from the limbs
  assert(static_cast<double>(cuda::fp32mp2_high{top.hi(), top.lo()}) == static_cast<double>(flt_max) + 0x1p103);

  const MP2 plus_inf(inf, 0.0f);
  assert(static_cast<double>(cuda::fp32mp2_high{plus_inf.hi(), plus_inf.lo()}) == dbl_inf);

  const MP2 minus_inf(-inf, 0.0f);
  assert(static_cast<double>(cuda::fp32mp2_high{minus_inf.hi(), minus_inf.lo()}) == -dbl_inf);

  const MP2 below_one(1.0f, -0x1p-53f);
  assert(same_bits(static_cast<double>(cuda::fp32mp2_high{below_one.hi(), below_one.lo()}), 1.0 - 0x1p-53));
}

// The constructor from double in a constant expression, where it uses the FP64
// casts at every level (lut.pass.cpp covers a table at the default level): a
// double with a tail, one whose head rounds up (the tail is negative), a
// negative one, and -0, whose tail is +0 here while the integer path of the
// exact level makes it -0 at run time. A double that does not round to a finite
// float gives the infinity or the NaN as the head and a +0 tail.
template <typename MP2>
TEST_HOST_DEVICE_FUNC constexpr bool constant_split(double x, float hi, float lo)
{
  return MP2(x).hi() == hi && MP2(x).lo() == lo;
}

template <typename MP2>
TEST_HOST_DEVICE_FUNC void test_constant_evaluation()
{
  static_assert(constant_split<MP2>(1.0 + 0x1p-30, 1.0f, 0x1p-30f), "");
  static_assert(constant_split<MP2>(1.0 + 0x1.8p-24, 0x1.000002p+0f, -0x1p-25f), "");
  static_assert(constant_split<MP2>(-(1.5 + 0x1p-40), -1.5f, -0x1p-40f), "");
  static_assert(constant_split<MP2>(-0.0, 0.0f, 0.0f), "");
  constexpr float inf = ::cuda::std::numeric_limits<float>::infinity();
  static_assert(constant_split<MP2>(::cuda::std::numeric_limits<double>::infinity(), inf, 0.0f), "");
  static_assert(constant_split<MP2>(-::cuda::std::numeric_limits<double>::infinity(), -inf, 0.0f), "");
  static_assert(constant_split<MP2>(::cuda::std::numeric_limits<double>::max(), inf, 0.0f), "");
  static_assert(constant_split<MP2>(-1e300, -inf, 0.0f), "");
  static_assert(constant_split<MP2>(0x1.ffffffp+127, inf, 0.0f), ""); // the float overflow threshold
  static_assert(constant_split<MP2>(0x1.fffffe8p+127, 0x1.fffffep+127f, 0x1p+102f), ""); // below it
  constexpr MP2 nan(::cuda::std::numeric_limits<double>::quiet_NaN());
  static_assert(::cuda::std::isnan(nan.hi()) && nan.lo() == 0.0f, "");
#if _CCCL_HAS_CONSTEXPR_BIT_CAST() // signbit is usable in a constant expression
  static_assert(::cuda::std::signbit(MP2(-0.0).hi()) && !::cuda::std::signbit(MP2(-0.0).lo()), "");
#endif // _CCCL_HAS_CONSTEXPR_BIT_CAST()
}

template <typename MP2, bool Exact>
TEST_HOST_DEVICE_FUNC void test_level()
{
  test_to_double_corners<MP2, Exact>();
  test_to_double_specials<MP2>();
  test_to_double_sweep<MP2, Exact>();
  test_from_double_corners<MP2, Exact>();
}

TEST_HOST_DEVICE_FUNC void test()
{
  test_level<cuda::fp32mp2_high, true>();
  test_level<cuda::fp32mp2, false>();
  test_level<cuda::fp32mp2_low, false>();
  test_routes_through_high<cuda::fp32mp2>();
  test_routes_through_high<cuda::fp32mp2_low>();
  test_constant_evaluation<cuda::fp32mp2_high>();
  test_constant_evaluation<cuda::fp32mp2>();
  test_constant_evaluation<cuda::fp32mp2_low>();
}

int main(int, char**)
{
  test();

  return 0;
}
