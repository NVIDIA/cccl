// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// UNSUPPORTED: enable-tile
// UNSUPPORTED: force-tile
// error: device math intrinsics are unsupported in tile code

//===----------------------------------------------------------------------===//
//
//  Unit test: fpmp2 math at the special arguments of C99 Annex F.
//
//  Checks the class and the sign of the result -- NaN, +inf, -inf, zero -- for
//  the arguments outside the ordinary domain: zero, a negative argument, the
//  largest finite values, the infinities and NaN, and the few finite values
//  that sit on an edge (the overflow thresholds of the exponentials, the ends
//  of the inverse error functions, the quadrant boundaries of atan2, integers
//  and half-integers of the pi-scaled trig). Covered are the exponential and
//  logarithm families, the trigonometric and inverse trigonometric functions
//  with the Payne-Hanek range, the hyperbolic functions, cbrt, rcbrt, hypot,
//  rhypot, fdim, modf, the error and probability functions, boys_f0, the six
//  rounding functions (fp32mp2 and fp64mp2, whose zero result carries the sign
//  of the argument), ldexp and frexp up to the ends of the exponent range, the
//  fp64mp2 division by a divisor next to the largest finite value, and the
//  classification predicates on loose pairs, and the neighbors of the ends of
//  the domains, which nextafter gives. Values are compared against the double
//  reference where one is in ISO <cmath>.
//
//  Left out on purpose:
//    - sqrt and rsqrt return NaN for +inf, a negative argument, NaN and, on
//      the device below fpmp2_accuracy::high, a subnormal; that is documented
//      with the function list in docs/libcudacxx/extended_api/fp/fpmp.rst.
//    - the sign of a zero result of the other functions, which fpmp2 does not
//      track; the same docs page has the note on the sign of zero.
//
//===----------------------------------------------------------------------===//

#include <cuda/fpmp>
#include <cuda/std/cassert>
#include <cuda/std/climits>
#include <cuda/std/cmath>
#include <cuda/std/limits>

#include "test_macros.h"

// ---- result classes ----------------------------------------------------------

template <typename MP2>
TEST_HOST_DEVICE_FUNC bool is_nan(MP2 r)
{
  return cuda::fpmp_isnan(r) != 0;
}

template <typename MP2>
TEST_HOST_DEVICE_FUNC bool is_pos_inf(MP2 r)
{
  return cuda::fpmp_isinf(r) != 0 && cuda::fpmp_signbit(r) == 0;
}

template <typename MP2>
TEST_HOST_DEVICE_FUNC bool is_neg_inf(MP2 r)
{
  return cuda::fpmp_isinf(r) != 0 && cuda::fpmp_signbit(r) != 0;
}

template <typename MP2>
TEST_HOST_DEVICE_FUNC bool is_finite(MP2 r)
{
  return cuda::fpmp_isfinite(r) != 0;
}

// Either sign: fpmp2 does not track the sign of zero in general.
template <typename MP2>
TEST_HOST_DEVICE_FUNC bool is_zero(MP2 r)
{
  return r.hi() == 0 && r.lo() == 0;
}

// The rounding functions and modf do carry the sign of the argument on a zero result.
template <typename MP2>
TEST_HOST_DEVICE_FUNC bool is_pos_zero(MP2 r)
{
  return is_zero(r) && cuda::fpmp_signbit(r) == 0;
}

template <typename MP2>
TEST_HOST_DEVICE_FUNC bool is_neg_zero(MP2 r)
{
  return is_zero(r) && cuda::fpmp_signbit(r) != 0;
}

template <typename MP2>
TEST_HOST_DEVICE_FUNC bool is_minus_one(MP2 r)
{
  return r.hi() == -1 && r.lo() == 0;
}

// For the finite limits (atan at +-inf is +-pi/2): well within fp32mp2 accuracy.
TEST_HOST_DEVICE_FUNC bool approx_eq(double a, double b)
{
  return cuda::std::fabs(a - b) <= 1e-9 * cuda::std::fabs(b);
}

// Both limbs equal.
template <class MP2>
TEST_HOST_DEVICE_FUNC bool same_limbs(MP2 a, MP2 b)
{
  return a.hi() == b.hi() && a.lo() == b.lo();
}

// ---- log, log2, log10 --------------------------------------------------------
//
// log(+-0) = -inf, log(x < 0) = NaN including -inf, log(+inf) = +inf, log(NaN) = NaN.
// The largest and the smallest positive values stay finite.

TEST_HOST_DEVICE_FUNC void test_log()
{
  using T      = cuda::fp32mp2;
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();

  // assert per check rather than an accumulated flag, so a failure names the
  // function and the argument that broke.
#define CHECK_LOG(name)               \
  assert(is_neg_inf(name(T(0.0f))));  \
  assert(is_neg_inf(name(T(-0.0f)))); \
  assert(is_nan(name(T(-1.0f))));     \
  assert(is_nan(name(nl::lowest()))); \
  assert(is_nan(name(-pinf)));        \
  assert(is_pos_inf(name(pinf)));     \
  assert(is_nan(name(qnan)));         \
  assert(is_finite(name(nl::max()))); \
  assert(is_finite(name(nl::min()))); \
  assert(name(nl::max()) > T(0.0f));  \
  CHECK_LOG_SUBNORMAL(name)

  // A subnormal argument is finite and gives a negative result; --use_fast_math flushes it to
  // zero on the device (FTZ), so that part is left to the IEEE build.
#if TEST_HAS_CUDA_FAST_MATH
#  define CHECK_LOG_SUBNORMAL(name) static_cast<void>(0)
#else
#  define CHECK_LOG_SUBNORMAL(name)            \
    assert(is_finite(name(nl::denorm_min()))); \
    assert(name(nl::denorm_min()) < T(0.0f))
#endif // TEST_HAS_CUDA_FAST_MATH

  CHECK_LOG(log);
  CHECK_LOG(log2);
  CHECK_LOG(log10);

#undef CHECK_LOG
#undef CHECK_LOG_SUBNORMAL
}

// ---- atan --------------------------------------------------------------------
//
// atan(+-inf) = +-pi/2, atan(NaN) = NaN; the largest finite arguments round to +-pi/2.

TEST_HOST_DEVICE_FUNC void test_atan()
{
  using T              = cuda::fp32mp2;
  using nl             = cuda::std::numeric_limits<T>;
  const T pinf         = nl::infinity();
  const T qnan         = nl::quiet_NaN();
  const double half_pi = 1.5707963267948966;

  assert(is_nan(atan(qnan)));
  assert(is_finite(atan(pinf)) && approx_eq(static_cast<double>(atan(pinf)), half_pi));
  assert(is_finite(atan(-pinf)) && approx_eq(static_cast<double>(atan(-pinf)), -half_pi));
  assert(approx_eq(static_cast<double>(atan(nl::max())), half_pi));
  assert(approx_eq(static_cast<double>(atan(nl::lowest())), -half_pi));
}

// ---- ceil, floor, trunc, round, rint, nearbyint --------------------------------
//
// An infinity and NaN pass through unchanged, and a value beyond the last
// fractional magnitude is already an integer, so the largest finite values pass
// through as well. -0.25 goes to -1 under floor and to -0 under the other five
// (rint and nearbyint in the default rounding mode). The same templates serve
// fp32mp2 and fp64mp2.

template <typename MP2>
TEST_HOST_DEVICE_FUNC void test_rounding()
{
  using nl       = cuda::std::numeric_limits<MP2>;
  const MP2 pinf = nl::infinity();
  const MP2 qnan = nl::quiet_NaN();

#define CHECK_ROUNDING(name, at_minus_quarter) \
  assert(is_pos_inf(name(pinf)));              \
  assert(is_neg_inf(name(-pinf)));             \
  assert(is_nan(name(qnan)));                  \
  assert(name((nl::max) ()) == (nl::max) ());  \
  assert(name(nl::lowest()) == nl::lowest());  \
  assert(is_pos_zero(name(MP2(0.0f))));        \
  assert(is_neg_zero(name(MP2(-0.0f))));       \
  assert(at_minus_quarter(name(MP2(-0.25f))))

  CHECK_ROUNDING(ceil, is_neg_zero);
  CHECK_ROUNDING(floor, is_minus_one);
  CHECK_ROUNDING(trunc, is_neg_zero);
  CHECK_ROUNDING(round, is_neg_zero);
  CHECK_ROUNDING(rint, is_neg_zero);
  CHECK_ROUNDING(nearbyint, is_neg_zero);

#undef CHECK_ROUNDING
}

// ---- normcdfinv ----------------------------------------------------------------
//
// Domain [0, 1]: normcdfinv(0) = -inf, normcdfinv(1) = +inf, normcdfinv(0.5) = 0.
// Outside the domain the result is NaN, also for a pair whose high limb sits
// exactly on an end and whose low limb points outward, and for +-inf and NaN.

TEST_HOST_DEVICE_FUNC void test_normcdfinv()
{
  using T      = cuda::fp32mp2;
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();

  assert(is_neg_inf(normcdfinv(T(0.0f))));
  assert(is_pos_inf(normcdfinv(T(1.0f))));
  assert(is_zero(normcdfinv(T(0.5f))));

  assert(is_nan(normcdfinv(T(-1.0f))));
  assert(is_nan(normcdfinv(T(2.0f))));
#if !TEST_HAS_CUDA_FAST_MATH
  // --use_fast_math flushes subnormals to zero on the device (FTZ), which turns -denorm_min
  // into -0 and the result into -inf; the subnormal arguments are left to the IEEE build.
  assert(is_nan(normcdfinv(-nl::denorm_min()))); // just below 0
#endif // !TEST_HAS_CUDA_FAST_MATH
  assert(is_nan(normcdfinv(T(1.0f, 0x1p-30f)))); // the pair just above 1
  assert(is_nan(normcdfinv(-pinf)));
  assert(is_nan(normcdfinv(pinf)));
  assert(is_nan(normcdfinv(qnan)));

  // The pairs just inside the ends are finite, large and of the right sign.
  assert(is_finite(normcdfinv(T(1.0f, -0x1p-30f))) && normcdfinv(T(1.0f, -0x1p-30f)) > T(0.0f));
#if !TEST_HAS_CUDA_FAST_MATH
  assert(is_finite(normcdfinv(nl::denorm_min())) && normcdfinv(nl::denorm_min()) < T(0.0f));
#endif // !TEST_HAS_CUDA_FAST_MATH
}

// ---- boys_f0 -------------------------------------------------------------------
//
// F_0(0) = 1, F_0(+inf) = 0, F_0(NaN) = NaN. The kernels cover a >= 0, the domain
// the function is used on; below 0 they extrapolate the polynomial for [0, 2) and
// lose its accuracy quickly, so no value is checked for accuracy there. The function itself
// grows like exp(-a) / (2 |a|) for a < 0 and passes the largest float near
// a = -94: +inf from there down to -inf.

TEST_HOST_DEVICE_FUNC void test_boys_f0()
{
  using T      = cuda::fp32mp2;
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();

  assert(approx_eq(static_cast<double>(boys_f0(T(0.0f))), 1.0));
  assert(is_finite(boys_f0(nl::max())) && boys_f0(nl::max()) > T(0.0f));
  assert(is_zero(boys_f0(pinf)));
  assert(is_nan(boys_f0(qnan)));

  assert(is_finite(boys_f0(T(-80.0f))) && boys_f0(T(-80.0f)) > T(0.0f));
  assert(is_pos_inf(boys_f0(T(-100.0f))));
  assert(is_pos_inf(boys_f0(nl::lowest())));
  assert(is_pos_inf(boys_f0(-pinf)));
}

// ---- exponentials at their edges ---------------------------------------------
//
// exp(+inf) = +inf, exp(-inf) = +0, exp(NaN) = NaN; the float at the overflow threshold,
// 0x1.62e430p+6 (88.72284), is above ln(FLT_MAX) and overflows to +inf rather than NaN,
// while the float below it is finite; exp2 overflows at 128, exp10 near 38.53.

TEST_HOST_DEVICE_FUNC void test_exp_edges()
{
  using T      = cuda::fp32mp2;
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();

#define CHECK_EXP_FAMILY(name, below_zero) \
  assert(is_pos_inf(name(pinf)));          \
  assert(is_nan(name(qnan)));              \
  assert(name(-pinf) == T(below_zero))

  CHECK_EXP_FAMILY(exp, 0.0f);
  CHECK_EXP_FAMILY(exp2, 0.0f);
  CHECK_EXP_FAMILY(exp10, 0.0f);
  CHECK_EXP_FAMILY(expm1, -1.0f);
#undef CHECK_EXP_FAMILY

  assert(is_pos_inf(exp(T(0x1.62e430p+6f))));
  assert(is_pos_inf(exp(T(0x1.62e430p+6f, 1e-6f))));
  assert(is_finite(exp(T(0x1.62e42ep+6f))) && exp(T(0x1.62e42ep+6f)) > T(3.4e38f));
  assert(is_pos_inf(expm1(T(0x1.62e430p+6f))));
  assert(is_pos_inf(exp2(T(128.0f))));
  assert(is_finite(exp2(T(127.99f))));
  assert(is_pos_inf(exp10(T(38.6f))) && exp10(T(38.6f)).lo() == 0.0f);
  assert(is_finite(exp10(T(38.53f))));
  assert(is_zero(exp(T(-104.0f))) || exp(T(-104.0f)) > T(0.0f));
}

// ---- hyperbolic ----------------------------------------------------------------
//
// sinh and cosh stay finite up to |x| = 89.416 (e^|x| / 2 is taken directly from exp with
// its scale lowered by one binade), where exp alone overflows from 88.7228; tanh(+-inf) =
// +-1; asinh(+-inf) = +-inf, acosh(x < 1) = NaN, acosh(1) = 0, atanh(+-1) = +-inf, atanh(|x| > 1) = NaN.

TEST_HOST_DEVICE_FUNC void test_hyperbolic()
{
  using T      = cuda::fp32mp2;
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();

  assert(is_finite(sinh(T(89.0f))) && approx_eq(static_cast<double>(sinh(T(89.0f))), 2.2448064095871728e+38));
  assert(is_finite(cosh(T(89.0f))) && approx_eq(static_cast<double>(cosh(T(89.0f))), 2.2448064095871728e+38));
  assert(is_finite(sinh(T(-89.2f))) && sinh(T(-89.2f)) < T(-2.7e38f));
  assert(is_finite(cosh(T(89.4f))) && cosh(T(89.4f)) > T(3.3e38f));
  assert(is_finite(sinh(T(0x1.62e430p+6f, 1e-6f)))); // the exp threshold: e^x / 2 is finite
  assert(is_pos_inf(sinh(T(89.5f))) && is_neg_inf(sinh(T(-89.5f))));
  assert(is_pos_inf(cosh(T(89.5f))) && is_pos_inf(cosh(T(-89.5f))));
  assert(is_pos_inf(sinh(pinf)) && is_neg_inf(sinh(-pinf)) && is_nan(sinh(qnan)));
  assert(is_pos_inf(cosh(pinf)) && is_pos_inf(cosh(-pinf)) && is_nan(cosh(qnan)));
  assert(tanh(pinf) == T(1.0f) && tanh(-pinf) == T(-1.0f) && is_nan(tanh(qnan)));
  assert(is_pos_inf(asinh(pinf)) && is_neg_inf(asinh(-pinf)) && is_nan(asinh(qnan)));
  assert(is_pos_inf(acosh(pinf)) && is_nan(acosh(T(0.5f))) && is_zero(acosh(T(1.0f))) && is_nan(acosh(qnan)));
  assert(is_pos_inf(atanh(T(1.0f))) && is_neg_inf(atanh(T(-1.0f))) && is_nan(atanh(T(1.5f))) && is_nan(atanh(qnan)));
}

// At every accuracy level: expm1, log1p, sinh, tanh, asinh and atanh return a zero argument with
// its sign; the pair (128, -1e-6) is below the overflow threshold of exp2; and atanh of
// a pair (+-1, lo) with lo pointing inwards is finite down to a subnormal lo.

template <typename T>
TEST_HOST_DEVICE_FUNC void test_exp_hyperbolic_edges()
{
  assert(is_neg_zero(expm1(T(-0.0f))) && is_pos_zero(expm1(T(0.0f))));
  assert(is_neg_zero(log1p(T(-0.0f))) && is_pos_zero(log1p(T(0.0f))));
  assert(is_neg_zero(sinh(T(-0.0f))) && is_pos_zero(sinh(T(0.0f))));
  assert(is_neg_zero(tanh(T(-0.0f))) && is_pos_zero(tanh(T(0.0f))));
  assert(is_neg_zero(asinh(T(-0.0f))) && is_pos_zero(asinh(T(0.0f))));
  assert(is_neg_zero(atanh(T(-0.0f))) && is_pos_zero(atanh(T(0.0f))));

  assert(is_finite(exp2(T(128.0f, -1e-6f))) && exp2(T(128.0f, -1e-6f)) > T(3.4e38f));
  assert(is_pos_inf(exp2(T(128.0f))) && is_pos_inf(exp2(T(128.0f, 1e-6f))));

  // atanh(1 - d) = (ln 2 - ln d) / 2 to d / 4
  assert(approx_eq(static_cast<double>(atanh(T(1.0f, -0x1p-100f))), 35.00393261827724));
#if !TEST_HAS_CUDA_FAST_MATH
  assert(approx_eq(static_cast<double>(atanh(T(1.0f, -0x1p-140f))), 48.86687622947614));
  assert(approx_eq(static_cast<double>(atanh(T(-1.0f, 0x1p-140f))), -48.86687622947614));
#endif // !TEST_HAS_CUDA_FAST_MATH
}

// At fpmp2_accuracy::low, arguments at the top of the range. (max, half an ulp of max) and
// (max, 2^-18 max) are finite limbs that sum to an infinity, which the renormalization of the
// argument leaves as they are. The limbs of (max, -17.5 ulp(max)) sum to max - 17.5 ulp(max),
// which rounds to max - 17 ulp(max), but a two-sum that recovers max from that and
// -17.5 ulp(max) rounds it to an infinity.

template <class T, class F>
TEST_HOST_DEVICE_FUNC void test_low_hyperbolic_top()
{
  using nl         = cuda::std::numeric_limits<F>;
  const F maxn     = (cuda::std::numeric_limits<F>::max)();
  constexpr F ulp  = cuda::std::ldexp(F(1), nl::max_exponent - nl::digits);
  const T top[]    = {T(maxn, F(0.5) * ulp), T(maxn, maxn * F(0x1p-18f))};
  const T top_last = T(maxn);
  for (int i = 0; i < 2; ++i)
  {
    const T x = top[i];
    assert(is_pos_inf(sinh(x)) && is_neg_inf(sinh(-x)) && is_pos_inf(cosh(x)) && is_pos_inf(cosh(-x)));
    assert(tanh(x) == T(1.0f) && tanh(-x) == T(-1.0f));
    assert(is_finite(asinh(x)) && is_finite(asinh(-x)) && is_finite(acosh(x)));
    assert(asinh(x) >= asinh(top_last) && acosh(x) >= acosh(top_last));
  }
  const T tie[]      = {T(maxn, F(-17.5) * ulp), T(F(-17.5) * ulp, maxn)};
  const T tie_normal = T(maxn - F(17) * ulp, F(-0.5) * ulp);
  for (int i = 0; i < 2; ++i)
  {
    const T x = tie[i];
    assert(is_pos_inf(sinh(x)) && is_neg_inf(sinh(-x)) && is_pos_inf(cosh(x)) && is_pos_inf(cosh(-x)));
    assert(tanh(x) == T(1.0f) && tanh(-x) == T(-1.0f));
    assert(same_limbs(asinh(x), asinh(tie_normal)) && same_limbs(asinh(-x), asinh(-tie_normal)));
    assert(same_limbs(acosh(x), acosh(tie_normal)));
  }
}

// ---- inverse trigonometric and the quadrants of atan2 ---------------------------

TEST_HOST_DEVICE_FUNC void test_inverse_trig()
{
  using T         = cuda::fp32mp2;
  using nl        = cuda::std::numeric_limits<T>;
  const T pinf    = nl::infinity();
  const T qnan    = nl::quiet_NaN();
  const double pi = 3.141592653589793;

  assert(approx_eq(static_cast<double>(asin(T(1.0f))), pi / 2)
         && approx_eq(static_cast<double>(asin(T(-1.0f))), -pi / 2));
  assert(is_nan(asin(T(1.5f))) && is_nan(asin(T(-1.5f))) && is_nan(asin(qnan)) && is_nan(asin(pinf)));
  assert(is_zero(acos(T(1.0f))) && approx_eq(static_cast<double>(acos(T(-1.0f))), pi));
  assert(is_nan(acos(T(1.5f))) && is_nan(acos(qnan)) && is_nan(acos(-pinf)));
  // the branch beyond |x| = 0.575, against the double reference
  assert(approx_eq(static_cast<double>(asin(T(0.6f))), 0.6435011385956071));
  assert(approx_eq(static_cast<double>(acos(T(0.9f))), 0.45102686649323265));
  assert(approx_eq(static_cast<double>(asin(T(0.999f))), 1.5260715275839687));

  // atan2: the four quadrants, the axes and the infinities
  assert(approx_eq(static_cast<double>(atan2(T(1.0f), T(1.0f))), pi / 4));
  assert(approx_eq(static_cast<double>(atan2(T(1.0f), T(-1.0f))), 3 * pi / 4));
  assert(approx_eq(static_cast<double>(atan2(T(-1.0f), T(-1.0f))), -3 * pi / 4));
  assert(approx_eq(static_cast<double>(atan2(T(-1.0f), T(1.0f))), -pi / 4));
  assert(approx_eq(static_cast<double>(atan2(T(0.0f), T(-1.0f))), pi));
  assert(approx_eq(static_cast<double>(atan2(T(1.0f), T(0.0f))), pi / 2));
  assert(approx_eq(static_cast<double>(atan2(T(-1.0f), T(0.0f))), -pi / 2));
  assert(is_zero(atan2(T(0.0f), T(0.0f))) && is_zero(atan2(T(0.0f), T(1.0f))) && is_zero(atan2(T(1.0f), pinf)));
  assert(approx_eq(static_cast<double>(atan2(pinf, pinf)), pi / 4));
  assert(approx_eq(static_cast<double>(atan2(-pinf, -pinf)), -3 * pi / 4));
  assert(approx_eq(static_cast<double>(atan2(pinf, T(1.0f))), pi / 2));
  assert(approx_eq(static_cast<double>(atan2(T(1.0f), -pinf)), pi));
  assert(is_nan(atan2(qnan, T(1.0f))) && is_nan(atan2(T(1.0f), qnan)));
}

// ---- trigonometric: pi-scaled at integers and half-integers, the Payne-Hanek range ---------

TEST_HOST_DEVICE_FUNC void test_trig()
{
  using T      = cuda::fp32mp2;
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();

  assert(is_nan(sin(pinf)) && is_nan(cos(-pinf)) && is_nan(tan(pinf)) && is_nan(sin(qnan)) && is_nan(cos(qnan))
         && is_nan(tan(qnan)));
  assert(is_nan(sinpi(pinf)) && is_nan(cospi(pinf)) && is_nan(sinpi(qnan)) && is_nan(cospi(qnan)));

  // sinpi and cospi are exact at integers and half-integers
  assert(is_zero(sinpi(T(3.0f))) && is_zero(sinpi(T(-2.0f))) && is_zero(sinpi(T(1.0e6f))));
  assert(sinpi(T(0.5f)) == T(1.0f) && sinpi(T(1.5f)) == T(-1.0f) && sinpi(T(-0.5f)) == T(-1.0f));
  assert(is_zero(cospi(T(0.5f))) && is_zero(cospi(T(-1.5f))) && is_zero(cospi(T(2.5f))));
  assert(cospi(T(1.0f)) == T(-1.0f) && cospi(T(2.0f)) == T(1.0f) && cospi(T(-1.0f)) == T(-1.0f));

  // the Payne-Hanek range, |x| >= 2^20: the pair value is exact in double, so the double
  // reference is good to 1e-16
  assert(approx_eq(static_cast<double>(sin(T(0x1.4p21f))), 0.7460198878985261));
  assert(approx_eq(static_cast<double>(cos(T(0x1.4p21f))), 0.6659236644390034));
  assert(approx_eq(static_cast<double>(tan(T(0x1.4p21f))), 1.120278385852226));
  assert(approx_eq(static_cast<double>(sin(T(0x1.0p30f, 0x1.0p4f))), 0.3646929038840915));
  assert(approx_eq(static_cast<double>(cos(T(-0x1.8p25f))), -0.8961918292972255));
}

// sin, tan and the sine of sincos return a zero argument with its sign, at every accuracy level.

template <typename T>
TEST_HOST_DEVICE_FUNC void test_trig_zero()
{
  assert(is_neg_zero(sin(T(-0.0f))) && is_pos_zero(sin(T(0.0f))));
  assert(is_neg_zero(tan(T(-0.0f))) && is_pos_zero(tan(T(0.0f))));
  T s, c;
  sincos(T(-0.0f), &s, &c);
  assert(is_neg_zero(s) && c == T(1.0f));
  sincos(T(0.0f), &s, &c);
  assert(is_pos_zero(s) && c == T(1.0f));
  assert(cos(T(-0.0f)) == T(1.0f));
}

// sinpi, the sine of sincospi, erf and erfinv return a zero argument with its sign, sinpi of a
// nonzero integer has the sign of the argument, and cospi is +0 at every half-integer
// (IEEE 754-2019, 9.2), at every accuracy level.

template <typename T>
TEST_HOST_DEVICE_FUNC void test_pi_trig_and_erf_zero()
{
  assert(is_neg_zero(sinpi(T(-0.0f))) && is_pos_zero(sinpi(T(0.0f))));
  assert(is_pos_zero(sinpi(T(1.0f))) && is_neg_zero(sinpi(T(-1.0f))) && is_neg_zero(sinpi(T(-2.0f))));
  assert(is_pos_zero(cospi(T(0.5f))) && is_pos_zero(cospi(T(-0.5f))) && is_pos_zero(cospi(T(1.5f))));
  assert(is_pos_zero(cospi(T(-1.5f))) && is_pos_zero(cospi(T(2.5f))) && is_pos_zero(cospi(T(-2.5f))));
  T s, c;
  sincospi(T(-0.0f), &s, &c);
  assert(is_neg_zero(s) && c == T(1.0f));
  sincospi(T(0.0f), &s, &c);
  assert(is_pos_zero(s) && c == T(1.0f));
  sincospi(T(-0.5f), &s, &c);
  assert(s == T(-1.0f) && is_pos_zero(c));
  assert(is_neg_zero(erf(T(-0.0f))) && is_pos_zero(erf(T(0.0f))));
  assert(is_neg_zero(erfinv(T(-0.0f))) && is_pos_zero(erfinv(T(0.0f))));
}

// ---- roots, distances and the positive difference ------------------------------

TEST_HOST_DEVICE_FUNC void test_roots_and_distances()
{
  using T      = cuda::fp32mp2;
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();

  assert(is_pos_inf(cbrt(pinf)) && is_neg_inf(cbrt(-pinf)) && is_nan(cbrt(qnan)));
  assert(is_zero(cbrt(T(0.0f))) && is_zero(cbrt(T(-0.0f))) && cbrt(T(-8.0f)) == T(-2.0f));
  assert(is_zero(rcbrt(pinf)) && is_zero(rcbrt(-pinf)) && is_nan(rcbrt(qnan)));
  assert(is_pos_inf(rcbrt(T(0.0f))) && is_neg_inf(rcbrt(T(-0.0f))) && rcbrt(T(-8.0f)) == T(-0.5f));

  assert(is_pos_inf(hypot(pinf, qnan)) && is_pos_inf(hypot(qnan, -pinf)) && is_nan(hypot(qnan, T(1.0f))));
  assert(is_zero(hypot(T(0.0f), T(0.0f))) && hypot(T(-3.0f), T(4.0f)) == T(5.0f));
  assert(is_pos_inf(hypot(T(3e38f), T(3e38f))) && hypot(T(3e38f), T(3e38f)).lo() == 0.0f); // canonical (inf, 0)
  assert(is_zero(rhypot(pinf, qnan)) && is_zero(rhypot(-pinf, T(1.0f))) && is_nan(rhypot(qnan, T(1.0f))));
  assert(is_pos_inf(rhypot(T(0.0f), T(0.0f))) && approx_eq(static_cast<double>(rhypot(T(-3.0f), T(4.0f))), 0.2));

  // fdim: +0 when x <= y, NaN with a NaN, +inf when the difference overflows
  assert(is_zero(fdim(T(1.0f), T(2.0f))) && is_zero(fdim(T(1.0f), T(1.0f))) && fdim(T(2.0f), T(1.0f)) == T(1.0f));
  assert(is_nan(fdim(qnan, T(1.0f))) && is_nan(fdim(T(1.0f), qnan)));
  assert(is_pos_inf(fdim(pinf, T(1.0f))) && is_pos_inf(fdim(T(1.0f), -pinf)) && is_zero(fdim(-pinf, T(1.0f))));
  assert(is_pos_inf(fdim(nl::max(), nl::lowest())) && fdim(nl::max(), nl::lowest()).lo() == 0.0f);
}

// At every accuracy level: a NaN result of hypot, rhypot and the 3- and 4-operand norms is NaN
// in both limbs; an infinite operand of a norm gives +inf (+0 for the reciprocal) also next to
// a NaN, as for hypot; fmax and fmin order -0 below +0.

template <typename T>
TEST_HOST_DEVICE_FUNC bool is_nan_both(T r)
{
  return cuda::std::isnan(r.hi()) && cuda::std::isnan(r.lo());
}

template <typename T>
TEST_HOST_DEVICE_FUNC void test_norm_specials()
{
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();
  const T one  = T(1.0f);

  assert(is_nan_both(hypot(qnan, one)) && is_nan_both(rhypot(one, qnan)));
  assert(is_nan_both(norm3d(qnan, one, one)) && is_nan_both(norm4d(one, one, qnan, one)));
  assert(is_nan_both(rnorm3d(one, qnan, one)) && is_nan_both(rnorm4d(one, one, one, qnan)));
  assert(is_pos_inf(norm3d(pinf, qnan, one)) && is_pos_inf(norm3d(one, -pinf, one)));
  assert(is_pos_inf(norm4d(-pinf, qnan, one, one)) && is_pos_inf(norm4d(one, one, one, pinf)));
  assert(is_pos_zero(rnorm3d(pinf, qnan, one)) && is_pos_zero(rnorm3d(one, one, -pinf)));
  assert(is_pos_zero(rnorm4d(pinf, qnan, one, one)) && is_pos_zero(rnorm4d(one, -pinf, one, one)));
  assert(norm3d(T(2.0f), T(-3.0f), T(6.0f)) == T(7.0f) && norm4d(one, one, one, one) == T(2.0f));

  assert(is_pos_zero(fmax(T(-0.0f), T(0.0f))) && is_pos_zero(fmax(T(0.0f), T(-0.0f))));
  assert(is_neg_zero(fmin(T(-0.0f), T(0.0f))) && is_neg_zero(fmin(T(0.0f), T(-0.0f))));
}

// fp64mp2 fdim is taken on the limb pair: a difference in the low limbs alone is exact, and one
// that overflows is +inf.

TEST_HOST_DEVICE_FUNC void test_fdim_fp64mp2()
{
  using T  = cuda::fp64mp2;
  using nl = cuda::std::numeric_limits<T>;
  assert(fdim(T(1.0, 0x1p-70), T(1.0, 0x1p-72)) == T(0x1.8p-71));
  assert(is_zero(fdim(T(1.0, 0x1p-72), T(1.0, 0x1p-70))));
  assert(is_pos_inf(fdim(nl::max(), nl::lowest())) && fdim(nl::max(), nl::lowest()).lo() == 0.0);
  assert(is_nan(fdim(nl::quiet_NaN(), T(1.0))));
}

// A low operation can leave a NaN in the low limb alone. fdim returns NaN for it in either
// operand, whichever way the high limbs compare.

template <typename T>
TEST_HOST_DEVICE_FUNC void test_fdim_nan_low_limb()
{
  using F     = decltype(T{}.hi());
  const F nan = cuda::std::numeric_limits<F>::quiet_NaN();
  const T x   = T(F(1), nan);
  assert(is_nan_both(fdim(x, T(F(2)))) && is_nan_both(fdim(x, T(F(0.5)))));
  assert(is_nan_both(fdim(T(F(2)), x)) && is_nan_both(fdim(T(F(0.5)), x)));
}

// ---- error and probability functions ------------------------------------------

TEST_HOST_DEVICE_FUNC void test_erf_family()
{
  using T      = cuda::fp32mp2;
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();

  assert(erf(pinf) == T(1.0f) && erf(-pinf) == T(-1.0f) && is_nan(erf(qnan)));
  assert(is_zero(erfc(pinf)) && erfc(-pinf) == T(2.0f) && is_nan(erfc(qnan)));
  assert(is_zero(erfcx(pinf)) && is_pos_inf(erfcx(-pinf)) && is_nan(erfcx(qnan)));
  // erfcx(x) ~ 2 exp(x^2) passes the largest fp32mp2 inside the low limb of x = -0x1.2c3cbcp+3
  assert(is_finite(erfcx(T(-0x1.2c3cbcp+3f))) && erfcx(T(-0x1.2c3cbcp+3f)) > T(0x1.ffffp+127f));
  assert(is_finite(erfcx(T(-0x1.2c3cbcp+3f, -0x1p-24f))));
  assert(is_pos_inf(erfcx(T(-0x1.2c3cbcp+3f, -0x1p-23f))) && erfcx(T(-0x1.2c3cbcp+3f, -0x1p-23f)).lo() == 0.0f);
  assert(is_pos_inf(erfcx(T(-0x1.2c3cbep+3f))) && is_pos_inf(erfcx(nl::lowest())));
#if !TEST_HAS_CUDA_FAST_MATH
  // 1 / (x sqrt(pi)) at the largest arguments is a subnormal number, which --use_fast_math
  // flushes to zero on the device (FTZ)
  assert(erfcx(T(0x1p127f)) > T(0x1p-128f) && erfcx(T(0x1p127f)) < T(0x1p-127f));
  assert(erfcx((nl::max) ()) > T(0x1p-129f) && erfcx((nl::max) ()) < T(0x1p-128f));
#endif // !TEST_HAS_CUDA_FAST_MATH
  assert(normcdf(pinf) == T(1.0f) && is_zero(normcdf(-pinf)) && is_nan(normcdf(qnan)));

  assert(is_pos_inf(erfinv(T(1.0f))) && is_neg_inf(erfinv(T(-1.0f))) && is_zero(erfinv(T(0.0f))));
  assert(is_nan(erfinv(T(1.5f))) && is_nan(erfinv(T(-1.5f))) && is_nan(erfinv(qnan)) && is_nan(erfinv(pinf)));
  assert(is_pos_inf(erfcinv(T(0.0f))) && is_neg_inf(erfcinv(T(2.0f))) && is_zero(erfcinv(T(1.0f))));
  assert(is_nan(erfcinv(T(-0.5f))) && is_nan(erfcinv(T(2.5f))) && is_nan(erfcinv(qnan)) && is_nan(erfcinv(pinf)));
  // the pairs just inside the ends are finite: (2, -2^-30) is a valid pair below 2
  assert(is_finite(erfcinv(T(2.0f, -0x1p-30f)))
         && approx_eq(static_cast<double>(erfcinv(T(2.0f, -0x1p-30f))), -4.328028275800946));
  assert(is_finite(erfinv(T(1.0f, -0x1p-30f)))
         && approx_eq(static_cast<double>(erfinv(T(1.0f, -0x1p-30f))), 4.328028275800946));
  assert(is_finite(erfcinv(T(0.0f, 0.0f) + T(0x1p-30f))) && erfcinv(T(0x1p-30f)) > T(4.0f));
}

// erfc at every accuracy level: beyond |x| = 10.0546875, where erfc(|x|) < 2^-150, the result is
// exactly 0 (or 2, with a zero low limb), and a NaN in the low limb alone gives NaN.

template <typename T>
TEST_HOST_DEVICE_FUNC void test_erfc_ends()
{
  using nl = cuda::std::numeric_limits<T>;
  assert(is_pos_zero(erfc(T(0x1.41c002p+3f))) && is_pos_zero(erfc(T(11.0f))) && is_pos_zero(erfc(T(27.0f))));
  assert(erfc(T(-0x1.41c002p+3f)).hi() == 2.0f && erfc(T(-0x1.41c002p+3f)).lo() == 0.0f);
  assert(erfc(T(-27.0f)).hi() == 2.0f && erfc(T(-27.0f)).lo() == 0.0f);
#if !TEST_HAS_CUDA_FAST_MATH
  assert(erfc(T(10.0f)) > T(0.0f)); // subnormal, just below the cut-off
#endif // !TEST_HAS_CUDA_FAST_MATH
  assert(is_nan(erfc(T(1.0f, nl::quiet_NaN().hi()))) && is_nan(erfc(T(0.25f, nl::quiet_NaN().hi()))));
}

// ---- the neighbors of the end of a domain -----------------------------------------
//
// nextafter gives the last value inside a domain and the first one outside it: the function is
// finite on the one and NaN on the other. asin, acos and log1p have kernels in both types; the
// fp64mp2 fallbacks of the others round the pair to a double, which moves it onto the end.
// The neighbors of a limb have a subnormal low limb, which --use_fast_math reads as zero on the
// device for fp32mp2, so the fp32mp2 checks are left to the IEEE build.

template <class T>
TEST_HOST_DEVICE_FUNC void test_domain_neighbors()
{
  const T zero(0.0);
  const T one(1.0);
  const T two(2.0);
  const T in1  = nextafter(one, zero);
  const T out1 = nextafter(one, two);
  assert(is_finite(asin(in1)) && is_finite(asin(-in1)) && is_nan(asin(out1)) && is_nan(asin(-out1)));
  assert(is_finite(acos(in1)) && is_finite(acos(-in1)) && is_nan(acos(out1)) && is_nan(acos(-out1)));
  assert(acos(in1) > zero);
  assert(is_finite(log1p(-in1)) && log1p(-in1) < zero && is_nan(log1p(-out1)));
}

template <class T>
TEST_HOST_DEVICE_FUNC void test_domain_neighbors_fp32mp2()
{
  const T zero(0.0f);
  const T one(1.0f);
  const T two(2.0f);
  const T in1  = nextafter(one, zero);
  const T out1 = nextafter(one, two);
  assert(is_nan(acosh(in1)) && is_finite(acosh(out1)) && acosh(out1) > zero);
  assert(is_finite(atanh(in1)) && is_finite(atanh(-in1)) && is_nan(atanh(out1)) && is_nan(atanh(-out1)));
  assert(is_finite(erfinv(in1)) && is_finite(erfinv(-in1)) && is_nan(erfinv(out1)) && is_nan(erfinv(-out1)));
  assert(is_finite(erfcinv(nextafter(two, zero))) && is_nan(erfcinv(nextafter(two, T(3.0f)))));
  const T pos = nextafter(zero, one);
  const T neg = nextafter(zero, -one);
  assert(is_finite(log(pos)) && is_nan(log(neg)));
  assert(is_finite(erfcinv(pos)) && is_nan(erfcinv(neg)));
}

// ---- a zero high limb over a nonzero low limb -----------------------------------
//
// Low-accuracy arithmetic can leave one: (1, 2^-30) - 1 is (0, 2^-30) and (2^24, 0.25) - 2^24
// is (0, 0.25). Such an argument is not a zero, and the functions that return a zero argument
// with its sign, or unchanged, must not take it for one; atan2 takes such an operand for its
// low limb, sign included. Two more pairs of that arithmetic: (2^24, -0.25) - (2^24 - 1) is
// (1, -0.25), which is 0.75 and not next to the end of the domain of atanh, and the limbs of
// (2, -2) cancel, so that erfinv of it is 0.

TEST_HOST_DEVICE_FUNC void test_loose_zero_high_limb()
{
  using T = cuda::fp32mp2_low;
  const T x(0.0f, 0x1p-30f);
  assert(approx_eq(static_cast<double>(sin(x)), 0x1p-30));
  assert(approx_eq(static_cast<double>(tan(x)), 0x1p-30));
  assert(approx_eq(static_cast<double>(sinpi(x)), 3.141592653589793 * 0x1p-30));
  assert(approx_eq(static_cast<double>(erf(x)), 1.1283791670955126 * 0x1p-30));
  assert(approx_eq(static_cast<double>(sin(-x)), -0x1p-30));
  assert(approx_eq(static_cast<double>(sinpi(-x)), -3.141592653589793 * 0x1p-30));

  // fmax and fmin order two zero high limbs by the low limbs before the sign of zero
  assert(is_zero(fmax(T(0.0f, -0x1p-30f), T(-0.0f))) && is_zero(fmax(T(-0.0f), T(0.0f, -0x1p-30f))));
  assert(is_zero(fmin(T(-0.0f, 0x1p-30f), T(0.0f))) && is_zero(fmin(T(0.0f), T(-0.0f, 0x1p-30f))));
  assert(is_pos_zero(fmax(T(0.0f), T(-0.0f))) && is_neg_zero(fmin(T(0.0f), T(-0.0f))));

  // expm1, log1p, sinh, tanh, asinh and atanh return a tiny argument unchanged, and read "tiny"
  // off the high limb; log, log2, log10 and acosh read the domain off it (the logarithm of a
  // zero high limb is -inf). A low-accuracy pair whose high limb does not carry the value is
  // renormalized before it reaches them. The trigonometric and inverse trigonometric functions
  // and the pair kernels of the norms take an operand with a zero high limb for its low limb.
  const T loose[] = {T(0.0f, 0.25f), T(-0.0f, 0.25f), T(16777216.0f, 0.25f) - T(16777216.0f)};
  for (int i = 0; i < 3; ++i)
  {
    const T q = loose[i];
    assert(approx_eq(static_cast<double>(expm1(q)), 0.2840254166877415));
    assert(approx_eq(static_cast<double>(log1p(q)), 0.22314355131420976));
    assert(approx_eq(static_cast<double>(sinh(q)), 0.2526123168081683));
    assert(approx_eq(static_cast<double>(tanh(q)), 0.24491866240370913));
    assert(approx_eq(static_cast<double>(asinh(q)), 0.24746646154726346));
    assert(approx_eq(static_cast<double>(atanh(q)), 0.25541281188299536));
    assert(approx_eq(static_cast<double>(expm1(-q)), -0.22119921692859512));
    assert(approx_eq(static_cast<double>(log1p(-q)), -0.2876820724517809));
    assert(approx_eq(static_cast<double>(tanh(-q)), -0.24491866240370913));
    assert(approx_eq(static_cast<double>(log(q)), -1.3862943611198906));
    assert(approx_eq(static_cast<double>(log2(q)), -2.0));
    assert(approx_eq(static_cast<double>(log10(q)), -0.6020599913279624));
    assert(approx_eq(static_cast<double>(sin(q)), 0.24740395925452294));
    assert(approx_eq(static_cast<double>(cos(q)), 0.9689124217106447));
    assert(approx_eq(static_cast<double>(tan(q)), 0.25534192122103627));
    assert(approx_eq(static_cast<double>(sinpi(q)), 0.7071067811865476));
    assert(approx_eq(static_cast<double>(cospi(q)), 0.7071067811865476));
    assert(approx_eq(static_cast<double>(asin(q)), 0.25268025514207865));
    assert(approx_eq(static_cast<double>(acos(q)), 1.318116071652818));
    assert(approx_eq(static_cast<double>(atan(q)), 0.24497866312686414));
    assert(approx_eq(static_cast<double>(sin(-q)), -0.24740395925452294));
    assert(approx_eq(static_cast<double>(atan(-q)), -0.24497866312686414));
    // exp, exp2 and exp10 take the size of such a pair from the sum of its limbs; cosh is
    // renormalized like sinh
    assert(approx_eq(static_cast<double>(exp(q)), 1.2840254166877414));
    assert(approx_eq(static_cast<double>(exp2(q)), 1.189207115002721));
    assert(approx_eq(static_cast<double>(exp10(q)), 1.7782794100389228));
    assert(approx_eq(static_cast<double>(cosh(q)), 1.0314130998795732));
    assert(approx_eq(static_cast<double>(cosh(-q)), 1.0314130998795732));
    assert(approx_eq(static_cast<double>(rhypot(q, T(0.0f))), 4.0));
    assert(approx_eq(static_cast<double>(norm3d(q, T(0.0f), T(0.0f))), 0.25));
    assert(approx_eq(static_cast<double>(rnorm3d(T(0.0f), -q, T(0.0f))), 4.0));
    assert(approx_eq(static_cast<double>(norm4d(T(0.0f), T(0.0f), q, T(0.0f))), 0.25));
    assert(approx_eq(static_cast<double>(rnorm4d(q, T(0.0f), T(0.0f), T(0.0f))), 4.0));
    // also next to an operand whose high limb is far below it, or far above it
    assert(approx_eq(static_cast<double>(rhypot(q, T(0x1p-100f))), 4.0));
    assert(approx_eq(static_cast<double>(norm3d(q, T(0x1p-100f), T(0.0f))), 0.25));
    assert(approx_eq(static_cast<double>(rnorm3d(T(0x1p-100f), T(0.0f), -q)), 4.0));
    assert(approx_eq(static_cast<double>(norm4d(T(0x1p-100f), q, T(0.0f), q)), 0.35355339059327379));
    assert(approx_eq(static_cast<double>(norm3d(q, T(3.0f), T(4.0f))), 5.0062460986251967));
    assert(approx_eq(static_cast<double>(norm3d(q, T(0x1p100f), T(0.0f))), 0x1p100));
  }
  // exp, exp2 and exp10 renormalize a pair whose high limb is far from its value before they
  // reduce it. Limbs that cancel: (2^25, 2 - 2^25) is 2. Limbs of like size: (-255 - 2^-16, 257)
  // is 2 - 2^-16. Limbs in the wrong order: (2^-30, 1).
  const T two_cancel(0x1p25f, 2.0f - 0x1p25f);
  assert(same_limbs(exp(two_cancel), exp(T(2.0f))) && same_limbs(exp(-two_cancel), exp(T(-2.0f))));
  assert(same_limbs(exp2(two_cancel), exp2(T(2.0f))) && same_limbs(exp10(two_cancel), exp10(T(2.0f))));
  assert(approx_eq(static_cast<double>(exp(two_cancel)), 7.38905609893065));
  assert(approx_eq(static_cast<double>(exp10(-two_cancel)), 0.01));
  const T two_like(-0x1.fe0002p+7f, 257.0f);
  const T two_like_normalized(0x1.ffffp+0f, 0.0f);
  assert(same_limbs(exp(two_like), exp(two_like_normalized)));
  assert(same_limbs(exp2(two_like), exp2(two_like_normalized)));
  assert(same_limbs(exp10(two_like), exp10(two_like_normalized)));
  assert(approx_eq(static_cast<double>(exp2(two_like)), 3.9999576938772576));
  assert(same_limbs(exp2(T(0x1p-30f, 1.0f)), exp2(T(1.0f, 0x1p-30f))));
  assert(approx_eq(static_cast<double>(exp(T(0.0f, 3.0f))), 20.085536923187668));
  assert(approx_eq(static_cast<double>(exp10(T(1.0f, 0.5f))), 31.622776601683793));
  assert(approx_eq(static_cast<double>(cosh(T(0.0f, -50.0f))), 2.592352764293536e+21));
  // limbs that cancel: (2^25, 2 - 2^25) is 2, which the high limb is far from
  assert(approx_eq(static_cast<double>(cosh(T(0x1p25f, 2.0f - 0x1p25f))), 3.7621956910836314));
  assert(approx_eq(static_cast<double>(cosh(T(-0x1p25f, 0x1p25f - 2.0f))), 3.7621956910836314));
  assert(approx_eq(static_cast<double>(sin(T(0.0f, 3.0f))), 0.1411200080598672));
  assert(approx_eq(static_cast<double>(acosh(T(0.0f, 1.5f))), 0.9624236501192069));
  // acosh decides x < 1 on both limbs: (1 - 2^-24, 2^-23) is 1 + 2^-24, and (1, -2^-30) is below 1
  assert(approx_eq(static_cast<double>(acosh(T(0x1.fffffep-1f, 0x1p-23f))), 0.00034526698128628427));
  assert(is_nan(acosh(T(1.0f, -0x1p-30f))) && is_nan(acosh(T(0x1.fffffep-1f, 0x1p-26f))));
  // a high limb far below the low limb, and limbs of like size
  assert(approx_eq(static_cast<double>(expm1(T(0x1p-60f, 0.25f))), 0.2840254166877415));
  assert(approx_eq(static_cast<double>(log1p(T(-0x1p-40f, 0x1p-9f))), 0.0019512201303540276));
  assert(approx_eq(static_cast<double>(asinh(T(0.125f, 0.125f))), 0.24746646154726346));
  // a zero keeps its sign, and a low limb that is not finite is left where it is
  assert(is_neg_zero(expm1(T(-0.0f))) && is_neg_zero(log1p(T(-0.0f))) && is_neg_zero(sinh(T(-0.0f))));
  assert(is_neg_zero(tanh(T(-0.0f))) && is_neg_zero(asinh(T(-0.0f))) && is_neg_zero(atanh(T(-0.0f))));
  assert(is_nan(expm1(T(0.0f, cuda::std::numeric_limits<float>::quiet_NaN()))));

  // atan2: a loose operand on either side, and on both
  const double pi = 3.141592653589793;
  const T m(0.0f, -0x1p-30f);
  assert(approx_eq(static_cast<double>(atan2(T(0.0f), m)), pi));
  assert(approx_eq(static_cast<double>(atan2(T(-0.0f), m)), -pi));
  assert(is_pos_zero(atan2(T(0.0f), x)) && is_neg_zero(atan2(T(-0.0f), x)));
  assert(approx_eq(static_cast<double>(atan2(x, T(0.0f))), 0.5 * pi));
  assert(approx_eq(static_cast<double>(atan2(m, T(0.0f))), -0.5 * pi));
  assert(approx_eq(static_cast<double>(atan2(x, x)), 0.25 * pi));
  assert(approx_eq(static_cast<double>(atan2(x, m)), 0.75 * pi));
  assert(approx_eq(static_cast<double>(atan2(m, m)), -0.75 * pi));
  assert(approx_eq(static_cast<double>(atan2(x, T(1.0f))), 0x1p-30));
  // to within 2^-32: a result that dropped the low limb of m is 2^-30 away
  assert(cuda::std::fabs(static_cast<double>(atan2(m, T(-1.0f))) - (-pi + 0x1p-30)) <= 0x1p-32);
  assert(cuda::std::fabs(static_cast<double>(atan2(T(1.0f), m)) - (0.5 * pi + 0x1p-30)) <= 0x1p-32);

  assert(approx_eq(static_cast<double>(atanh(T(1.0f, -0.25f))), 0.97295507452765662));
  assert(approx_eq(static_cast<double>(atanh(T(-1.0f, 0.25f))), -0.97295507452765662));
  assert(is_pos_zero(erfinv(T(2.0f, -2.0f))));

  // frexp, ilogb and logb take the exponent from the larger limb. fma leaves a zero high limb
  // when the high limbs of x y and z cancel: x y - z is 2^-46 here.
  const T f = fma(T(0x1.000002p0f), T(0x1.000002p0f), T(-0x1.000004p0f));
  int n     = 0;
  T fr      = frexp(f, &n);
  assert(fr.hi() == 0.5f && fr.lo() == 0.0f && n == -45);
  assert(ilogb(f) == -46 && logb(f).hi() == -46.0f);
  fr = frexp(m, &n);
  assert(fr.hi() == -0.5f && fr.lo() == 0.0f && n == -29);
  assert(ilogb(m) == -30 && logb(m).hi() == -30.0f);
  fr = frexp(T(-0.0f), &n);
  assert(is_neg_zero(fr) && n == 0);

  using D = cuda::fp64mp2_low;
  const D w(0.0, 0.25);
  D frd = frexp(D(0.0, -0x1p-600), &n);
  assert(frd.hi() == -0.5 && frd.lo() == 0.0 && n == -599);
  assert(ilogb(w) == -2 && logb(-w).hi() == -2.0);
  // fp64mp2_low cbrt and rcbrt read their argument as the norms do: a zero high limb of either sign
  // over a low limb of either sign, and a high limb far below the low one
  assert(approx_eq(static_cast<double>(cbrt(w)), 0.62996052494743658));
  assert(approx_eq(static_cast<double>(rcbrt(-w)), -1.5874010519681994));
  assert(approx_eq(static_cast<double>(cbrt(D(-0.0, 0.25))), 0.62996052494743658));
  assert(approx_eq(static_cast<double>(rcbrt(D(0x1p-600, 0.25))), 1.5874010519681994));
  D cr = cbrt(D(0.0, -0x1p-600));
  assert(cr.hi() == -0x1p-200 && cr.lo() == 0.0);
  cr = rcbrt(D(0.0, 0x1p-600));
  assert(cr.hi() == 0x1p200 && cr.lo() == 0.0);
  // fp64mp2_low hypot, rhypot and the norms, also next to an operand whose high limb is far below it
  assert(approx_eq(static_cast<double>(hypot(w, D(0.0))), 0.25));
  assert(approx_eq(static_cast<double>(hypot(w, D(0x1p-600))), 0.25));
  assert(approx_eq(static_cast<double>(rhypot(-w, D(0x1p-600))), 4.0));
  assert(approx_eq(static_cast<double>(norm3d(w, D(0x1p-600), D(0.0))), 0.25));
  assert(approx_eq(static_cast<double>(rnorm3d(D(0x1p-600), D(0.0), -w)), 4.0));
  assert(approx_eq(static_cast<double>(norm4d(D(0x1p-600), w, D(0.0), w)), 0.35355339059327379));
  assert(approx_eq(static_cast<double>(norm3d(w, D(3.0), D(4.0))), 5.0062460986251967));

  // A low limb above the high limb in magnitude: the norms read the operand with its limbs
  // exchanged, so a high limb far below the low one does not set the scale, and an infinity
  // in the low limb alone is an infinite operand.
  const float finf = cuda::std::numeric_limits<float>::infinity();
  const T below(0x1p-80f, 3.0f);
  assert(approx_eq(static_cast<double>(rhypot(below, T(4.0f))), 0.2));
  assert(approx_eq(static_cast<double>(norm3d(T(0.0f), below, T(4.0f))), 5.0));
  assert(approx_eq(static_cast<double>(rnorm4d(T(4.0f), T(0.0f), T(0.0f), -below)), 0.2));
  assert(is_zero(rhypot(T(1.0f, finf), T(0.0f))) && is_pos_inf(norm3d(T(-1.0f, finf), T(2.0f), T(0.0f))));
  assert(is_pos_inf(norm4d(T(0.0f), T(1.0f, -finf), T(0.0f), T(0.0f)))
         && is_zero(rnorm3d(T(1.0f, finf), T(2.0f), T(0.0f))));

  const double dinf = cuda::std::numeric_limits<double>::infinity();
  const D dbelow(0x1p-600, 3.0);
  assert(approx_eq(static_cast<double>(hypot(dbelow, D(4.0))), 5.0));
  assert(approx_eq(static_cast<double>(rhypot(dbelow, D(4.0))), 0.2));
  assert(approx_eq(static_cast<double>(norm3d(D(0.0), dbelow, D(4.0))), 5.0));
  assert(approx_eq(static_cast<double>(rnorm4d(D(4.0), D(0.0), D(0.0), -dbelow)), 0.2));
  assert(is_pos_inf(hypot(D(1.0, dinf), D(0.0))) && is_pos_inf(hypot(D(-1.0, dinf), D(2.0))));
  assert(is_zero(rhypot(D(1.0, dinf), D(0.0))) && is_pos_inf(norm3d(D(-1.0, dinf), D(2.0), D(0.0))));
  assert(is_pos_inf(norm4d(D(0.0), D(1.0, -dinf), D(0.0), D(0.0))) && is_zero(rnorm3d(D(1.0, dinf), D(2.0), D(0.0))));

  // The fp64mp2_low functions that share the fp32mp2 kernels repair their argument the same way.
  const D loose64[] = {D(0.0, 0.25), D(-0.0, 0.25), D(0x1p53, 0.25) - D(0x1p53)};
  for (int i = 0; i < 3; ++i)
  {
    const D q = loose64[i];
    assert(approx_eq(static_cast<double>(expm1(q)), 0.2840254166877415));
    assert(approx_eq(static_cast<double>(log1p(q)), 0.22314355131420976));
    assert(approx_eq(static_cast<double>(expm1(-q)), -0.22119921692859512));
    assert(approx_eq(static_cast<double>(log1p(-q)), -0.2876820724517809));
    assert(approx_eq(static_cast<double>(log(q)), -1.3862943611198906));
    assert(approx_eq(static_cast<double>(log2(q)), -2.0));
    assert(approx_eq(static_cast<double>(log10(q)), -0.6020599913279624));
    assert(approx_eq(static_cast<double>(sin(q)), 0.24740395925452294));
    assert(approx_eq(static_cast<double>(cos(q)), 0.9689124217106447));
    assert(approx_eq(static_cast<double>(tan(q)), 0.25534192122103627));
    assert(approx_eq(static_cast<double>(asin(q)), 0.25268025514207865));
    assert(approx_eq(static_cast<double>(acos(q)), 1.318116071652818));
    assert(approx_eq(static_cast<double>(atan(q)), 0.24497866312686414));
    assert(approx_eq(static_cast<double>(sin(-q)), -0.24740395925452294));
    assert(approx_eq(static_cast<double>(atan(-q)), -0.24497866312686414));
    assert(approx_eq(static_cast<double>(exp(q)), 1.2840254166877414));
    assert(approx_eq(static_cast<double>(exp2(q)), 1.189207115002721));
    assert(approx_eq(static_cast<double>(exp10(q)), 1.7782794100389228));
    assert(approx_eq(static_cast<double>(atan2(q, D(1.0))), 0.24497866312686414));
    assert(approx_eq(static_cast<double>(atan2(D(1.0), -q)), 1.8157749899217608));
    assert(approx_eq(static_cast<double>(sinh(q)), 0.2526123168081683));
    assert(approx_eq(static_cast<double>(cosh(q)), 1.0314130998795732));
    assert(approx_eq(static_cast<double>(tanh(q)), 0.24491866240370913));
    assert(approx_eq(static_cast<double>(asinh(q)), 0.24746646154726346));
    assert(approx_eq(static_cast<double>(atanh(q)), 0.25541281188299536));
    assert(approx_eq(static_cast<double>(sinh(-q)), -0.2526123168081683));
    assert(approx_eq(static_cast<double>(atanh(-q)), -0.25541281188299536));
    assert(approx_eq(static_cast<double>(acosh(q + D(1.0))), 0.6931471805599453));
    // these add the limbs of their argument, so they need no repair
    assert(approx_eq(static_cast<double>(sinpi(q)), 0.7071067811865476));
    assert(approx_eq(static_cast<double>(cospi(q)), 0.7071067811865476));
  }
  // limbs of like size that do not cancel: the sum of two normalized pairs is (2, -1.5), which is 0.5
  const D v = D(0x1.0000000000001p53, -0.75) + D(-0x1p53, -0.75);
  assert(approx_eq(static_cast<double>(v), 0.5));
  assert(approx_eq(static_cast<double>(sin(v)), 0.479425538604203));
  assert(approx_eq(static_cast<double>(cos(v)), 0.8775825618903728));
  assert(approx_eq(static_cast<double>(asin(v)), 0.5235987755982989));
  assert(approx_eq(static_cast<double>(acos(v)), 1.0471975511965979));
  assert(approx_eq(static_cast<double>(atan(v)), 0.4636476090008061));
  assert(approx_eq(static_cast<double>(atan2(D(1.0), v)), 1.1071487177940904));
  assert(approx_eq(static_cast<double>(sinh(v)), 0.5210953054937474));
  assert(approx_eq(static_cast<double>(cosh(v)), 1.1276259652063807));
  // limbs that cancel: (2^54, 2 - 2^54) is 2, which the high limb is far from
  assert(approx_eq(static_cast<double>(cosh(D(0x1p54, 2.0 - 0x1p54))), 3.7621956910836314));
  assert(approx_eq(static_cast<double>(cosh(D(-0x1p54, 0x1p54 - 2.0))), 3.7621956910836314));
  assert(approx_eq(static_cast<double>(tanh(v)), 0.46211715726000974));
  assert(approx_eq(static_cast<double>(asinh(v)), 0.48121182505960347));
  assert(approx_eq(static_cast<double>(atanh(v)), 0.5493061443340549));
  assert(approx_eq(static_cast<double>(atan2(v, D(1.0))), 0.4636476090008061));
  assert(approx_eq(static_cast<double>(log(v)), -0.6931471805599453));
  assert(approx_eq(static_cast<double>(expm1(v)), 0.6487212707001282));
  // limbs that overlap by a few bits: (1 + 2^-52, -9 * 2^-55) is 1 - 2^-55, inside the domain of
  // asin and acos although its high limb is above 1
  const D below_one(0x1.0000000000001p+0, -0x1.2p-52);
  assert(approx_eq(static_cast<double>(asin(below_one)), 1.5707963193443160));
  assert(approx_eq(static_cast<double>(acos(below_one)), 7.450580596923828e-09));
  assert(approx_eq(static_cast<double>(asin(-below_one)), -1.5707963193443160));
  // any overlap is taken out: a pair that is not normalized gives the result of the normalized
  // pair of the same value, limb for limb
  const D overlap[]    = {D(0.5, 0x1p-30), D(0.5, -0x1p-25), D(0x1.8p-1, 0x1p-50), D(0x1.0000000000001p-1, -0x1.2p-53)};
  const D normalized[] = {
    D(0x1.00000008p-1, 0.0), D(0x1.fffffep-2, 0.0), D(0x1.8000000000008p-1, 0.0), D(0.5, -0x1p-56)};
  for (int i = 0; i < 4; ++i)
  {
    const D q = overlap[i];
    const D r = normalized[i];
    assert(same_limbs(sin(q), sin(r)) && same_limbs(cos(q), cos(r)) && same_limbs(tan(q), tan(r)));
    assert(same_limbs(asin(q), asin(r)) && same_limbs(acos(q), acos(r)) && same_limbs(atan(q), atan(r)));
    assert(same_limbs(log(q), log(r)) && same_limbs(log2(q), log2(r)) && same_limbs(log10(q), log10(r)));
    assert(same_limbs(log1p(q), log1p(r)) && same_limbs(expm1(q), expm1(r)));
    assert(same_limbs(exp(q), exp(r)) && same_limbs(exp2(q), exp2(r)) && same_limbs(exp10(q), exp10(r)));
    assert(same_limbs(atan2(q, D(1.0)), atan2(r, D(1.0))) && same_limbs(atan2(D(1.0), q), atan2(D(1.0), r)));
  }
  // exp, exp2 and exp10 of limbs that cancel ((2^54, 2 - 2^54) is 2), of limbs of like size
  // ((-255 - 2^-45, 257) is 2 - 2^-45) and of limbs in the wrong order
  const D dtwo_cancel(0x1p54, 2.0 - 0x1p54);
  assert(same_limbs(exp(dtwo_cancel), exp(D(2.0))) && same_limbs(exp(-dtwo_cancel), exp(D(-2.0))));
  assert(same_limbs(exp2(dtwo_cancel), exp2(D(2.0))) && same_limbs(exp10(dtwo_cancel), exp10(D(2.0))));
  assert(approx_eq(static_cast<double>(exp(dtwo_cancel)), 7.38905609893065));
  assert(approx_eq(static_cast<double>(exp10(-dtwo_cancel)), 0.01));
  const D dtwo_like(-0x1.fe00000000001p+7, 257.0);
  const D dtwo_like_normalized(0x1.fffffffffff8p+0, 0.0);
  assert(same_limbs(exp(dtwo_like), exp(dtwo_like_normalized)));
  assert(same_limbs(exp2(dtwo_like), exp2(dtwo_like_normalized)));
  assert(same_limbs(exp10(dtwo_like), exp10(dtwo_like_normalized)));
  assert(same_limbs(exp2(D(0x1p-30, 1.0)), exp2(D(1.0, 0x1p-30))));
  assert(approx_eq(static_cast<double>(expm1(D(0x1p-150, 0.25))), 0.2840254166877415));
  assert(approx_eq(static_cast<double>(log1p(D(-0x1p-100, 0x1p-9))), 0.0019512201303540276));
  assert(is_neg_zero(expm1(D(-0.0))) && is_neg_zero(log1p(D(-0.0))) && is_neg_zero(sin(D(-0.0))));
  assert(is_neg_zero(tan(D(-0.0))) && is_neg_zero(asin(D(-0.0))) && is_neg_zero(atan(D(-0.0))));
  assert(is_nan(expm1(D(0.0, cuda::std::numeric_limits<double>::quiet_NaN()))));

  // An infinity in the low limb alone, which a low-accuracy operation can leave, is that
  // infinity to the functions that repair their argument; in fp64mp2 a NaN in the low limb
  // alone is a NaN to them.
  assert(is_pos_inf(log(T(0.0f, finf))) && is_pos_inf(log1p(T(5.0f, finf))) && is_pos_inf(expm1(T(-0.0f, finf))));
  assert(is_nan(log(T(0.0f, -finf))) && approx_eq(static_cast<double>(expm1(T(0.0f, -finf))), -1.0));
  assert(is_pos_inf(log(D(0.0, dinf))) && is_pos_inf(log2(D(5.0, dinf))) && is_pos_inf(log10(D(-0.0, dinf))));
  assert(is_pos_inf(log1p(D(0.0, dinf))) && is_pos_inf(expm1(D(0.0, dinf))) && is_nan(log(D(0.0, -dinf))));
  assert(approx_eq(static_cast<double>(expm1(D(5.0, -dinf))), -1.0));
  assert(approx_eq(static_cast<double>(atan(D(0.0, dinf))), 1.5707963267948966));
  assert(is_nan(log(D(0.0, cuda::std::numeric_limits<double>::quiet_NaN()))));
}

// ---- log1p at the top of the range ------------------------------------------------
//
// A finite pair can sum with 1 to a value that rounds up to infinity: (max, half an ulp of max)
// lies halfway between max and 2^128 (fp32mp2) or 2^1024 (fp64mp2). log1p of it is log of it,
// just below 128 ln 2 or 1024 ln 2.

template <class T, class F>
TEST_HOST_DEVICE_FUNC void test_log1p_top()
{
  const F maxn = (cuda::std::numeric_limits<F>::max)();
  if constexpr (sizeof(F) == 4)
  {
    assert(approx_eq(static_cast<double>(log1p(T(maxn, F(0x1p103f)))), 88.722839111673));
    assert(approx_eq(static_cast<double>(log1p(T(maxn))), 88.72283905206835));
  }
  else
  {
    assert(approx_eq(static_cast<double>(log1p(T(maxn, F(0x1p970)))), 709.782712893384));
    assert(approx_eq(static_cast<double>(log1p(T(maxn))), 709.782712893384));
  }
}

// ---- llrint and llround at the ends of long long --------------------------------
//
// -2^63 + lo and 2^63 - |lo| are in range although their high limb is not below 2^63, and
// so is a pair below 2^63 whose rounding carries into the high limb.

template <class T, class F>
TEST_HOST_DEVICE_FUNC void test_llrint_ends()
{
  const long long llmax = (cuda::std::numeric_limits<long long>::max)();
  const long long llmin = (cuda::std::numeric_limits<long long>::min)();
  // half an ulp of the limb below 2^63
  const long long half = 1LL << (62 - cuda::std::numeric_limits<F>::digits);
  const F fhalf        = static_cast<F>(half);
  const F p63          = F(0x1p63);
  const F below        = p63 - F(2) * fhalf;

  assert(llrint(T(-p63)) == llmin && llround(T(-p63)) == llmin);
  assert(llrint(T(-p63, F(1))) == llmin + 1 && llround(T(-p63, F(1))) == llmin + 1);
  assert(llrint(T(-p63, fhalf)) == llmin + half && llround(T(-p63, fhalf)) == llmin + half);
  assert(llrint(T(p63, F(-1))) == llmax && llround(T(p63, F(-1))) == llmax);
  assert(llrint(T(p63, -fhalf)) == llmax - half + 1 && llround(T(p63, -fhalf)) == llmax - half + 1);
  // ties: to even for llrint, away from zero for llround
  assert(llrint(T(-p63, F(0.5))) == llmin && llround(T(-p63, F(0.5))) == llmin);
  assert(llrint(T(-p63, F(1.5))) == llmin + 2 && llround(T(-p63, F(1.5))) == llmin + 1);
  assert(llrint(T(p63, F(-1.5))) == llmax - 1 && llround(T(p63, F(-1.5))) == llmax);
  // the rounded pair is renormalized to (2^63, -half)
  assert(llrint(T(below, fhalf)) == llmax - half + 1);
  assert(llround(T(below, fhalf)) == llmax - half + 1);
  assert(llrint(T(-below, -fhalf)) == llmin + half);
  // out of range either way: the scalar function's value on the high limb
  assert(llrint(T(p63)) == ::cuda::std::llrint(0x1p63));
  assert(llround(T(-p63, F(-1))) == ::cuda::std::llround(-0x1p63));
  assert(llrint(T(p63, F(-0.25))) == ::cuda::std::llrint(0x1p63));
  // a NaN or an infinity in the low limb alone: the scalar function's value for it
  const F nan     = cuda::std::numeric_limits<F>::quiet_NaN();
  const F inf     = cuda::std::numeric_limits<F>::infinity();
  const double dn = static_cast<double>(nan);
  const double di = static_cast<double>(inf);
  assert(llrint(T(F(1), nan)) == ::cuda::std::llrint(dn) && llround(T(F(1), nan)) == ::cuda::std::llround(dn));
  assert(llrint(T(F(1), inf)) == ::cuda::std::llrint(di) && llround(T(F(1), -inf)) == ::cuda::std::llround(-di));
#if LONG_MAX > 0x7fffffffL
  assert(lrint(T(F(1), nan)) == ::cuda::std::lrint(dn) && lround(T(F(1), nan)) == ::cuda::std::lround(dn));
#endif

  // lrint and lround at the ends of a 32-bit long: exact inside it. A value outside it gives the
  // platform's lrint and lround of the same double, which is the value itself where long has 64 bits.
  // The differences are exact pairs of either limb type.
  const T p31(F(0x1p31));
  const T m31(F(-0x1p31));
  const T one(F(1));
  const T tie(F(0.5));
  assert(lrint(p31 - one) == 0x7fffffffL && lround(p31 - one) == 0x7fffffffL);
  assert(lrint(m31) == -0x7fffffffL - 1 && lround(m31) == -0x7fffffffL - 1);
  assert(lrint(m31 - tie) == -0x7fffffffL - 1 && lround(m31 + tie) == -0x7fffffffL - 1);
  assert(lrint(p31) == ::cuda::std::lrint(0x1p31) && lround(p31) == ::cuda::std::lround(0x1p31));
  assert(lrint(p31 - tie) == ::cuda::std::lrint(0x1p31 - 0.5));
  assert(lround(p31 - tie) == ::cuda::std::lround(0x1p31 - 0.5));
  assert(lround(m31 - tie) == ::cuda::std::lround(-0x1p31 - 0.5));
  assert(lrint(m31 - one) == ::cuda::std::lrint(-0x1p31 - 1.0));
}

// ---- the integer roundings of fp64mp2 read both limbs ---------------------------
//
// Each of these pairs rounds to another integer once it is rounded to a double.

TEST_HOST_DEVICE_FUNC void test_integer_rounding_fp64mp2()
{
  using T             = cuda::fp64mp2;
  const long long p53 = 1LL << 53;
  const long long p62 = 1LL << 62;

  // the low limb decides which side of a half the value is on
  assert(llrint(T(0.5, 0x1p-60)) == 1 && llround(T(0.5, 0x1p-60)) == 1);
  assert(llrint(T(0.5, -0x1p-60)) == 0 && llround(T(0.5, -0x1p-60)) == 0);
  assert(llrint(T(-0.5, 0x1p-60)) == 0 && llround(T(-0.5, 0x1p-60)) == 0);
  assert(llrint(T(-0.5, -0x1p-60)) == -1 && llround(T(-0.5, -0x1p-60)) == -1);
  assert(llrint(T(2.5, 0x1p-60)) == 3 && llrint(T(2.5, -0x1p-60)) == 2 && llrint(T(2.5)) == 2);
  assert(lrint(T(2.5, 0x1p-60)) == 3 && lround(T(2.5, -0x1p-60)) == 2 && lround(T(2.5)) == 3);
  // an integer of more than 53 bits is returned as it is
  assert(llrint(T(0x1p53, 1.0)) == p53 + 1 && llround(T(0x1p53, 1.0)) == p53 + 1);
  assert(llrint(T(-0x1p53, -1.0)) == -p53 - 1 && llround(T(-0x1p53, -1.0)) == -p53 - 1);
  assert(llrint(T(0x1p62, 3.0)) == p62 + 3 && llround(T(0x1p62, -3.0)) == p62 - 3);
  // and the fraction is the low limb's: ties to even for llrint, away from zero for llround
  assert(llrint(T(0x1p62, 0.5)) == p62 && llround(T(0x1p62, 0.5)) == p62 + 1);
  assert(llrint(T(0x1p62, 1.5)) == p62 + 2 && llround(T(0x1p62, 1.5)) == p62 + 2);
  assert(llrint(T(0x1p62, -0.5)) == p62 && llround(T(0x1p62, -0.5)) == p62);
  assert(llrint(T(-0x1p62, -0.5)) == -p62 && llround(T(-0x1p62, -0.5)) == -p62 - 1);
  assert(llrint(T(0x1p62, 0.75)) == p62 + 1 && llround(T(0x1p62, 0.25)) == p62);
#if LONG_MAX > 0x7fffffffL
  assert(lrint(T(0x1p53, 1.0)) == p53 + 1 && lround(T(0x1p62, 0.5)) == p62 + 1);
#endif
}

// ---- low-accuracy arguments at the top of the range ----------------------------------
//
// The functions that renormalize an argument of fpmp2_accuracy::low leave a pair of finite limbs
// that sum to an infinity as it is: the low limb of the renormalized pair would be NaN. (max, half
// an ulp of max) is such a pair, and it is normalized. The limbs of (max, 2^-18 max) overlap.
// The limbs of (max, -17.5 ulp(max)) sum to max - 17.5 ulp(max), which rounds to max - 17 ulp(max),
// but a two-sum that recovers max from that and -17.5 ulp(max) rounds it to an infinity.

template <class T, class F>
TEST_HOST_DEVICE_FUNC void test_low_limb_sum_overflows()
{
  using nl             = cuda::std::numeric_limits<F>;
  const F maxn         = (cuda::std::numeric_limits<F>::max)();
  constexpr F half_ulp = cuda::std::ldexp(F(1), nl::max_exponent - nl::digits - 1);
  const T top[]        = {T(maxn, half_ulp), T(maxn, maxn * F(0x1p-18f))};
  const int top_size   = 2;
  for (int i = 0; i < top_size; ++i)
  {
    const T x = top[i];
    assert(is_pos_inf(exp(x)) && is_pos_inf(exp2(x)) && is_pos_inf(exp10(x)) && is_pos_inf(expm1(x)));
    assert(exp(x).lo() == 0 && exp2(x).lo() == 0 && exp10(x).lo() == 0 && expm1(x).lo() == 0);
    assert(is_zero(exp(-x)) && is_zero(exp2(-x)) && is_zero(exp10(-x)) && is_minus_one(expm1(-x)));
    assert(is_finite(log(x)) && is_finite(log2(x)) && is_finite(log10(x)) && is_finite(log1p(x)));
  }
  const F ulp        = 2 * half_ulp;
  const T tie[]      = {T(maxn, F(-17.5) * ulp), T(F(-17.5) * ulp, maxn)};
  const T tie_normal = T(maxn - F(17) * ulp, F(-0.5) * ulp);
  for (int i = 0; i < 2; ++i)
  {
    const T x = tie[i];
    assert(is_pos_inf(exp(x)) && is_pos_inf(exp2(x)) && is_pos_inf(exp10(x)) && is_pos_inf(expm1(x)));
    assert(is_zero(exp(-x)) && is_zero(exp2(-x)) && is_zero(exp10(-x)) && is_minus_one(expm1(-x)));
    assert(same_limbs(log(x), log(tie_normal)) && same_limbs(log2(x), log2(tie_normal)));
    assert(same_limbs(log10(x), log10(tie_normal)) && same_limbs(log1p(x), log1p(tie_normal)));
    if constexpr (sizeof(F) == 8)
    {
      assert(same_limbs(sin(x), sin(tie_normal)) && same_limbs(atan(-x), atan(-tie_normal)));
    }
  }
}

// ---- modf and the classification predicates on loose pairs --------------------

TEST_HOST_DEVICE_FUNC void test_modf_and_classify()
{
  using T      = cuda::fp32mp2;
  using nl     = cuda::std::numeric_limits<T>;
  const T pinf = nl::infinity();
  const T qnan = nl::quiet_NaN();

  T ip;
  T fr = modf(pinf, &ip);
  assert(is_pos_zero(fr) && is_pos_inf(ip));
  fr = modf(-pinf, &ip);
  assert(is_neg_zero(fr) && is_neg_inf(ip));
  fr = modf(qnan, &ip);
  assert(is_nan(fr) && is_nan(ip));
  fr = modf(T(-2.5f), &ip);
  assert(fr == T(-0.5f) && ip == T(-2.0f));
  fr = modf(T(-3.0f), &ip);
  assert(is_neg_zero(fr) && ip == T(-3.0f));

  // a loose pair (low limb outside the renormalized contract) classifies by both limbs
  assert(cuda::fpmp_isnan(T(1.0f, nl::quiet_NaN().hi())) != 0);
  assert(cuda::fpmp_isinf(T(1.0f, nl::infinity().hi())) != 0);
  assert(cuda::fpmp_isfinite(T(1.0f, nl::infinity().hi())) == 0);
  assert(cuda::fpmp_isfinite(T(1.0f, 2.0f)) != 0);
  // and the integer conversions route such a pair to the scalar fallback instead of UB
  (void) llrint(T(1.0f, nl::quiet_NaN().hi()));
  (void) llround(T(1.0f, nl::infinity().hi()));

  // A head of exactly +-2^63 is in range when the tail points inward, with the tail rounded
  // as part of the pair (rint ties to even, round ties away from zero).
  assert(llrint(T(-0x1p63f, 1.0f)) == LLONG_MIN + 1);
  assert(llround(T(-0x1p63f, 1.0f)) == LLONG_MIN + 1);
  assert(llrint(T(-0x1p63f, 0.0f)) == LLONG_MIN);
  assert(llrint(T(0x1p63f, -1.0f)) == LLONG_MAX);
  assert(llround(T(0x1p63f, -1.0f)) == LLONG_MAX);
  assert(llrint(T(0x1p63f, -0x1p39f)) == LLONG_MAX - 0x7FFFFFFFFFLL); // 2^63 - 2^39, the head itself
  assert(llrint(T(0x1p63f, -2.5f)) == LLONG_MAX - 1); // ties to even: 2^63 - 2
  assert(llround(T(0x1p63f, -2.5f)) == LLONG_MAX - 1); // ties away from zero: 2^63 - 2
  assert(llrint(T(0x1p63f, -1.5f)) == LLONG_MAX - 1); // ties to even: 2^63 - 2
  assert(llround(T(0x1p63f, -1.5f)) == LLONG_MAX); // ties away from zero: 2^63 - 1
  assert(llrint(T(-0x1p63f, 0.5f)) == LLONG_MIN); // ties to even: -2^63
  assert(llround(T(-0x1p63f, 0.5f)) == LLONG_MIN); // ties away from zero: -2^63
  assert(llrint(T(-0x1p63f, 1.5f)) == LLONG_MIN + 2);
  assert(llround(T(-0x1p63f, 1.5f)) == LLONG_MIN + 1);
  // out of range either way: the scalar function's value on the head
  assert(llrint(T(0x1p63f, 0.0f)) == ::cuda::std::llrint(0x1p63));
  assert(llround(T(-0x1p63f, -1.0f)) == ::cuda::std::llround(-0x1p63));
}

// ---- ldexp and frexp ----------------------------------------------------------
//
// Both scale the limbs by a power of two, which is exact: one multiplication per limb where
// 2^n is a normal number, the limb format's own ldexp otherwise. A result in the subnormal
// range is rounded once, an overflowing one is an infinity with a zero low limb, and zeros,
// infinities and NaN come back as they are.
template <typename MP2>
TEST_HOST_DEVICE_FUNC void test_ldexp_frexp()
{
  using F               = decltype(MP2().hi());
  using nl              = cuda::std::numeric_limits<F>;
  constexpr int digits  = nl::digits;
  constexpr int max_exp = nl::max_exponent; // 2^(max_exp - 1) is the largest power of two
  constexpr int min_exp = nl::min_exponent; // 2^(min_exp - 1) is the smallest normal number

  F lo   = cuda::std::ldexp(F(0.375), -digits);
  MP2 x  = MP2(F(1.25), lo);
  MP2 r1 = ldexp(x, 7);
  assert(r1.hi() == F(160) && r1.lo() == cuda::std::ldexp(lo, 7));
  MP2 r2 = ldexp(x, -9);
  assert(r2.hi() == F(1.25) / F(512) && r2.lo() == cuda::std::ldexp(lo, -9));
  assert(scalbn(x, 7) == r1 && scalbln(x, -9L) == r2);

  // Next to the ends of the one-multiplication range, and beyond them
  assert(ldexp(x, max_exp - 2).hi() == cuda::std::ldexp(F(1.25), max_exp - 2));
  assert(ldexp(x, max_exp - 2).lo() == cuda::std::ldexp(lo, max_exp - 2));
  assert(ldexp(MP2(F(0.25)), max_exp).hi() == cuda::std::ldexp(F(1), max_exp - 2));
  // the smallest exponent that leaves the low limb a normal number
  assert(ldexp(x, min_exp + digits + 2).hi() == cuda::std::ldexp(F(1.25), min_exp + digits + 2));
  assert(ldexp(x, min_exp + digits + 2).lo() == cuda::std::ldexp(lo, min_exp + digits + 2));
  assert(ldexp(ldexp(x, max_exp - 2), -(max_exp + 3)) == ldexp(x, -5));

  // Overflow and underflow, at the first exponent that reaches them and far beyond it
  assert(is_pos_inf(ldexp(x, max_exp)) && ldexp(x, max_exp).lo() == 0);
  assert(is_neg_inf(ldexp(-x, max_exp)) && ldexp(-x, max_exp).lo() == 0);
  assert(is_pos_inf(ldexp(x, INT_MAX)) && ldexp(x, INT_MAX).lo() == 0);
  assert(is_zero(ldexp(x, INT_MIN)) && is_zero(ldexp(x, 2 * min_exp - 2 * digits)));

  // Zeros keep their sign; infinities and NaN are returned
  assert(is_pos_zero(ldexp(MP2(F(0)), 5)) && is_neg_zero(ldexp(MP2(-F(0)), -5)));
  assert(is_neg_zero(ldexp(MP2(-F(0)), INT_MAX)) && is_pos_zero(ldexp(MP2(F(0)), INT_MIN)));
  assert(is_pos_inf(ldexp(MP2(nl::infinity()), -3)) && is_neg_inf(ldexp(MP2(-nl::infinity()), INT_MIN)));
  assert(is_nan(ldexp(MP2(nl::quiet_NaN()), 3)) && is_nan(ldexp(MP2(nl::quiet_NaN()), INT_MAX)));

#if !TEST_HAS_CUDA_FAST_MATH // subnormal results: flushed to zero on the device
  // 3 * 2^(min_exp - digits) is a subnormal number: the scaling down and up again are exact,
  // and a subnormal result is rounded once, to the nearest multiple of the smallest one
  MP2 tiny = ldexp(MP2(F(1.5)), min_exp - digits + 1);
  assert(tiny.hi() == 3 * nl::denorm_min() && tiny.lo() == 0);
  assert(ldexp(tiny, digits - min_exp - 1) == MP2(F(1.5)));
  assert(ldexp(MP2(F(1.25)), min_exp - digits).hi() == nl::denorm_min());
  assert(ldexp(MP2(F(1.75)), min_exp - digits).hi() == 2 * nl::denorm_min());
  assert(ldexp(ldexp(MP2(F(1.75)), max_exp - 1), min_exp - digits - max_exp + 1).hi() == 2 * nl::denorm_min());
#endif // !TEST_HAS_CUDA_FAST_MATH

  // frexp: the exponent is that of the pair, the mantissa the pair scaled by it, exactly
  int e   = 0;
  MP2 big = ldexp(x, max_exp - 1); // in the top binade
  MP2 m   = frexp(big, &e);
  assert(e == max_exp && m.hi() == F(0.625) && m.lo() == cuda::std::ldexp(lo, -1));
  m = frexp(ldexp(x, min_exp + digits + 2), &e);
  assert(e == min_exp + digits + 3 && m.hi() == F(0.625) && m.lo() == cuda::std::ldexp(lo, -1));
  // just below a power of two: the mantissa is next to 1, not next to 1/2
  m = frexp(MP2(F(4), -cuda::std::ldexp(F(1), -digits)), &e);
  assert(e == 2 && m.hi() == F(1) && m.lo() == -cuda::std::ldexp(F(1), -digits - 2));
  m = frexp(MP2(F(0)), &e);
  assert(e == 0 && is_pos_zero(m));
  m = frexp(MP2(nl::infinity()), &e);
  assert(is_pos_inf(m) && m.lo() == 0);

#if !TEST_HAS_CUDA_FAST_MATH // subnormal results: flushed to zero on the device
  // In the top binade the low limb can scale into the subnormal range, where it is rounded
  // once: 23/16 of the smallest subnormal number goes to 1 of it. Scaling in two steps that
  // both round gives 6/4 and then 2.
  m = frexp(MP2(cuda::std::ldexp(F(1), max_exp - 1), cuda::std::ldexp(F(23), max_exp + min_exp - digits - 4)), &e);
  assert(e == max_exp && m.hi() == F(0.5) && m.lo() == nl::denorm_min());
#endif // !TEST_HAS_CUDA_FAST_MATH
}

// ---- fp64mp2 division next to the ends of the exponent range -------------------
//
// On the device the division starts from an approximate reciprocal, which flushes subnormal
// numbers to zero. A divisor whose reciprocal is subnormal (from 2^1022 on), or within a
// binade of that (from 2^1021 on), takes the correctly rounded reciprocal instead, and the
// quotient does not collapse to zero: 64 u^2 allows for the bits the subnormal reciprocal is
// short of at the low accuracy level. So does the default division of a dividend below 2^-915.
template <typename MP2>
TEST_HOST_DEVICE_FUNC void test_division_ends_fp64mp2()
{
  constexpr double u2        = 0x1p-106;
  constexpr double scales[3] = {0x1p+1021, 0x1p+1022, 0x1p+1023}; // both sides of 2^1022, and the top binade
  for (double scale : scales)
  {
    // the dividend is 3/4 of the divisor, exactly
    MP2 d      = MP2(1.5 * scale, 1.25 * scale * 0x1p-54);
    MP2 n      = MP2(1.125 * scale, 0.9375 * scale * 0x1p-54);
    MP2 q      = n / d;
    double err = (q.hi() - 0.75) + q.lo();
    assert(cuda::std::fabs(err) <= 64 * u2);
    // a one-limb divisor: (3/4) (1.5 + 1.25 2^-54) / 1.5 = 3/4 + (5/8) 2^-54
    q   = n / (1.5 * scale);
    err = (q.hi() - 0.75) + (q.lo() - 0.625 * 0x1p-54);
    assert(cuda::std::fabs(err) <= 64 * u2);
  }
  MP2 big = MP2(cuda::std::numeric_limits<double>::max());
  MP2 one = big / big;
  assert(cuda::std::fabs((one.hi() - 1.0) + one.lo()) <= 64 * u2);
  // the divisor next below 2^1022: its reciprocal is the normal number next above 2^-1022
  constexpr double edge = 0x1.fffffffffffffp+1021;
  MP2 half              = MP2(0.5 * edge) / MP2(edge);
  assert(cuda::std::fabs((half.hi() - 0.5) + half.lo()) <= 64 * u2);
  half = MP2(0.5 * edge) / edge;
  assert(cuda::std::fabs((half.hi() - 0.5) + half.lo()) <= 64 * u2);

  // A dividend next to and in the subnormal range, where the residual that corrects the
  // approximate reciprocal is rounded away: the quotient keeps the accuracy of a double division.
  constexpr double tiny[4]    = {0x1.2p-1000, 0x1.2p-1022, 0x1.2p-1040, 0x1.2p-1070};
  constexpr double tiny_q[4]  = {0x1.8p-461, 0x1.8p-483, 0x1.8p-501, 0x1.8p-531}; // tiny / (1.5 * 2^-540)
  constexpr double double_ulp = 0x1p-52;
  for (int i = 0; i < 4; ++i)
  {
    MP2 q = MP2(tiny[i]) / MP2(0x1.8p-540, 0x1.4p-594);
    assert(cuda::std::fabs((q.hi() - tiny_q[i]) + q.lo()) <= 4 * double_ulp * tiny_q[i]);
    q = MP2(tiny[i]) / 0x1.8p-540;
    assert(cuda::std::fabs((q.hi() - tiny_q[i]) + q.lo()) <= 4 * double_ulp * tiny_q[i]);
  }
  MP2 q              = MP2(2.17e-311) / MP2(0x1.0006568b58a60p-540, 0x1.87f4d72bf86d1p-594);
  constexpr double r = 2.17e-311 / 0x1.0006568b58a60p-540;
  assert(cuda::std::fabs((q.hi() - r) + q.lo()) <= 4 * double_ulp * r);
}

int main(int, char**)
{
  // force_include.h makes this main __host__ __device__ and runs it twice, on the
  // host and then in a kernel, so every check covers both.
  test_log();
  test_atan();
  test_rounding<cuda::fp32mp2>();
  test_rounding<cuda::fp64mp2>();
  test_normcdfinv();
  test_boys_f0();
  test_exp_edges();
  test_hyperbolic();
  test_exp_hyperbolic_edges<cuda::fp32mp2>();
  test_exp_hyperbolic_edges<cuda::fp32mp2_low>();
  test_exp_hyperbolic_edges<cuda::fp32mp2_high>();
  test_low_hyperbolic_top<cuda::fp32mp2_low, float>();
  test_low_hyperbolic_top<cuda::fp64mp2_low, double>();
  test_inverse_trig();
  test_trig();
  test_trig_zero<cuda::fp32mp2>();
  test_trig_zero<cuda::fp32mp2_low>();
  test_trig_zero<cuda::fp32mp2_high>();
  test_pi_trig_and_erf_zero<cuda::fp32mp2>();
  test_pi_trig_and_erf_zero<cuda::fp32mp2_low>();
  test_pi_trig_and_erf_zero<cuda::fp32mp2_high>();
  test_roots_and_distances();
  test_norm_specials<cuda::fp32mp2>();
  test_norm_specials<cuda::fp32mp2_low>();
  test_norm_specials<cuda::fp32mp2_high>();
  test_fdim_fp64mp2();
  test_fdim_nan_low_limb<cuda::fp32mp2>();
  test_fdim_nan_low_limb<cuda::fp32mp2_low>();
  test_fdim_nan_low_limb<cuda::fp32mp2_high>();
  test_fdim_nan_low_limb<cuda::fp64mp2>();
  test_fdim_nan_low_limb<cuda::fp64mp2_low>();
  test_fdim_nan_low_limb<cuda::fp64mp2_high>();
  test_erf_family();
  test_erfc_ends<cuda::fp32mp2>();
  test_erfc_ends<cuda::fp32mp2_low>();
  test_erfc_ends<cuda::fp32mp2_high>();
#if !TEST_HAS_CUDA_FAST_MATH
  test_domain_neighbors<cuda::fp32mp2>();
  test_domain_neighbors<cuda::fp32mp2_low>();
  test_domain_neighbors<cuda::fp32mp2_high>();
  test_domain_neighbors_fp32mp2<cuda::fp32mp2>();
  test_domain_neighbors_fp32mp2<cuda::fp32mp2_low>();
  test_domain_neighbors_fp32mp2<cuda::fp32mp2_high>();
#endif // !TEST_HAS_CUDA_FAST_MATH
  test_domain_neighbors<cuda::fp64mp2>();
  test_domain_neighbors<cuda::fp64mp2_low>();
  test_domain_neighbors<cuda::fp64mp2_high>();
  test_loose_zero_high_limb();
  test_log1p_top<cuda::fp32mp2, float>();
  test_log1p_top<cuda::fp32mp2_low, float>();
  test_log1p_top<cuda::fp32mp2_high, float>();
  test_log1p_top<cuda::fp64mp2, double>();
  test_log1p_top<cuda::fp64mp2_low, double>();
  test_log1p_top<cuda::fp64mp2_high, double>();
  test_low_limb_sum_overflows<cuda::fp32mp2_low, float>();
  test_low_limb_sum_overflows<cuda::fp64mp2_low, double>();
  test_llrint_ends<cuda::fp32mp2, float>();
  test_llrint_ends<cuda::fp64mp2, double>();
  test_integer_rounding_fp64mp2();
  test_modf_and_classify();
  test_ldexp_frexp<cuda::fp32mp2>();
  test_ldexp_frexp<cuda::fp32mp2_low>();
  test_ldexp_frexp<cuda::fp64mp2>();
  test_division_ends_fp64mp2<cuda::fp64mp2>();
  test_division_ends_fp64mp2<cuda::fp64mp2_low>();
  test_division_ends_fp64mp2<cuda::fp64mp2_high>();
  return 0;
}
