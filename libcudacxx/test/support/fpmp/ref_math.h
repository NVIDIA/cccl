//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef SUPPORT_FPMP_REF_MATH_H
#define SUPPORT_FPMP_REF_MATH_H

// The reference functions of the fpmp accuracy sweep: every function of the catalogue (ops.h)
// on the reference type of a cell, fpmp_test::ref::<name>(...).
//
// On double, the reference of the float pairs: the CUDA double math library (its host
// counterparts in host code), which is a few ulps of a double, a tenth of the pairs' u^2.
//
// On binary128, the reference of the double pairs, compiled with FPMP_SWEEP_FP128_REFERENCE,
// which is on by default where every targeted architecture runs binary128 (compute
// capability 10.0 and later, the library's own _CCCL_FPMP_FP128_DEVICE_OPS) and the host
// compiler has a spelling of the type that CUDA's header accepts (see below), and can be
// forced either way with -D:
//   - the native device intrinsics of crt/device_fp128_functions.h where CUDA has one,
//   - compositions in binary128 where it has none (atan2, cbrt, rsqrt, rcbrt, rhypot, sinpi,
//     cospi), exact argument reduction included,
//   - erf and erfc of our own (a Taylor series below 1 and a continued fraction above, both
//     in binary128) with erfcx, normcdf and boys_f0 derived from them, and erfinv, erfcinv
//     and normcdfinv by two Newton steps in binary128 from the double library's result.
// With FPMP_SWEEP_FP128_HOST the same binary128 functions compile for the host on top of
// libquadmath, which is how they were validated against mpmath (see the fp tooling README).

#include <cuda/fpmp> // _CCCL_FPMP_FP128_DEVICE_OPS
#include <cuda/std/cmath>

// The binary128 reference needs two things: binary128 on the device, and a name for the type
// that the host compiler takes in a .cu file. CUDA's header decides the second and says so
// with a macro: __float128 (__FLOAT128_CPP_SPELLING_ENABLED__) on x86_64, _Float128
// (__FLOAT128_C_SPELLING_ENABLED__) with GCC 13.1 and later, and neither for Clang or an older
// GCC on aarch64. Such a build has binary128 on the device and no way to write the reference,
// so its default is the double reference, like a device without binary128; asking for the
// binary128 reference there with -DFPMP_SWEEP_FP128_REFERENCE=1 is the #error further down.
#if !defined(FPMP_SWEEP_FP128_HOST) && (_CCCL_FPMP_FP128_DEVICE_OPS == 1)
#  include <crt/device_fp128_functions.h>
#endif
#ifndef FPMP_SWEEP_FP128_REFERENCE
#  ifdef FPMP_SWEEP_FP128_HOST
#    define FPMP_SWEEP_FP128_REFERENCE 1
#  elif (_CCCL_FPMP_FP128_DEVICE_OPS == 1) \
    && (defined(__FLOAT128_CPP_SPELLING_ENABLED__) || defined(__FLOAT128_C_SPELLING_ENABLED__))
#    define FPMP_SWEEP_FP128_REFERENCE 1
#  else
#    define FPMP_SWEEP_FP128_REFERENCE 0
#  endif
#endif

// FPMP_REF_API: where the reference functions run, which is where the sweep evaluates them: on
// the device, or on the host in the validation build (fp_ref_check.cu), which has no device
// binary128 and no kernels
#ifdef FPMP_SWEEP_FP128_HOST
#  include <quadmath.h>
#  define FPMP_REF_API   _CCCL_HOST_API
#  define FPMP_REF_Q(fn) fn##q
#else
#  if FPMP_SWEEP_FP128_REFERENCE
#    include <crt/device_fp128_functions.h>
#  endif
#  define FPMP_REF_API   _CCCL_DEVICE_API
#  define FPMP_REF_Q(fn) __nv_fp128_##fn
#endif

namespace fpmp_test::ref
{
// ---- double: the CUDA double math library, on the device, where the sweep evaluates it (its
// rhypot has no host counterpart) ---------------------------------------------------------------
#define FPMP_REF_D1(NAME, EXPR)                               \
  [[nodiscard]] _CCCL_DEVICE_API inline double NAME(double a) \
  {                                                           \
    return EXPR;                                              \
  }
#define FPMP_REF_D2(NAME, EXPR)                                         \
  [[nodiscard]] _CCCL_DEVICE_API inline double NAME(double a, double b) \
  {                                                                     \
    return EXPR;                                                        \
  }
FPMP_REF_D2(add, a + b)
FPMP_REF_D2(sub, a - b)
FPMP_REF_D2(mul, a* b)
FPMP_REF_D2(div, a / b)
[[nodiscard]] _CCCL_DEVICE_API inline double fma(double a, double b, double c)
{
  return ::fma(a, b, c);
}
FPMP_REF_D1(fabs, ::fabs(a))
FPMP_REF_D1(sqrt, ::sqrt(a))
FPMP_REF_D1(rsqrt, ::rsqrt(a))
FPMP_REF_D1(exp, ::exp(a))
FPMP_REF_D1(exp2, ::exp2(a))
FPMP_REF_D1(exp10, ::exp10(a))
FPMP_REF_D1(expm1, ::expm1(a))
FPMP_REF_D1(log, ::log(a))
FPMP_REF_D1(log2, ::log2(a))
FPMP_REF_D1(log10, ::log10(a))
FPMP_REF_D1(log1p, ::log1p(a))
FPMP_REF_D2(pow, ::pow(a, b))
FPMP_REF_D1(cbrt, ::cbrt(a))
FPMP_REF_D1(rcbrt, ::rcbrt(a))
FPMP_REF_D2(hypot, ::hypot(a, b))
FPMP_REF_D2(rhypot, ::rhypot(a, b))
FPMP_REF_D1(sin, ::sin(a))
FPMP_REF_D1(cos, ::cos(a))
FPMP_REF_D1(tan, ::tan(a))
FPMP_REF_D1(sinpi, ::sinpi(a))
FPMP_REF_D1(cospi, ::cospi(a))
FPMP_REF_D1(asin, ::asin(a))
FPMP_REF_D1(acos, ::acos(a))
FPMP_REF_D1(atan, ::atan(a))
FPMP_REF_D2(atan2, ::atan2(a, b))
FPMP_REF_D1(sinh, ::sinh(a))
FPMP_REF_D1(cosh, ::cosh(a))
FPMP_REF_D1(tanh, ::tanh(a))
FPMP_REF_D1(asinh, ::asinh(a))
FPMP_REF_D1(acosh, ::acosh(a))
FPMP_REF_D1(atanh, ::atanh(a))
FPMP_REF_D1(erf, ::erf(a))
FPMP_REF_D1(erfc, ::erfc(a))
FPMP_REF_D1(erfcx, ::erfcx(a))
FPMP_REF_D1(erfinv, ::erfinv(a))
FPMP_REF_D1(erfcinv, ::erfcinv(a))
FPMP_REF_D1(normcdf, ::normcdf(a))
FPMP_REF_D1(normcdfinv, ::normcdfinv(a))
// no double counterpart in CUDA's library: the closed form sqrt(pi / x) erf(sqrt(x)) / 2
FPMP_REF_D1(boys_f0, 0.5 * ::sqrt(3.14159265358979323846 / a) * ::erf(::sqrt(a)))
FPMP_REF_D1(floor, ::floor(a))
FPMP_REF_D1(ceil, ::ceil(a))
FPMP_REF_D1(round, ::round(a))
FPMP_REF_D1(trunc, ::trunc(a))
FPMP_REF_D1(rint, ::rint(a))
FPMP_REF_D1(nearbyint, ::nearbyint(a))
FPMP_REF_D2(fmod, ::fmod(a, b))
FPMP_REF_D2(remainder, ::remainder(a, b))
#undef FPMP_REF_D1
#undef FPMP_REF_D2

[[nodiscard]] _CCCL_HOST_DEVICE_API inline bool is_finite(double x)
{
  return ::isfinite(x);
}

#if FPMP_SWEEP_FP128_REFERENCE
// ---- binary128 ----------------------------------------------------------------------------
// the spelling CUDA's header enabled for this host compiler (__float128 on x86_64, _Float128
// on aarch64 with GCC 13), libquadmath's __float128 in the host build
#  if defined(FPMP_SWEEP_FP128_HOST) || defined(__FLOAT128_CPP_SPELLING_ENABLED__)
using quad = __float128;
#  elif defined(__FLOAT128_C_SPELLING_ENABLED__)
using quad = _Float128;
#  else
#    error "FPMP_SWEEP_FP128_REFERENCE needs a host compiler with a binary128 type (see crt/device_fp128_functions.h)"
#  endif

// neither CUDA's intrinsics nor the sweep need more than this: inf - inf and NaN - NaN are NaN
[[nodiscard]] FPMP_REF_API bool is_finite(quad x)
{
  return (x - x) == 0;
}

// constants as sums of three doubles (hexadecimal, so that they are what mpmath split them
// into), exact to about 2^-160
[[nodiscard]] FPMP_REF_API quad q_pi()
{
  return quad{0x1.921fb54442d18p+1} + quad{0x1.1a62633145c07p-53} + quad{-0x1.f1976b7ed8fbcp-109};
}
[[nodiscard]] FPMP_REF_API quad q_sqrt_pi()
{
  return quad{0x1.c5bf891b4ef6bp+0} + quad{-0x1.618f13eb7ca89p-54} + quad{-0x1.b1f0071b7aae4p-110};
}
[[nodiscard]] FPMP_REF_API quad q_two_over_sqrt_pi()
{
  return quad{0x1.20dd750429b6dp+0} + quad{0x1.1ae3a914fed80p-56} + quad{-0x1.3cbbebf65f145p-111};
}
[[nodiscard]] FPMP_REF_API quad q_sqrt2()
{
  return quad{0x1.6a09e667f3bcdp+0} + quad{-0x1.bdd3413b26456p-54} + quad{0x1.57d3e3adec175p-108};
}
[[nodiscard]] FPMP_REF_API quad q_one_over_sqrt_2pi()
{
  return quad{0x1.9884533d43651p-2} + quad{-0x1.cbc0d30ebfd15p-56} + quad{-0x1.c7402c7d60cfbp-112};
}

#  define FPMP_REF_Q1(NAME, EXPR)                \
    [[nodiscard]] FPMP_REF_API quad NAME(quad a) \
    {                                            \
      return EXPR;                               \
    }
#  define FPMP_REF_Q2(NAME, EXPR)                        \
    [[nodiscard]] FPMP_REF_API quad NAME(quad a, quad b) \
    {                                                    \
      return EXPR;                                       \
    }
// the natives: CUDA's intrinsics on the device, libquadmath on the host
FPMP_REF_Q2(add, a + b)
FPMP_REF_Q2(sub, a - b)
FPMP_REF_Q2(mul, a* b)
FPMP_REF_Q2(div, a / b)
[[nodiscard]] FPMP_REF_API quad fma(quad a, quad b, quad c)
{
  return FPMP_REF_Q(fma)(a, b, c);
}
FPMP_REF_Q1(sqrt, FPMP_REF_Q(sqrt)(a))
FPMP_REF_Q1(fabs, FPMP_REF_Q(fabs)(a))
FPMP_REF_Q2(copysign, FPMP_REF_Q(copysign)(a, b))
FPMP_REF_Q1(exp, FPMP_REF_Q(exp)(a))
FPMP_REF_Q1(exp2, FPMP_REF_Q(exp2)(a))
FPMP_REF_Q1(expm1, FPMP_REF_Q(expm1)(a))
FPMP_REF_Q1(log, FPMP_REF_Q(log)(a))
FPMP_REF_Q1(log2, FPMP_REF_Q(log2)(a))
FPMP_REF_Q1(log10, FPMP_REF_Q(log10)(a))
FPMP_REF_Q1(log1p, FPMP_REF_Q(log1p)(a))
FPMP_REF_Q2(pow, FPMP_REF_Q(pow)(a, b))
FPMP_REF_Q2(hypot, FPMP_REF_Q(hypot)(a, b))
FPMP_REF_Q1(sin, FPMP_REF_Q(sin)(a))
FPMP_REF_Q1(cos, FPMP_REF_Q(cos)(a))
FPMP_REF_Q1(tan, FPMP_REF_Q(tan)(a))
FPMP_REF_Q1(asin, FPMP_REF_Q(asin)(a))
FPMP_REF_Q1(acos, FPMP_REF_Q(acos)(a))
FPMP_REF_Q1(atan, FPMP_REF_Q(atan)(a))
FPMP_REF_Q1(sinh, FPMP_REF_Q(sinh)(a))
FPMP_REF_Q1(cosh, FPMP_REF_Q(cosh)(a))
FPMP_REF_Q1(tanh, FPMP_REF_Q(tanh)(a))
FPMP_REF_Q1(asinh, FPMP_REF_Q(asinh)(a))
FPMP_REF_Q1(acosh, FPMP_REF_Q(acosh)(a))
FPMP_REF_Q1(atanh, FPMP_REF_Q(atanh)(a))
FPMP_REF_Q1(floor, FPMP_REF_Q(floor)(a))
FPMP_REF_Q1(ceil, FPMP_REF_Q(ceil)(a))
FPMP_REF_Q1(round, FPMP_REF_Q(round)(a))
FPMP_REF_Q1(trunc, FPMP_REF_Q(trunc)(a))
FPMP_REF_Q1(rint, FPMP_REF_Q(rint)(a))
FPMP_REF_Q1(nearbyint, FPMP_REF_Q(rint)(a)) // the sweep never changes the rounding mode
FPMP_REF_Q2(fmod, FPMP_REF_Q(fmod)(a, b))
FPMP_REF_Q2(remainder, FPMP_REF_Q(remainder)(a, b))
#  ifdef FPMP_SWEEP_FP128_HOST
FPMP_REF_Q1(exp10, powq(quad{10}, a)) // libquadmath has no exp10q; the host side only validates
#  else
FPMP_REF_Q1(exp10, __nv_fp128_exp10(a))
#  endif

// ---- compositions ------------------------------------------------------------------------
FPMP_REF_Q1(rsqrt, quad{1} / sqrt(a))
// one Newton step on pow's cube root takes the rounding of the exponent 1/3 out again
[[nodiscard]] FPMP_REF_API quad cbrt(quad a)
{
  if (a == 0 || a != a)
  {
    return a;
  }
  const quad m = fabs(a);
  quad c       = pow(m, quad{1} / quad{3});
  c            = c - ((c * c * c - m) / (quad{3} * c * c));
  return copysign(c, a);
}
FPMP_REF_Q1(rcbrt, quad{1} / cbrt(a))
FPMP_REF_Q2(rhypot, quad{1} / hypot(a, b))
// atan2 from atan: the arctangent of the smaller ratio, then the quadrant
[[nodiscard]] FPMP_REF_API quad atan2(quad y, quad x)
{
  const quad pi = q_pi();
  if (x == 0 && y == 0)
  {
    const bool x_negative = quad{1} / x < 0; // the sign of a zero
    return copysign(x_negative ? pi : quad{0}, y); // (+-0, +0) -> +-0, (+-0, -0) -> +-pi
  }
  if (x == 0)
  {
    return copysign(pi / 2, y);
  }
  if (y == 0)
  {
    return x > 0 ? copysign(quad{0}, y) : copysign(pi, y);
  }
  quad r;
  if (fabs(y) <= fabs(x))
  {
    r = atan(y / x);
    if (x < 0)
    {
      r += (y < 0 ? -pi : pi);
    }
  }
  else
  {
    r = copysign(pi / 2, y) - atan(x / y);
  }
  return r;
}
// sin(pi x) and cos(pi x) with the reduction done on x, which is exact: x is a pair of doubles,
// representable in binary128, and every step is a subtraction of nearby numbers. The remainder
// lands in [0, 1/4], where sin(pi r) and cos(pi r) are both well conditioned; the quadrant
// tells which of the two the function is and with which sign.
[[nodiscard]] FPMP_REF_API quad sinpi(quad x)
{
  if (x == 0 || x != x)
  {
    return x;
  }
  // x = 2k + r0, r0 in [0, 2): r0 >= 1 negates; then r0 in [0, 1) and r0 > 1/2 mirrors
  // (sin(pi (1 - r)) = sin(pi r)); then r in [0, 1/2] and r > 1/4 swaps to cos(pi (1/2 - r)).
  quad r      = x - (quad{2} * floor(x / 2));
  bool negate = false;
  if (r >= 1)
  {
    r -= 1;
    negate = true;
  }
  if (r > quad{0.5})
  {
    r = quad{1} - r;
  }
  const quad s = r > quad{0.25} ? cos(q_pi() * (quad{0.5} - r)) : sin(q_pi() * r);
  return negate ? -s : s;
}
[[nodiscard]] FPMP_REF_API quad cospi(quad x)
{
  if (x != x)
  {
    return x;
  }
  // as sinpi, with cos(pi (1 - r)) = -cos(pi r) on the mirror and cos(pi r) = sin(pi (1/2 - r))
  // on the swap
  quad r      = x - (quad{2} * floor(x / 2));
  bool negate = false;
  if (r >= 1)
  {
    r -= 1;
    negate = true;
  }
  if (r > quad{0.5})
  {
    r      = quad{1} - r;
    negate = !negate;
  }
  const quad c = r > quad{0.25} ? sin(q_pi() * (quad{0.5} - r)) : cos(q_pi() * r);
  return negate ? -c : c;
}

// ---- the error functions, of our own ----------------------------------------------------
// erf by its Taylor series, erf(x) = 2/sqrt(pi) sum (-1)^n x^(2n+1) / (n! (2n+1)), below 1/2
// (no cancellation there, in the series or in 1 - erf; the inverses use it up to 1, where
// its alternating terms still stay below 1); erfc by the continued fraction
// erfc(x) = exp(-x^2) / sqrt(pi) / (x + 1/2 / (x + 1 / (x + 3/2 / (x + 2 / (x + ...))))),
// from 1/2 upwards (slow to converge further down), and erf as 1 - erfc there. Each is
// accurate to a few 1e-34 relative on its range, a hundredth of the double pairs' u^2.
[[nodiscard]] FPMP_REF_API quad erf_series(quad x)
{
  const quad x2 = x * x;
  quad term     = x; // x^(2n+1) / n!
  quad sum      = x;
  for (int n = 1; n < 200; ++n)
  {
    term         = -term * x2 / static_cast<quad>(n);
    const quad t = term / static_cast<quad>(2 * n + 1);
    sum += t;
    if (fabs(t) < fabs(sum) * quad{1e-36})
    {
      break;
    }
  }
  return q_two_over_sqrt_pi() * sum;
}
// the continued fraction of erfc without the exp(-x^2)/sqrt(pi) factor, sqrt(pi) erfcx(x),
// evaluated backwards from a depth at which its tail is below binary128 resolution: the
// truncation error of n terms falls like exp(-2 x sqrt(2 n)), and 1000 / x^2 + 40 terms keep
// it under 2^-113 at every x >= 1/2 with some margin (4040 terms at 1/2; fp_ref_check.py
// measures the result at 1e-34 over the range). Forward evaluation (Lentz) would be cheaper to stop but accumulates
// a rounding per term, up to 1e-33 near x = 1, and its stopping test is unreliable in a
// precision where the correction factor rounds to 1 early.
[[nodiscard]] FPMP_REF_API quad erfc_fraction(quad x)
{
  const int n = static_cast<int>(static_cast<double>(quad{1000} / (x * x))) + 40;
  quad f      = x;
  for (int k = n; k >= 1; --k)
  {
    f = x + ((static_cast<quad>(k) / 2) / f);
  }
  return quad{1} / f;
}
// exp(-x^2) with the square exact: x^2 = p + q with q = fma(x, x, -p) exactly, and
// exp(-p - q) = exp(-p) (1 - q) to well below binary128. Rounding x^2 first would amplify
// the rounding by x^2 (36 at x = 6, 730 at x = 27), as any single-precision evaluation does.
[[nodiscard]] FPMP_REF_API quad exp_neg_square(quad x)
{
  const quad p = x * x;
  const quad q = fma(x, x, -p);
  return exp(-p) * (quad{1} - q);
}
[[nodiscard]] FPMP_REF_API quad erfcx(quad x); // below
[[nodiscard]] FPMP_REF_API quad erfc(quad x)
{
  if (x != x)
  {
    return x;
  }
  if (x < 0)
  {
    return quad{2} - erfc(-x);
  }
  if (x < quad{0.5})
  {
    return quad{1} - erf_series(x);
  }
  return exp_neg_square(x) * erfc_fraction(x) / q_sqrt_pi();
}
[[nodiscard]] FPMP_REF_API quad erf(quad x)
{
  if (x != x || x == 0)
  {
    return x;
  }
  if (fabs(x) < quad{0.5})
  {
    return erf_series(x);
  }
  const quad e = quad{1} - erfc(fabs(x));
  return x < 0 ? -e : e;
}
// erfcx(x) = exp(x^2) erfc(x): the fraction directly above 1/2 (no overflow at any x), the
// definition below, and the reflection 2 exp(x^2) - erfcx(-x) for negative x
[[nodiscard]] FPMP_REF_API quad erfcx(quad x)
{
  if (x != x)
  {
    return x;
  }
  if (x < 0)
  {
    return quad{2} * exp(x * x) - erfcx(-x);
  }
  if (x < quad{0.5})
  {
    return exp(x * x) * (quad{1} - erf_series(x));
  }
  return erfc_fraction(x) / q_sqrt_pi();
}
// erfc of t = t_hi + t_lo, |t_lo| of the order of an ulp of t_hi: the first-order correction
// -2/sqrt(pi) exp(-t^2) t_lo, which matters where erfc is steep relative to its value (at
// t = 8 a relative change of 1e-34 in t moves erfc by 1.3e-32)
[[nodiscard]] FPMP_REF_API quad erfc_split(quad t_hi, quad t_lo)
{
  return erfc(t_hi) - (q_two_over_sqrt_pi() * exp_neg_square(t_hi) * t_lo);
}
// x / sqrt 2 as a double-quad: sqrt 2 = s_hi + s_lo with the correction from the exact
// residual 2 - s_hi^2 (fma), the quotient's low part from its exact remainder (fma)
[[nodiscard]] FPMP_REF_API quad over_sqrt2(quad x, quad& lo)
{
  const quad s_hi = sqrt(quad{2});
  const quad s_lo = fma(-s_hi, s_hi, quad{2}) / (quad{2} * s_hi);
  const quad t_hi = x / s_hi;
  const quad rem  = fma(-t_hi, s_hi, x); // x - t_hi s_hi, exact
  lo              = (rem - (t_hi * s_lo)) / s_hi;
  return t_hi;
}
[[nodiscard]] FPMP_REF_API quad normcdf(quad x)
{
  quad t_lo       = 0;
  const quad t_hi = over_sqrt2(-x, t_lo);
  return erfc_split(t_hi, t_lo) / 2;
}
// boys_f0(x) = sqrt(pi / x) erf(sqrt(x)) / 2 = sum (-x)^n / (n! (2n+1)) (the series below 1, the
// closed form above)
[[nodiscard]] FPMP_REF_API quad boys_f0(quad x)
{
  if (x != x)
  {
    return x;
  }
  if (x < 1)
  {
    quad term = 1;
    quad sum  = 1;
    for (int n = 1; n < 200; ++n)
    {
      term         = -term * x / static_cast<quad>(n);
      const quad t = term / static_cast<quad>(2 * n + 1);
      sum += t;
      if (fabs(t) < fabs(sum) * quad{1e-36})
      {
        break;
      }
    }
    return sum;
  }
  const quad s = sqrt(x);
  return q_sqrt_pi() / (quad{2} * s) * erf(s);
}
// the inverses: Newton steps in binary128 from the double library's result. Convergence is
// quadratic, so two steps take 53 correct bits beyond 113; the third covers a seed that is
// off by more than a few ulps. The residual is formed on the side where it does not cancel.
inline constexpr int newton_steps = 3;
[[nodiscard]] FPMP_REF_API quad erfinv(quad y)
{
  if (!(y > -1 && y < 1))
  {
    return y == 1 ? quad{HUGE_VAL} : y == -1 ? -quad{HUGE_VAL} : y + y; // +-inf, NaN
  }
  quad x = quad{::erfinv(static_cast<double>(y))};
  for (int i = 0; i < newton_steps; ++i)
  {
    // the residual erf(x) - y: by the series for small y, where erf(x) is small and accurate
    // relative to itself; as (1 - y) - erfc(x) towards 1 (1 - y is exact, y being a pair of
    // doubles), by symmetry towards -1
    const quad residual =
      fabs(y) < quad{0.5} ? erf_series(x) - y
      : y > 0             ? (quad{1} - y) - erfc(x)
                          : erfc(-x) - (quad{1} + y);
    x -= residual / (q_two_over_sqrt_pi() * exp_neg_square(x));
  }
  return x;
}
[[nodiscard]] FPMP_REF_API quad erfcinv(quad y)
{
  if (!(y > 0 && y < 2))
  {
    return y == 0 ? quad{HUGE_VAL} : y == 2 ? -quad{HUGE_VAL} : y + y;
  }
  quad x = quad{::erfcinv(static_cast<double>(y))};
  for (int i = 0; i < newton_steps; ++i)
  {
    // the residual erfc(x) - y: as (1 - y) - erf(x) around y = 1, where x is small, else
    // directly on the side where erfc is the small quantity
    const quad residual =
      fabs(quad{1} - y) < quad{0.5} ? (quad{1} - y) - erf_series(x)
      : y < 1                       ? erfc(x) - y
                                    : (quad{2} - y) - erfc(-x);
    x += residual / (q_two_over_sqrt_pi() * exp_neg_square(x));
  }
  return x;
}
[[nodiscard]] FPMP_REF_API quad normcdfinv(quad p)
{
  if (!(p > 0 && p < 1))
  {
    return p == 0 ? -quad{HUGE_VAL} : p == 1 ? quad{HUGE_VAL} : p + p;
  }
  quad x = quad{::normcdfinv(static_cast<double>(p))};
  for (int i = 0; i < newton_steps; ++i)
  {
    // the residual normcdf(x) - p: erf(x / sqrt 2) / 2 - (p - 1/2) around p = 1/2, where x is
    // small; else erfc(-x / sqrt 2) / 2 - p on the side where that is the small quantity
    quad t_lo = 0;
    quad residual;
    if (fabs(p - quad{0.5}) < quad{0.25})
    {
      residual = (erf_series(over_sqrt2(x, t_lo)) / 2) - (p - quad{0.5});
    }
    else if (p < quad{0.5})
    {
      // t_hi first, in its own statement: as arguments of one call, t_lo could be copied
      // before over_sqrt2 has set it
      const quad t_hi = over_sqrt2(-x, t_lo);
      residual        = (erfc_split(t_hi, t_lo) / 2) - p;
    }
    else
    {
      const quad t_hi = over_sqrt2(x, t_lo);
      residual        = (quad{1} - p) - (erfc_split(t_hi, t_lo) / 2);
    }
    x -= residual / (q_one_over_sqrt_2pi() * exp_neg_square(x / q_sqrt2()));
  }
  return x;
}
#  undef FPMP_REF_Q1
#  undef FPMP_REF_Q2
#endif // FPMP_SWEEP_FP128_REFERENCE
} // namespace fpmp_test::ref

#endif // SUPPORT_FPMP_REF_MATH_H
