//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FP_FPMP_MATH_IMPL_TRIG_H
#define _CUDA___FP_FPMP_MATH_IMPL_TRIG_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

/*
    fpmp_math_impl_trig.h - fpmp2 trigonometric functions (sin, cos, tan, asin/acos/atan, atan2, sincos, *pi)
    ==================================================================================================
*/

#include <cuda/__fp/fpmp_math_impl.h>
#include <cuda/std/__bit/countl.h> // countl_zero for the Payne-Hanek normalization
#include <cuda/std/__cmath/abs.h>
#include <cuda/std/__cmath/copysign.h>
#include <cuda/std/__cmath/isfinite.h>
#include <cuda/std/__cmath/rounding_functions.h>
#include <cuda/std/__cmath/signbit.h>
#include <cuda/std/__floating_point/constants.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/numbers>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
#ifndef _CCCL_FPMP_USE_LIB

/*
 * ====================================================================
 * Internal kernels for sin, cos, tan and sincos
 * ====================================================================
 * fp64mp2 has one set of kernels for every accuracy level, described at its reduction and
 * polynomial below, and shares the entry code with fp32mp2: the quadrant mapping, the special
 * values and the tangent quotient. The rest of this comment is about fp32mp2.
 *
 * Two sets of kernels: fpmp2_accuracy::low and mid (the default) take the
 * shorter one described first; fpmp2_accuracy::high takes the Taylor kernel
 * and the fast-path reduction it was measured with (the __internal_fpmp2_high_
 * entry points), which err by about 1u^2 less at the worst argument, in more
 * operations. The tiny and Payne-Hanek paths of the reduction, the quadrant
 * mapping and the special values are the same at every level.
 *
 * Algorithm (low and mid):
 *   1. Argument reduction: x = n*(pi/2) + r
 *      - Tiny (|x| < pi/4): no reduction
 *      - Fast (|x| < 2^20): Cody-Waite with a 4-piece pi/2 (94 bits, within
 *        8.5e-32). n*C1 is subtracted by one exact fma, n*C2 and n*C3 as exact
 *        products, and the third-order terms are added as an exact triple, so r
 *        keeps ~46 bits even when x lies within 2^-47 |x| of a multiple of pi/2.
 *        n is x_hi * fl(2/pi) rounded to an integer, so |r| <= 0.908
 *      - Large (|x| >= 2^20): Payne-Hanek using an integer 2/pi table (256
 *        bits), combining x_hi and x_lo fractions in 96-bit fixed point
 *        before converting to fp32mp2 (pure fp32 arithmetic, no fp64),
 *        |r| <= pi/4. Delivers ~46 bits in the reduced argument r down to
 *        |r| ~ 2^-46; final precision can be lower for tan near singularities,
 *        where small input quantization is amplified by tan'.
 *   2. sin(r) = r (1 + r^2 S(r^2)) and cos(r) = 1 + r^2 C(r^2), with S and C
 *      minimax polynomials of degree 6 on |r| <= 0.91: three coefficients
 *      as pairs, four in single precision
 *   3. Map to correct quadrant using n mod 4. sincos and tan evaluate both
 *      kernels; sin and cos evaluate one, its coefficients selected by the
 *      parity of n
 *
 * fpmp2_accuracy::high differs in:
 *   1. Fast (|x| < 2^20): n*C1 as an exact product subtracted by a TwoSum,
 *      and the remaining terms accumulated in fp32mp2_high
 *   2. sin(r) and cos(r) via Taylor polynomials in fp32mp2, sin: 8 terms
 *      (x through x^15), cos: 9 terms (1 through x^16), one shared kernel
 *      (shared r^2, Fast2Sum Horner steps)
 *   3. sincos computes both kernels; sin and cos call sincos
 * ====================================================================
 */

/*
 * Payne-Hanek stage 1: |a| * (2/pi) via integer arithmetic; returns the
 * 2-bit quadrant and a 94-bit fraction in [0, 1) as three words (f0 most
 * significant; the two lowest bits of f2 are zero).  Does NOT apply the
 * > 0.5 adjustment -- the caller handles that.
 *
 * 2/pi is held to 256 bits (eight words, least significant first).  For
 * |a| < 2^128 the fraction window sits at most 128 bits below the top of
 * the product, so three words plus one more for the shift always exist.
 * The earlier 64-bit fraction limited the reduced argument to 2^-63
 * absolute, i.e. 46 bits only for |r| >= 2^-16 (31-33 bits on the pattern
 * dataset); 94 bits keep 46 bits down to |r| ~ 2^-46.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_ph_frac(_FpType __a_hi, unsigned* __q_out, uint32_t* __f0, uint32_t* __f1, uint32_t* __f2) noexcept
{
  constexpr unsigned int __i2opi[] = {
    0xdebbc561U,
    0xfe5163abU,
    0x3c439041U,
    0xdb629599U,
    0xf534ddc0U,
    0xfc2757d1U,
    0x4e441529U,
    0xa2f9836eU,
  };

  uint32_t __ia = ::cuda::std::bit_cast<uint32_t>(__a_hi);
  uint32_t __result[9];
  uint32_t __hi = 0;

  const int __e = (int) ((__ia >> 23U) & 0xFFU) - 128;
  __ia          = (__ia << 8U) | 0x80000000U;

  for (int __iq = 0; __iq < 8; __iq++)
  {
    uint64_t __p   = (uint64_t) __i2opi[__iq] * __ia + __hi;
    __result[__iq] = (uint32_t) __p;
    __hi           = (uint32_t) (__p >> 32);
  }
  __result[8] = __hi;

  /* Extract the window holding the quadrant and the fraction: three
   * words w3 (most significant), w2, w1, shifted left by e mod 32 for
   * e >= 0 (|a| >= 2) and right by -e for e < 0.
   */
  uint32_t __w3, __w2, __w1;
  if (__e >= 0)
  {
    const uint32_t __ue  = (uint32_t) __e;
    const uint32_t __idx = 6U - (__ue >> 5U); /* 3 <= idx <= 6 */
    __w3                 = __result[__idx + 2];
    __w2                 = __result[__idx + 1];
    __w1                 = __result[__idx];
    const uint32_t __w0  = __result[__idx - 1];
    const uint32_t __sh  = __ue & 31U;
    if (__sh != 0U)
    {
      const uint32_t __q = 32U - __sh;
      __w3               = (__w3 << __sh) | (__w2 >> __q);
      __w2               = (__w2 << __sh) | (__w1 >> __q);
      __w1               = (__w1 << __sh) | (__w0 >> __q);
    }
  }
  else
  {
    int __r = -__e;
    __w3    = __result[8];
    __w2    = __result[7];
    __w1    = __result[6];
    while (__r >= 32) /* at most four rounds (|a| >= 2^-126) */
    {
      __w1 = __w2;
      __w2 = __w3;
      __w3 = 0U;
      __r -= 32;
    }
    if (__r != 0)
    {
      const uint32_t __ur = (uint32_t) __r;
      const uint32_t __q  = 32U - __ur;
      __w1                = (__w1 >> __ur) | (__w2 << __q);
      __w2                = (__w2 >> __ur) | (__w3 << __q);
      __w3                = __w3 >> __ur;
    }
  }

  *__q_out = __w3 >> 30U;
  *__f0    = (__w3 << 2U) | (__w2 >> 30U);
  *__f1    = (__w2 << 2U) | (__w1 >> 30U);
  *__f2    = (__w1 << 2U);
}

/*
 * Payne-Hanek stage 2: convert a nonzero 96-bit unsigned fraction in
 * [0, 0.5) (after the > 0.5 adjustment) to an fp32mp2 angle by
 * multiplying by pi/2, using 96 bits of pi/4 and keeping the top 64 bits
 * of the product (16 guard bits beyond the 48 the pair holds; the low
 * limb is rounded to nearest).
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_frac_to_angle(
  uint32_t __f0, uint32_t __f1, uint32_t __f2, uint32_t __s, _FpType* __r_hi, _FpType* __r_lo) noexcept
{
  /* Normalize: shift so the MSB of f0 is 1.  countl_zero is well defined
   * for 0 (it yields 32), unlike __builtin_clz, and lowers to the clz
   * instruction on device. */
  uint32_t __lz = 0U;
  if (__f0 == 0U)
  {
    __f0 = __f1;
    __f1 = __f2;
    __f2 = 0U;
    __lz += 32U;
    if (__f0 == 0U)
    {
      __f0 = __f1;
      __f1 = 0U;
      __lz += 32U;
    }
  }
  const uint32_t __z = (uint32_t) ::cuda::std::countl_zero(__f0);
  if (__z != 0U)
  {
    __f0 = (__f0 << __z) | (__f1 >> (32U - __z));
    __f1 = (__f1 << __z) | (__f2 >> (32U - __z));
    __f2 = __f2 << __z;
    __lz += __z;
  }

  /* Multiply by pi/2 using 96 bits of pi/4 = 0x0.C90FDAA2_2168C234_C4C6628B...
   * The *2 (pi/4 -> pi/2) is in biased_exp = 127 - lz.  Partial products
   * by weight: 2^-64: f0 p0; 2^-96: f0 p1, f1 p0; 2^-128: f0 p2, f1 p1,
   * f2 p0 (only their high halves reach the 2^-96 column). */
  constexpr uint32_t __pio4_0 = 0xC90FDAA2U;
  constexpr uint32_t __pio4_1 = 0x2168C234U;
  constexpr uint32_t __pio4_2 = 0xC4C6628BU;

  const uint64_t __t00 = (uint64_t) __f0 * __pio4_0;
  const uint64_t __t01 = (uint64_t) __f0 * __pio4_1;
  const uint64_t __t10 = (uint64_t) __f1 * __pio4_0;
  const uint64_t __t02 = (uint64_t) __f0 * __pio4_2;
  const uint64_t __t11 = (uint64_t) __f1 * __pio4_1;
  const uint64_t __t20 = (uint64_t) __f2 * __pio4_0;
  const uint64_t __col =
    (__t01 & 0xFFFFFFFFULL) + (__t10 & 0xFFFFFFFFULL) + (__t02 >> 32) + (__t11 >> 32) + (__t20 >> 32);
  const uint64_t __combined = __t00 + (__t01 >> 32) + (__t10 >> 32) + (__col >> 32);

  uint32_t __rhi = (uint32_t) (__combined >> 32);
  uint32_t __rlo = (uint32_t) __combined;

  if ((int32_t) __rhi > 0)
  {
    __rhi = (__rhi << 1) | (__rlo >> 31);
    __rlo = __rlo << 1;
    __lz++;
  }

  /* Convert to fp32mp2 */
  const uint32_t __biased_exp = 127U - __lz;
  const uint32_t __f1_bits    = __s | (__biased_exp << 23) | ((__rhi >> 8) & 0x7FFFFFU);

  const uint32_t __rem       = (__rhi << 24) | (__rlo >> 8);
  const uint32_t __rem_extra = __rlo << 24;

  if (__rem == 0U)
  {
    *__r_hi = ::cuda::std::bit_cast<_FpType>(__f1_bits);
    *__r_lo = _FpType(0);
    return;
  }

  const uint32_t __rlz = (uint32_t) ::cuda::std::countl_zero(__rem);
  uint32_t __rem_norm  = (__rlz > 0U) ? ((__rem << __rlz) | (__rem_extra >> (32U - __rlz))) : __rem;
  int __biased_exp2    = (int) __biased_exp - 24 - (int) __rlz;

  /* Round the low limb to nearest: 24 of its 32 bits are kept. */
  const uint64_t __rr = (uint64_t) __rem_norm + 0x80U;
  if ((__rr >> 32) != 0U)
  {
    __rem_norm = 0x80000000U;
    __biased_exp2 += 1;
  }
  else
  {
    __rem_norm = (uint32_t) __rr;
  }

  if (__biased_exp2 < 1)
  {
    *__r_hi = ::cuda::std::bit_cast<_FpType>(__f1_bits);
    *__r_lo = _FpType(0);
  }
  else
  {
    const uint32_t __f2_bits = __s | ((uint32_t) __biased_exp2 << 23) | ((__rem_norm >> 8) & 0x7FFFFFU);
    *__r_hi                  = ::cuda::std::bit_cast<_FpType>(__f1_bits);
    *__r_lo                  = ::cuda::std::bit_cast<_FpType>(__f2_bits);
  }
}

/*
 * Trigonometric argument reduction for fp32mp2.
 * Returns quadrant (mod 4) and reduced argument r, |r| <= 0.908.
 *
 * Three paths:
 *   Tiny:  |x| < pi/4 -> no reduction
 *   Fast:  |x| < 2^20 -> Cody-Waite with a 4-piece pi/2, |r| <= 0.908
 *   Large: |x| >= 2^20 -> Payne-Hanek (integer 2/pi table), |r| <= pi/4
 *
 * `__high` (a constant at every call) selects how the fast path accumulates
 * its terms: the form fpmp2_accuracy::high was measured with, or the shorter
 * one of the other levels. Both use the same n and the same pieces of pi/2.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_trig_reduction(
  _FpType __x_hi, _FpType __x_lo, int* __quadrant, _FpType* __r_hi, _FpType* __r_lo, const bool __high) noexcept
{
  using __afloat = fp32mp2_high;

  // The sign bit is cleared, not negated away: -0 is below pi/4 too, and comes back as -0.
  uint32_t __abs_bits = ::cuda::std::bit_cast<uint32_t>(__x_hi) & 0x7FFFFFFFU;

  /* No reduction for |x| < pi/4 */
  if (__abs_bits < 0x3F490FDBU)
  {
    *__quadrant = 0;
    *__r_hi     = __x_hi;
    *__r_lo     = __x_lo;
    return;
  }

  /* Inf / NaN -> return NaN, quadrant 0 */
  if (__abs_bits >= 0x7F800000U)
  {
    *__quadrant = 0;
    *__r_hi     = __x_hi - __x_hi;
    *__r_lo     = _FpType(0);
    return;
  }

  if (__abs_bits < 0x49800000U)
  {
    /* -- Fast path: Cody-Waite for |x_hi| < 2^20 --
     *
     * pi/2 split into 4 float pieces, whose sum misses pi/2 by 8.5e-32.
     *
     * n is x_hi * fl(2/pi) rounded to an integer. Over every float x_hi in
     * [pi/4, 2^20) that leaves |x_hi - n*pi/2| <= 0.8767, and |x_lo| <= 2^-5, so
     * |r| <= 0.908: the kernels are fitted on |r| <= 0.91.
     */
    constexpr _FpType __c1 = _FpType(1.5707962512969971e+000);
    constexpr _FpType __c2 = _FpType(7.5497894158615964e-008);
    constexpr _FpType __c3 = _FpType(5.3903029534742384e-015);
    constexpr _FpType __c4 = _FpType(-0x1.cceba4p-74);

    int __n       = ::cuda::__fpmp_fp2int_rn(__x_hi * _FpType(0x1.45f306p-1f));
    _FpType __n_f = ::cuda::__fpmp_int2fp_rn<_FpType>(__n);

    *__quadrant = __n;
    if (__high)
    {
      /* fpmp2_accuracy::high: the accumulation its kernel was measured with.
       * C1 has 2 trailing zero mantissa bits, making n*C1 exact for |n| < 2^12
       * via two_mult_fma, and accurate for larger n; two_sum gives the exact
       * x_hi - ph = s + e, and the remaining corrections are accumulated in
       * fp32mp2_high.
       */
      /* Exact product n*C1 = ph + pl */
      _FpType __pl;
      _FpType __ph = ::cuda::__fpmp_two_mult_fma(__n_f, __c1, &__pl);

      /* Exact subtraction x_hi - ph = s + e */
      _FpType __e;
      _FpType __s = ::cuda::__fpmp_two_sum(__x_hi, -__ph, &__e);

      /* Build result as fp32mp2_high from exact (s, e),
       * then accumulate corrections with full precision.
       */
      __afloat __result(__s, __e);
      /* Subtracting pl and adding x_lo as single limbs gives the same values as adding them as
       * pairs with a zero low word, in fewer operations, and makes sin, cos, sincos and tan 4-10%
       * faster on sm_100 and sm_120. On sm_90, nvcc schedules the single-limb form worse: sin,
       * cos and sincos ran 1-4% slower than with the pairs (tan 4% faster), so sm_90 keeps them.
       */
      NV_IF_ELSE_TARGET(NV_IS_EXACTLY_SM_90,
                        (__result = __result + __afloat(-__pl); __result = __result + __afloat(__x_lo);),
                        (__result = __result - __pl; __result = __result + __x_lo;))

      /* Exact product n*C2 = nC2_hi + nC2_lo via two_mult_fma */
      _FpType __n_c2_lo;
      _FpType __n_c2_hi = ::cuda::__fpmp_two_mult_fma(__n_f, __c2, &__n_c2_lo);
      __result          = __result - __afloat(__n_c2_hi, __n_c2_lo);

      /* nC3_hi + nC3_lo = n*(C3 + C4) to within 2^-47 * n*C3: n*C3 exactly, and n*C4 added
       * to its low word by one fma. Near a multiple of pi/2, r is far smaller than n*C3, so
       * neither rounding n*C3 (error up to 2^-24 * n*C3) nor cutting pi/2 at C3
       * (error n * 9.5e-23) keeps the error small relative to r.
       */
      _FpType __n_c3_lo;
      _FpType __n_c3_hi = ::cuda::__fpmp_two_mult_fma(__n_f, __c3, &__n_c3_lo);
      __n_c3_lo         = ::cuda::__fpmp_fma_rn(__n_f, __c4, __n_c3_lo);
      __result          = __result - __afloat(__n_c3_hi, __n_c3_lo);

      *__r_hi = __result.hi();
      *__r_lo = __result.lo();
    }
    else
    {
      /* s = x_hi - n*C1, exact in one fma: |s| < 1 (n*|pi/2 - C1| < 0.06), C1 is a
       * multiple of 2^-22, and so is x_hi from 2 on. Below 2, n <= 1 and x_hi is a
       * multiple of 2^-23, of 2^-24 below 1, where |s| > 1/2. Checked for every
       * float x_hi in [pi/4, 2^20).
       */
      const _FpType __s = ::cuda::__fpmp_fma_rn(__n_f, -__c1, __x_hi);

      /* n*C2 = h2 + l2 exactly. h3 + l3 = n*(C3 + C4) to within 2^-49 * n*C3: n*C3
       * exactly, and n*C4 added to its low word by one fma.
       */
      _FpType __l2;
      const _FpType __h2 = ::cuda::__fpmp_two_mult_fma(__n_f, __c2, &__l2);
      _FpType __l3;
      const _FpType __h3 = ::cuda::__fpmp_two_mult_fma(__n_f, __c3, &__l3);
      __l3               = ::cuda::__fpmp_fma_rn(__n_f, __c4, __l3);

      /* x_lo - h2 exactly, formed off the path of s. Adding s is DWPlusFP: within
       * 2u^2 of the sum whatever cancels.
       */
      _FpType __a_lo;
      const _FpType __a_hi = ::cuda::__fpmp_two_sum(__x_lo, -__h2, &__a_lo);
      __afloat __result(__a_hi, __a_lo);
      __result = __result + __s;

      /* -(l2 + h3 + l3) = u + v + w exactly. Near a multiple of pi/2 the sum so far
       * cancels against u, and v and l3 are what is left of r: rounded into one float
       * they would cost another 2^-49 * n*C3 there, as much as l3 itself is off by.
       * w is below ulp(v) / 2 and goes into the low word.
       */
      _FpType __v;
      _FpType __w;
      const _FpType __u = ::cuda::__fpmp_two_sum(-__l2, -__h3, &__v);
      __v               = ::cuda::__fpmp_two_sum(__v, -__l3, &__w);
      __result          = __result + __afloat(__u, __v);

      *__r_hi = __result.hi();
      *__r_lo = ::cuda::__fpmp_add_rn(__result.lo(), __w);
    }
  }
  else
  {
    /* -- Slow path: |x_hi| >= 2^20 -- */

    /* Payne-Hanek: combine the 2/pi fractions of x_hi and x_lo in
     * 96-bit fixed point BEFORE the pi/2 multiply, to avoid precision
     * loss from floating-point cancellation.
     */
    uint32_t __f0, __f1, __f2;
    unsigned __q_hi;
    ::cuda::__internal_fpmp2_ph_frac(__x_hi, &__q_hi, &__f0, &__f1, &__f2);

    uint32_t __x_hi_sign = ::cuda::std::bit_cast<uint32_t>(__x_hi) & 0x80000000U;
    int __q              = (int) __q_hi;

    /* Add the x_lo contribution in fixed point.  |x_lo| <= |x_hi| * 2^-24
     * can still span many quadrants, and even a small |x_lo| can
     * dominate the fraction when the result angle is near zero, so
     * handle ALL non-zero x_lo.
     */
    if (__x_lo != _FpType(0))
    {
      _FpType __abs_lo       = (__x_lo < _FpType(0)) ? -__x_lo : __x_lo;
      uint32_t __abs_lo_bits = ::cuda::std::bit_cast<uint32_t>(__abs_lo);
      bool __same_sign       = (__x_lo > _FpType(0)) == (__x_hi > _FpType(0));

      uint32_t __g0 = 0U, __g1 = 0U, __g2 = 0U;
      unsigned __q_lo = 0;

      if (__abs_lo_bits >= 0x00800000U)
      {
        ::cuda::__internal_fpmp2_ph_frac(__abs_lo, &__q_lo, &__g0, &__g1, &__g2);
      }

      if (__same_sign)
      {
        __q += (int) __q_lo;
        const uint64_t __s2 = (uint64_t) __f2 + __g2;
        const uint64_t __s1 = (uint64_t) __f1 + __g1 + (__s2 >> 32);
        const uint64_t __s0 = (uint64_t) __f0 + __g0 + (__s1 >> 32);
        __f2                = (uint32_t) __s2;
        __f1                = (uint32_t) __s1;
        __f0                = (uint32_t) __s0;
        if ((__s0 >> 32) != 0U)
        {
          __q++;
        }
      }
      else
      {
        /* f - g modulo 2^96: when f < g the wrapped value is the correct
         * fraction of the next lower quadrant. */
        __q -= (int) __q_lo;
        const bool __ge     = (__f0 > __g0) || (__f0 == __g0 && (__f1 > __g1 || (__f1 == __g1 && __f2 >= __g2)));
        const uint64_t __d2 = (uint64_t) __f2 - __g2;
        const uint64_t __d1 = (uint64_t) __f1 - __g1 - (__d2 >> 63);
        const uint64_t __d0 = (uint64_t) __f0 - __g0 - (__d1 >> 63);
        __f2                = (uint32_t) __d2;
        __f1                = (uint32_t) __d1;
        __f0                = (uint32_t) __d0;
        if (!__ge)
        {
          __q--;
        }
      }
    }

    const uint32_t __top_bit = __f0 >> 31U;
    __q += (int) __top_bit;
    if (__x_hi_sign != 0U)
    {
      __q = 0U - (unsigned) __q;
    }

    if (__top_bit != 0U)
    {
      __f0 = ~__f0;
      __f1 = ~__f1;
      __f2 = ~__f2;
      __x_hi_sign ^= 0x80000000U;
    }

    if ((__f0 | __f1 | __f2) == 0U)
    {
      *__quadrant = (int) __q;
      *__r_hi     = _FpType(0);
      *__r_lo     = _FpType(0);
      return;
    }

    *__quadrant = (int) __q;
    ::cuda::__internal_fpmp2_frac_to_angle(__f0, __f1, __f2, __x_hi_sign, __r_hi, __r_lo);
  }
}

/*
 * Constants of the fp64mp2 sin, cos and tan kernels.
 *
 * pi/2 = C1 + C2 + C3 + C4 + 0.016 * 2^-192: C1 has 33 bits, so n C1 is exact for |n| < 2^20, the
 * others 53. The sine and cosine tables hold the Taylor coefficients -1/3!, 1/5!, ... and
 * -1/2!, 1/4!, ... of u = x^2 (the first omitted term is below 2^-112 of the result for
 * |x| <= pi/4); the first __pairs have a low limb.
 */
template <typename _FpType>
struct __fpmp2_trig_consts;

template <>
struct __fpmp2_trig_consts<double>
{
  using __limb                          = double;
  static constexpr double __two_over_pi = 0x1.45f306dc9c883p-1;
  static constexpr double __c1          = 0x1.921fb544p+0;
  static constexpr double __c2          = 0x1.0b4611a626331p-34;
  static constexpr double __c3          = 0x1.1701b839a252p-88;
  static constexpr double __c4          = 0x1.27044533e63ap-142;
  static constexpr int __size           = 14;
  static constexpr int __pairs          = 8;
  static constexpr double __sin_hi[14]  = {
    -0x1.5555555555555p-3,
    0x1.1111111111111p-7,
    -0x1.a01a01a01a01ap-13,
    0x1.71de3a556c734p-19,
    -0x1.ae64567f544e4p-26,
    0x1.6124613a86d09p-33,
    -0x1.ae7f3e733b81fp-41,
    0x1.952c77030ad4ap-49,
    -0x1.2f49b46814157p-57,
    0x1.71b8ef6dcf572p-66,
    -0x1.761b41316381ap-75,
    0x1.3f3ccdd165fa9p-84,
    -0x1.d1ab1c2dccea3p-94,
    0x1.259f98b4358adp-103};
  static constexpr double __sin_lo[8] = {
    -0x1.5555555555555p-57,
    0x1.1111111111111p-63,
    -0x1.a01a01a01a01ap-73,
    -0x1.c154f8ddc6cp-73,
    0x1.c062e06d1f209p-80,
    0x1.f28e0cc748ebep-87,
    -0x1.1d8656b0ee8cbp-97,
    0x1.ac981465ddc6cp-103};
  static constexpr double __cos_hi[14] = {
    -0x1p-1,
    0x1.5555555555555p-5,
    -0x1.6c16c16c16c17p-10,
    0x1.a01a01a01a01ap-16,
    -0x1.27e4fb7789f5cp-22,
    0x1.1eed8eff8d898p-29,
    -0x1.93974a8c07c9dp-37,
    0x1.ae7f3e733b81fp-45,
    -0x1.6827863b97d97p-53,
    0x1.e542ba4020225p-62,
    -0x1.0ce396db7f853p-70,
    0x1.f2cf01972f578p-80,
    -0x1.88e85fc6a4e5ap-89,
    0x1.0a18a2635085dp-98};
  static constexpr double __cos_lo[8] = {
    0.0,
    0x1.5555555555555p-59,
    0x1.f49f49f49f49fp-65,
    0x1.a01a01a01a01ap-76,
    -0x1.cbbc05b4fa99ap-76,
    -0x1.2aec959e14c06p-83,
    -0x1.05d6f8a2efd1fp-92,
    0x1.1d8656b0ee8cbp-101};
};

/*
 * The binary expansion of 2/pi as 32-bit words, after nine zero words that stand for the bits of
 * a weight above 1/2 (a table index below the first word of 2/pi): 1280 bits, enough for a
 * double up to 2^1024. A static local of a function with internal linkage, like the tables of exp
 * and log and for the same reason.
 */
[[nodiscard]] _CCCL_HOST_DEVICE static _CCCL_FORCEINLINE uint32_t __fpmp2_trig_two_over_pi_word(const int __i) noexcept
{
  static constexpr uint32_t __table[49] = {
    0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U, 0x00000000U,
    0xa2f9836eU, 0x4e441529U, 0xfc2757d1U, 0xf534ddc0U, 0xdb629599U, 0x3c439041U, 0xfe5163abU, 0xdebbc561U, 0xb7246e3aU,
    0x424dd2e0U, 0x06492eeaU, 0x09d1921cU, 0xfe1deb1cU, 0xb129a73eU, 0xe88235f5U, 0x2ebb4484U, 0xe99c7026U, 0xb45f7e41U,
    0x3991d639U, 0x835339f4U, 0x9c845f8bU, 0xbdf9283bU, 0x1ff897ffU, 0xde05980fU, 0xef2f118bU, 0x5a0a6d1fU, 0x6d367ecfU,
    0x27cb09b7U, 0x4f463f66U, 0x9e5fea2dU, 0x7527bac7U, 0xebe5f17bU, 0x3d0739f7U, 0x8a5292eaU, 0x6bfb5fb1U, 0x1f8d5d08U,
    0x56033046U, 0xfc7b6babU, 0xf0cfbc20U, 0x9af4361dU};
  return __table[__i];
}

/*
 * Payne-Hanek for fp64mp2, stage 1: the quadrant and a 256-bit fraction (eight words, f0 the most
 * significant) of |a| * (2/pi), for the bits of a nonnegative double, a normal number of at least
 * 2^-230.
 *
 * a = m 2^E with a 53-bit m. The words T_0 ... T_9 of 2/pi from word k0 = floor((E - 2) / 32) on
 * are the ones that matter: those before them have a weight of at least 4 / a, those after
 * them contribute below 2^-234. The integer product P = m T is exact in twelve words; its bit
 * at 32 * 10 - 1 - rho, rho = E - 2 - 32 k0, has the weight 2 of the result, and the window of
 * 258 bits from there is cut out by a funnel shift of rho bits.
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_ph_frac_fp64(const uint64_t __abs_bits, unsigned* __q_out, uint32_t* __f) noexcept
{
  const uint32_t __m0 = (uint32_t) __abs_bits;
  const uint32_t __m1 = (uint32_t) ((__abs_bits >> 32) & 0xFFFFFU) | 0x100000U;

  const int __t        = (int) ((__abs_bits >> 52) & 0x7FFU) - 1075 - 2 + 320; // E - 2 + 320 >= 0
  const int __k0       = (__t >> 5) - 10 + 9; // the table has nine words in front
  const uint32_t __rho = (uint32_t) __t & 31U;

  uint32_t __p[12] = {};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __j = 0; __j < 10; ++__j)
  {
    const uint32_t __w = ::cuda::__fpmp2_trig_two_over_pi_word(__k0 + 9 - __j);
    const uint64_t __a = (uint64_t) __m0 * __w + __p[__j];
    const uint64_t __b = (uint64_t) __m1 * __w + __p[__j + 1] + (__a >> 32);
    __p[__j]           = (uint32_t) __a;
    __p[__j + 1]       = (uint32_t) __b;
    __p[__j + 2]       = (uint32_t) (__b >> 32);
  }

  // window word k: bits 31 - rho + 32 * (9 - k) ... of P, shifted left by rho
  uint32_t __v[9];
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __k = 0; __k < 9; ++__k)
  {
    __v[__k] = (__p[9 - __k] << __rho) | ((__p[8 - __k] >> 1) >> (31U - __rho));
  }
  *__q_out = __v[0] >> 30U;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __k = 0; __k < 8; ++__k)
  {
    __f[__k] = (__v[__k] << 2U) | (__v[__k + 1] >> 30U);
  }
}

/*
 * Payne-Hanek for fp64mp2, stage 2: the double pair for the nonzero fraction f (eight words) of
 * a quadrant, times pi/2, with the sign bit __s. The fraction is shifted up by whole words and
 * then bits until its top bit is set, and its top 128 bits are multiplied by 128 bits of pi/4:
 * the 160 bits of the product's top are summed exactly, the rest is below 2^-157 of it. The pair
 * is the top 53 bits, rounded to nearest, and the next 64 bits, rounded to 53.
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_frac_to_angle_fp64(uint32_t* __f, const uint64_t __s, double* __r_hi, double* __r_lo) noexcept
{
  int __lz = 0;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __i = 0; __i < 4; ++__i)
  {
    if (__f[0] == 0U)
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int __k = 0; __k < 7; ++__k)
      {
        __f[__k] = __f[__k + 1];
      }
      __f[7] = 0U;
      __lz += 32;
    }
  }
  if (__f[0] == 0U)
  {
    *__r_hi = 0.0;
    *__r_lo = 0.0;
    return;
  }
  const uint32_t __sh = (uint32_t) ::cuda::std::countl_zero(__f[0]);
  uint32_t __n[4];
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __k = 0; __k < 4; ++__k)
  {
    __n[__k] = (__f[__k] << __sh) | ((__f[__k + 1] >> 1) >> (31U - __sh));
  }
  __lz += (int) __sh;

  // n * pi/4, n a 128-bit fraction in [1/2, 1): the columns of 32-bit partial products
  constexpr uint32_t __pio4[4] = {0xc90fdaa2U, 0x2168c234U, 0xc4c6628bU, 0x80dc1cd1U};
  uint64_t __col[5]            = {};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __i = 0; __i < 4; ++__i)
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __j = 0; __j < 4; ++__j)
    {
      if (__i + __j <= 4)
      {
        const uint64_t __prod = (uint64_t) __n[__i] * __pio4[__j];
        __col[__i + __j] += __prod >> 32;
        if (__i + __j + 1 <= 4)
        {
          __col[__i + __j + 1] += __prod & 0xFFFFFFFFU;
        }
      }
    }
  }
  uint32_t __z[5];
  uint64_t __carry = 0;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __k = 4; __k >= 0; --__k)
  {
    const uint64_t __c = __col[__k] + __carry;
    __z[__k]           = (uint32_t) __c;
    __carry            = __c >> 32;
  }

  // r = z 2^(1 - lz) for z in [0.39, 0.79): scale z into [1/2, 1)
  int __e = 1 - __lz;
  if ((__z[0] >> 31) == 0U)
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __k = 0; __k < 4; ++__k)
    {
      __z[__k] = (__z[__k] << 1) | (__z[__k + 1] >> 31);
    }
    __z[4] = __z[4] << 1;
    --__e;
  }

  // z = H 2^-53 + L 2^-117, H the top 53 bits and L the next 64
  uint64_t __h = (((uint64_t) __z[0] << 32) | __z[1]) >> 11;
  uint64_t __l = ((uint64_t) (__z[1] & 0x7FFU) << 53) | ((uint64_t) __z[2] << 21) | (__z[3] >> 11);
  __h += (__l >> 63);
  const double __lo_d = (double) (int64_t) __l; // L - 2^64 when it was rounded up
  const double __hi_d = (double) __h;
  const double __sc_h = ::cuda::std::bit_cast<double>((uint64_t) (__e - 53 + 1023) << 52);
  const double __sc_l = ::cuda::std::bit_cast<double>((uint64_t) (__e - 117 + 1023) << 52);
  *__r_hi             = ::cuda::std::bit_cast<double>(::cuda::std::bit_cast<uint64_t>(__hi_d * __sc_h) ^ __s);
  *__r_lo             = ::cuda::std::bit_cast<double>(::cuda::std::bit_cast<uint64_t>(__lo_d * __sc_l) ^ __s);
}

// The reduced argument and the quadrant, returned by value.
struct __fpmp2_trig_reduced_fp64
{
  double __r_hi;
  double __r_lo;
  int __quadrant;
};

/*
 * The Payne-Hanek path of the fp64mp2 reduction, for the bits of the limbs of x. It is not
 * inlined: the path is long integer code that few arguments take, and a copy at every call of
 * sin, cos and tan would dominate the compile time of the translation unit. The result is
 * returned by value, so that the caller's reduced argument stays in registers. A template, so
 * that it needs no `inline`, which some compilers reject next to the attribute.
 */
// Some code bases define `noinline` as a macro, which would break _CCCL_NOINLINE.
#  ifdef noinline
#    pragma push_macro("noinline")
#    undef noinline
#    define _LIBCUDACXX_POP_MACRO_noinline
#  endif // defined(noinline)
template <typename = void>
_CCCL_HOST_DEVICE_API _CCCL_NOINLINE __fpmp2_trig_reduced_fp64
__internal_fpmp2_trig_reduction_large(const uint64_t __hi_bits, const uint64_t __lo_bits) noexcept
{
  const uint64_t __abs_bits = __hi_bits & 0x7FFFFFFFFFFFFFFFULL;
  const uint32_t __lo_exp   = (uint32_t) (__lo_bits >> 52) & 0x7FFU;
  // Inf / NaN in the low limb, under a finite high limb: NaN, as for one in the high limb
  if (__lo_exp == 0x7FFU)
  {
    __fpmp2_trig_reduced_fp64 __nan;
    __nan.__quadrant = 0;
    __nan.__r_hi     = ::cuda::std::bit_cast<double>(0x7FF8000000000000ULL);
    __nan.__r_lo     = 0.0;
    return __nan;
  }
  unsigned __q;
  uint32_t __f[8];
  ::cuda::__internal_fpmp2_ph_frac_fp64(__abs_bits, &__q, __f);
  // x_lo below 2^-230 moves the fraction by less than 2^-230, which is below the bits of it
  // that the result keeps
  if (__lo_exp >= 793U)
  {
    unsigned __q_lo;
    uint32_t __g[8];
    ::cuda::__internal_fpmp2_ph_frac_fp64(__lo_bits & 0x7FFFFFFFFFFFFFFFULL, &__q_lo, __g);
    uint64_t __carry = 0;
    if (((__hi_bits ^ __lo_bits) >> 63) == 0U)
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int __k = 7; __k >= 0; --__k)
      {
        const uint64_t __sum = (uint64_t) __f[__k] + __g[__k] + __carry;
        __f[__k]             = (uint32_t) __sum;
        __carry              = __sum >> 32;
      }
      __q += __q_lo + (unsigned) __carry;
    }
    else
    {
      // f - g modulo 1: when f < g the wrapped value is the fraction of the next lower quadrant
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int __k = 7; __k >= 0; --__k)
      {
        const uint64_t __dif = (uint64_t) __f[__k] - __g[__k] - __carry;
        __f[__k]             = (uint32_t) __dif;
        __carry              = __dif >> 63;
      }
      __q -= __q_lo + (unsigned) __carry;
    }
  }

  // The fraction is in [0, 1): above 1/2 the nearest multiple of pi/2 is the next one
  const uint32_t __top = __f[0] >> 31;
  __q += __top;
  uint64_t __sign = __hi_bits & 0x8000000000000000ULL;
  if (__sign != 0U)
  {
    __q = 0U - __q;
  }
  if (__top != 0U)
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __k = 0; __k < 8; ++__k)
    {
      __f[__k] = ~__f[__k];
    }
    __sign ^= 0x8000000000000000ULL;
  }
  __fpmp2_trig_reduced_fp64 __res;
  __res.__quadrant = (int) __q;
  ::cuda::__internal_fpmp2_frac_to_angle_fp64(__f, __sign, &__res.__r_hi, &__res.__r_lo);
  return __res;
}
#  ifdef _LIBCUDACXX_POP_MACRO_noinline
#    pragma pop_macro("noinline")
#    undef _LIBCUDACXX_POP_MACRO_noinline
#  endif // defined(_LIBCUDACXX_POP_MACRO_noinline)

/*
 * Trigonometric argument reduction for fp64mp2: x = n pi/2 + r, n mod 4 returned and
 * |r| <= pi/4. The same three paths as for fp32mp2:
 *   Tiny:  |x| < pi/4 -> no reduction
 *   Fast:  |x| < 2^20 -> Cody-Waite. s = x_hi - n C1 is exact (|s| < 1, and a multiple of the ulp of
 *          x_hi or of 2^-53). The rest, x_lo - n (C2 + C3 + C4), is formed as a pair and added to
 *          s, with the sums that cancel (x_lo - n C2, and s plus that) exact. The error is below
 *          2^-172, which is 2^-114 of r for |r| >= 2^-56; a smaller r goes on to Payne-Hanek
 *   Large: Payne-Hanek in 256-bit fixed point: the fractions of the 2/pi products of x_hi and x_lo
 *          are added before the multiplication by pi/2, which keeps 107 bits of r down to
 *          |r| ~ 2^-120. A pair that comes closer than that to a multiple of pi/2, which is not
 *          ruled out as it is for a single double, keeps fewer. A low limb that is not finite
 *          gives NaN here; on the other two paths it reaches the result through r
 * The reduction is the same at every accuracy level; the last argument is for the fp32mp2 overload.
 */
_CCCL_FPMP_CORE_API void __internal_fpmp2_trig_reduction(
  const double __x_hi, const double __x_lo, int* __quadrant, double* __r_hi, double* __r_lo, const bool) noexcept
{
  using _Cp                 = __fpmp2_trig_consts<double>;
  const uint64_t __hi_bits  = ::cuda::std::bit_cast<uint64_t>(__x_hi);
  const uint64_t __abs_bits = __hi_bits & 0x7FFFFFFFFFFFFFFFULL;

  // The sign bit is cleared, not negated away: -0 is below pi/4 too, and comes back as -0.
  if (__abs_bits < 0x3FE921FB54442D18ULL)
  {
    *__quadrant = 0;
    *__r_hi     = __x_hi;
    *__r_lo     = __x_lo;
    return;
  }
  // Inf / NaN
  if (__abs_bits >= 0x7FF0000000000000ULL)
  {
    *__quadrant = 0;
    *__r_hi     = __x_hi - __x_hi;
    *__r_lo     = 0.0;
    return;
  }

  if (__abs_bits < 0x4130000000000000ULL)
  {
    const int __n      = ::cuda::__fpmp_fp2int_rn(__x_hi * _Cp::__two_over_pi);
    const double __n_f = ::cuda::__fpmp_int2fp_rn<double>(__n);
    const double __s   = ::cuda::__fpmp_fma_rn(__n_f, -_Cp::__c1, __x_hi);
    double __pl2, __pl3;
    const double __ph2 = ::cuda::__fpmp_two_mult_fma(__n_f, _Cp::__c2, &__pl2);
    const double __ph3 = ::cuda::__fpmp_two_mult_fma(__n_f, _Cp::__c3, &__pl3);
    __pl3              = ::cuda::__fpmp_fma_rn(__n_f, _Cp::__c4, __pl3);

    // s + (x_lo - n C2) exactly, then the terms below it, around 2^-67 and smaller, as a pair
    double __a_lo, __e, __b_lo, __c;
    const double __a_hi = ::cuda::__fpmp_two_sum(__x_lo, -__ph2, &__a_lo);
    const double __p    = ::cuda::__fpmp_two_sum(__s, __a_hi, &__e);
    const double __b_hi = ::cuda::__fpmp_two_sum(__a_lo, -__pl2, &__b_lo);
    const double __t_hi = ::cuda::__fpmp_two_sum(__b_hi, -__ph3, &__c);
    const double __t_lo = ::cuda::__fpmp_sub_rn(::cuda::__fpmp_add_rn(__b_lo, __c), __pl3);

    double __d;
    const double __r1 = ::cuda::__fpmp_fast_two_sum(__p, __t_hi, &__d);
    const double __lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__e, __d), __t_lo);
    *__r_hi           = ::cuda::__fpmp_fast_two_sum(__r1, __lo, __r_lo);
    *__quadrant       = __n;
    // |r| >= 2^-56
    if ((::cuda::std::bit_cast<uint64_t>(*__r_hi) & 0x7FF0000000000000ULL) >= 0x3C70000000000000ULL)
    {
      return;
    }
  }

  const __fpmp2_trig_reduced_fp64 __res =
    ::cuda::__internal_fpmp2_trig_reduction_large(__hi_bits, ::cuda::std::bit_cast<uint64_t>(__x_lo));
  *__quadrant = __res.__quadrant;
  *__r_hi     = __res.__r_hi;
  *__r_lo     = __res.__r_lo;
}

/*
 * Kernel polynomial: the unnormalized pair z = u (k1 + k2 u + ... + k7 u^6) for u = x^2, where
 *   sin(x) = x (1 + z)  with the sine coefficients,
 *   cos(x) = 1 + z      with the cosine coefficients (k1 = -1/2),
 * both minimax on |x| <= 0.91 (Sollya fpminimax, k1..k3 as 48-bit pairs and k4..k7 as single
 * floats; relative error below 2^-57.4 and 2^-55.4). `__cosine` selects the set, at compile
 * time when it is a constant.
 *
 * k4..k7 run in single precision. The rounding error of the last of those steps is up to
 * 2^-25 * k4 * u^4, or 2^-42 of cos(x); it is recovered (k4 - w is exact, as |t u| < k4 / 100)
 * and carried into the pair steps. Each pair step adds its product to a coefficient at least
 * 14 times larger, so the sum is a Fast2Sum. x_lo^2 and the products of two low words are
 * dropped.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_trig_poly(
  const bool __cosine, _FpType __x_hi, _FpType __x_lo, _FpType* __z_hi, _FpType* __z_lo) noexcept
{
  // k1 hi, k1 lo, k2 hi, k2 lo, k3 hi, k3 lo, k4, k5, k6, k7
  constexpr float __sin_k[10] = {
    -0x1.555556p-3f,
    0x1.555554p-28f,
    0x1.111112p-7f,
    -0x1.dddbe4p-32f,
    -0x1.a01a02p-13f,
    0x1.780028p-39f,
    0x1.71de3cp-19f,
    -0x1.ae65dp-26f,
    0x1.61c79ap-33f,
    -0x1.e3e4bap-41f,
  };
  constexpr float __cos_k[10] = {
    -0x1p-1f,
    0.0f,
    0x1.555556p-5f,
    -0x1.5554dp-30f,
    -0x1.6c16c2p-10f,
    0x1.27164cp-35f,
    0x1.a01a02p-16f,
    -0x1.27e528p-22f,
    0x1.1effcap-29f,
    -0x1.9745dcp-37f,
  };
  float __k[10];
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __i = 0; __i < 10; ++__i)
  {
    __k[__i] = __cosine ? __cos_k[__i] : __sin_k[__i];
  }

  float __p_lo;
  float __e;

  // u = x^2
  const float __u_hi = ::cuda::__fpmp_two_mult_fma(__x_hi, __x_hi, &__p_lo);
  const float __u_lo = ::cuda::__fpmp_fma_rn(::cuda::__fpmp_add_rn(__x_hi, __x_hi), __x_lo, __p_lo);

  // w + d = k4 + u (k5 + u (k6 + u k7)), d the rounding error of the last step
  float __t       = ::cuda::__fpmp_fma_rn(__k[9], __u_hi, __k[8]);
  __t             = ::cuda::__fpmp_fma_rn(__t, __u_hi, __k[7]);
  const float __w = ::cuda::__fpmp_fma_rn(__t, __u_hi, __k[6]);
  const float __d = ::cuda::__fpmp_fma_rn(__t, __u_hi, ::cuda::__fpmp_sub_rn(__k[6], __w));

  // q3 = k3 + u (w + d)
  float __p_hi        = ::cuda::__fpmp_two_mult_fma(__w, __u_hi, &__p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__w, __u_lo, __p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__d, __u_hi, __p_lo);
  const float __q3_hi = ::cuda::__fpmp_fast_two_sum(__k[4], __p_hi, &__e);
  const float __q3_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__k[5], __p_lo), __e);

  // q2 = k2 + u q3
  __p_hi              = ::cuda::__fpmp_two_mult_fma(__q3_hi, __u_hi, &__p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__q3_hi, __u_lo, __p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__q3_lo, __u_hi, __p_lo);
  const float __q2_hi = ::cuda::__fpmp_fast_two_sum(__k[2], __p_hi, &__e);
  const float __q2_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__k[3], __p_lo), __e);

  // q1 = k1 + u q2
  __p_hi              = ::cuda::__fpmp_two_mult_fma(__q2_hi, __u_hi, &__p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__q2_hi, __u_lo, __p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__q2_lo, __u_hi, __p_lo);
  const float __q1_hi = ::cuda::__fpmp_fast_two_sum(__k[0], __p_hi, &__e);
  const float __q1_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__k[1], __p_lo), __e);

  // z = u q1
  *__z_hi = ::cuda::__fpmp_two_mult_fma(__q1_hi, __u_hi, &__p_lo);
  __p_lo  = ::cuda::__fpmp_fma_rn(__q1_hi, __u_lo, __p_lo);
  *__z_lo = ::cuda::__fpmp_fma_rn(__q1_lo, __u_hi, __p_lo);
}

// g[_Kp] + u (g[_Kp + 1] + u (...)) in one limb: the sine or the cosine coefficients, by __cosine.
template <class _Cp, int _Kp>
[[nodiscard]] _CCCL_FPMP_CORE_API typename _Cp::__limb
__fpmp2_trig_tail(const bool __cosine, [[maybe_unused]] const typename _Cp::__limb __u) noexcept
{
  constexpr typename _Cp::__limb __s = _Cp::__sin_hi[_Kp];
  constexpr typename _Cp::__limb __c = _Cp::__cos_hi[_Kp];
  const typename _Cp::__limb __g     = __cosine ? __c : __s;
  if constexpr (_Kp + 1 < _Cp::__size)
  {
    return ::cuda::__fpmp_fma_rn(__u, ::cuda::__fpmp2_trig_tail<_Cp, _Kp + 1>(__cosine, __u), __g);
  }
  else
  {
    return __g;
  }
}

// g[_Jp] + u (g[_Jp + 1] + u (...)) as a pair that is not renormalized, like __fpmp_poly_head but
// with the sine or the cosine coefficients selected at run time.
template <class _Cp, int _Jp>
_CCCL_FPMP_CORE_API void __fpmp2_trig_head(
  const bool __cosine,
  const typename _Cp::__limb __u_hi,
  [[maybe_unused]] const typename _Cp::__limb __u_lo,
  typename _Cp::__limb* __p_hi,
  typename _Cp::__limb* __p_lo) noexcept
{
  using _Tp            = typename _Cp::__limb;
  constexpr _Tp __s_hi = _Cp::__sin_hi[_Jp];
  constexpr _Tp __c_hi = _Cp::__cos_hi[_Jp];
  constexpr _Tp __s_lo = _Cp::__sin_lo[_Jp];
  constexpr _Tp __c_lo = _Cp::__cos_lo[_Jp];
  const _Tp __g_hi     = __cosine ? __c_hi : __s_hi;
  const _Tp __g_lo     = __cosine ? __c_lo : __s_lo;
  if constexpr (_Jp + 1 == _Cp::__pairs)
  {
    *__p_hi = __g_hi;
    *__p_lo = ::cuda::__fpmp_fma_rn(__u_hi, ::cuda::__fpmp2_trig_tail<_Cp, _Jp + 1>(__cosine, __u_hi), __g_lo);
  }
  else
  {
    _Tp __q_hi, __q_lo, __m_hi, __m_lo, __e;
    ::cuda::__fpmp2_trig_head<_Cp, _Jp + 1>(__cosine, __u_hi, __u_lo, &__q_hi, &__q_lo);
    ::cuda::__internal_fpmp2_mul_unnormalized(__u_hi, __u_lo, __q_hi, __q_lo, &__m_hi, &__m_lo);
    *__p_hi = ::cuda::__fpmp_fast_two_sum(__g_hi, __m_hi, &__e);
    *__p_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__e, __g_lo), __m_lo);
  }
}

/*
 * fp64mp2 kernel polynomial: the unnormalized pair z = u (k1 + k2 u + ... + k14 u^13) for
 * u = x^2, |x| <= pi/4, the Taylor series with sin(x) = x (1 + z) and cos(x) = 1 + z. Each pair
 * step adds its product to a coefficient at least 6 times larger, so the sum is a Fast2Sum.
 * x_lo^2 and the products of two low limbs are dropped.
 */
_CCCL_FPMP_CORE_API void __internal_fpmp2_trig_poly(
  const bool __cosine, const double __x_hi, const double __x_lo, double* __z_hi, double* __z_lo) noexcept
{
  using _Cp = __fpmp2_trig_consts<double>;
  double __u_lo;
  double __u_hi = ::cuda::__fpmp_two_mult_fma(__x_hi, __x_hi, &__u_lo);
  __u_lo =
    ::cuda::__fpmp_fma_rn(__x_lo, __x_lo, ::cuda::__fpmp_fma_rn(::cuda::__fpmp_add_rn(__x_hi, __x_hi), __x_lo, __u_lo));
  __u_hi = ::cuda::__fpmp_fast_two_sum(__u_hi, __u_lo, &__u_lo);
  double __q_hi, __q_lo;
  ::cuda::__fpmp2_trig_head<_Cp, 0>(__cosine, __u_hi, __u_lo, &__q_hi, &__q_lo);
  __q_hi = ::cuda::__fpmp_fast_two_sum(__q_hi, __q_lo, &__q_lo);
  ::cuda::__internal_fpmp2_mul_unnormalized(__u_hi, __u_lo, __q_hi, __q_lo, __z_hi, __z_lo);
  *__z_hi = ::cuda::__fpmp_fast_two_sum(*__z_hi, *__z_lo, __z_lo);
}

/*
 * cos(x) when `__cosine`, else sin(x), for |x| <= 0.91: a (1 + z) with a = 1 or a = x and
 * the matching coefficients. One polynomial serves sin(x) and cos(x) of a reduced argument
 * whose quadrant picks the function. |z| < 1/2, so a + a z is a Fast2Sum.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_sin_or_cos_kernel(
  const bool __cosine, _FpType __x_hi, _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  _FpType __z_hi;
  _FpType __z_lo;
  ::cuda::__internal_fpmp2_trig_poly(__cosine, __x_hi, __x_lo, &__z_hi, &__z_lo);

  const _FpType __a_hi = __cosine ? _FpType(1) : __x_hi;
  const _FpType __a_lo = __cosine ? _FpType(0) : __x_lo;

  _FpType __y_lo;
  _FpType __e;
  const _FpType __y_hi = ::cuda::__fpmp_two_mult_fma(__a_hi, __z_hi, &__y_lo);
  __y_lo               = ::cuda::__fpmp_fma_rn(__a_hi, __z_lo, __y_lo);
  __y_lo               = ::cuda::__fpmp_fma_rn(__a_lo, __z_hi, __y_lo);
  const _FpType __r_hi = ::cuda::__fpmp_fast_two_sum(__a_hi, __y_hi, &__e);
  const _FpType __r_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__a_lo, __y_lo), __e);
  *__res_hi            = ::cuda::__fpmp_fast_two_sum(__r_hi, __r_lo, __res_lo);
}

/*
 * Sin kernel: sin(x) = x (1 + z) for |x| <= 0.91.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_sin_kernel(_FpType __x_hi, _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_sin_or_cos_kernel(false, __x_hi, __x_lo, __res_hi, __res_lo);
}

/*
 * Cos kernel: cos(x) = 1 + z for |x| <= 0.91. The same value as
 * __internal_fpmp2_sin_or_cos_kernel gives with a = 1, without its products by 1 and 0.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_cos_kernel(_FpType __x_hi, _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  _FpType __z_hi;
  _FpType __z_lo;
  ::cuda::__internal_fpmp2_trig_poly(true, __x_hi, __x_lo, &__z_hi, &__z_lo);

  _FpType __e;
  const _FpType __r_hi = ::cuda::__fpmp_fast_two_sum(_FpType(1), __z_hi, &__e);
  const _FpType __r_lo = ::cuda::__fpmp_add_rn(__z_lo, __e);
  *__res_hi            = ::cuda::__fpmp_fast_two_sum(__r_hi, __r_lo, __res_lo);
}

/*
 * fpmp2_accuracy::high: sin and cos kernel for |r| <= pi/4 (plus the slack of a
 * float-estimated quadrant), both from one call since every caller needs both:
 *   sin(r) = r + r * (u * Qs(u)),  Qs(u) = -1/3! + u/5! - ... + u^6 (-1/15!)
 *   cos(r) = 1 + u * Qc(u),        Qc(u) = -1/2! + u/4! - ... + u^7 (1/16!)
 * with u = r^2 shared.  A coefficient can stay a plain float only when
 * one float ulp of it, times its power of r at |r| = pi/4, stays below
 * ~2^-50 of the result: that holds from 1/11! (sin) and 1/12! (cos) on
 * (1/10! as a float still cost cos ~1.5 u^2 at |r| = pi/4, the difference
 * between 45 and 46 bits on the test datasets).
 * 1/8! stored as a float cost cos 20 u^2 of coefficient rounding plus
 * ~50 u^2 of Horner rounding at |r| = pi/4 -- the 41-bit floor that sin,
 * cos, tan, sinpi and cospi all showed -- and 1/9! as a float cost sin
 * ~7 u^2.  The ff Horner steps use the Fast2Sum variant (|v*u| is at
 * most 3 % of the next coefficient), and the final additions to r and
 * to 1 do the same, which pays for the two extra ff terms.
 */
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincos_kernel(
  const float __r_hi, const float __r_lo, float* __s_hi, float* __s_lo, float* __c_hi, float* __c_lo) noexcept
{
  using __ffloat = fp32mp2_low;

  constexpr __ffloat __sin_c[7] = {
    __ffloat(-1.6666666666666666e-01), /* [0] -1/3!  */
    __ffloat(8.3333333333333333e-03), /* [1]  1/5!  */
    __ffloat(-1.9841269841269841e-04), /* [2] -1/7!  */
    __ffloat(2.7557319223985893e-06), /* [3]  1/9!  (last float-float term) */
    /* high-order M = 3 entries: .lo() == 0 by construction */
    __ffloat(-2.5052108385441719e-08f), /* [4] -1/11! */
    __ffloat(1.6059043836821615e-10f), /* [5]  1/13! */
    __ffloat(-7.6471637318198165e-13f) /* [6] -1/15! */
  };
  constexpr __ffloat __cos_c[8] = {
    __ffloat(-5.0000000000000000e-01), /* [0] -1/2!  */
    __ffloat(4.1666666666666667e-02), /* [1]  1/4!  */
    __ffloat(-1.3888888888888889e-03), /* [2] -1/6!  */
    __ffloat(2.4801587301587302e-05), /* [3]  1/8!  */
    __ffloat(-2.7557319223985893e-07), /* [4] -1/10! (last float-float term) */
    /* high-order M = 3 entries: .lo() == 0 by construction */
    __ffloat(2.0876756987868099e-09f), /* [5]  1/12! */
    __ffloat(-1.1470745597729725e-11f), /* [6] -1/14! */
    __ffloat(4.7794773323873853e-14f) /* [7]  1/16! */
  };

  const __ffloat __r(__r_hi, __r_lo);
  const __ffloat __u = __r * __r;

  /* sin(r) = r + r * (u * Qs(u)); |r * u * Qs| <= 0.13 |r|, so Fast2Sum applies */
  const __ffloat __qs = ::cuda::__fpmp_poly_eval<__fpmp_poly_method::horner_mixed_fast, 3>(__u, __sin_c);
  const __ffloat __ps = (__qs * __u) * __r;
  float __sl;
  const float __sh = ::cuda::__fpmp_fast_two_sum(__r_hi, __ps.hi(), &__sl);
  __sl             = __sl + (__r_lo + __ps.lo());
  *__s_hi          = ::cuda::__fpmp_fast_two_sum(__sh, __sl, __s_lo);

  /* cos(r) = 1 + u * Qc(u); |u * Qc| <= 0.32 */
  const __ffloat __qc = ::cuda::__fpmp_poly_eval<__fpmp_poly_method::horner_mixed_fast, 3>(__u, __cos_c);
  const __ffloat __pc = __qc * __u;
  float __cl;
  const float __ch = ::cuda::__fpmp_fast_two_sum(1.0f, __pc.hi(), &__cl);
  __cl             = __cl + __pc.lo();
  *__c_hi          = ::cuda::__fpmp_fast_two_sum(__ch, __cl, __c_lo);
}

// fp64mp2 has one kernel for every level
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincos_kernel(
  const double __r_hi, const double __r_lo, double* __s_hi, double* __s_lo, double* __c_hi, double* __c_lo) noexcept
{
  ::cuda::__internal_fpmp2_sin_kernel(__r_hi, __r_lo, __s_hi, __s_lo);
  ::cuda::__internal_fpmp2_cos_kernel(__r_hi, __r_lo, __c_hi, __c_lo);
}

/*
 * ====================================================================
 * Internal kernels for asin, acos, atan and atan2
 * ====================================================================
 *
 * This table-driven kernel serves fpmp2_accuracy::low and the default level of fp32mp2, and
 * every level of fp64mp2; fp32mp2 at fpmp2_accuracy::high has the polynomial kernels further
 * down (__internal_fpmp2_high_*), 1 to 1.5 bits more accurate for two to three times the
 * instructions. Both sit behind the same entry code, so the special values are those of one
 * function. The kernels are the same for both limb types; the tables, the constants and the
 * series are the limb type's own.
 *
 * All four functions find the angle of a point (M, m), 0 <= m <= M, from one table:
 *
 *   atan(m / M) = atan(c) + atan(t),   c = i/16,   t = (m - c M) / (M + c m).
 *
 * i is the integer part of 16 m/M + 1/4 (from a quotient in one limb), which leaves
 * -1/64 <= t <= 3/64 and makes the leading limbs of m and c M cancel exactly (Sterbenz:
 * m / (c M) is within [3/4, 7/4] for i >= 1). The asymmetric interval keeps the first table
 * entry from cancelling half of its own magnitude against t.
 *
 *   atan(x), atan2(y, x):  (M, m) = (|x|, |y|) sorted, one pair division for t.
 *   asin(x), acos(x):      (M, m) = (|x|, sqrt((1 - |x|)(1 + |x|))) sorted, a point of the
 *                          unit circle. There t is replaced by the sine of the same angle,
 *                          (m - c M) cos(atan(c)), a product by a table entry instead of a
 *                          division, and the series is that of asin instead of atan. For i = 0
 *                          that is m itself, so asin(x) for small x does not depend on the root.
 *
 * The octant is folded into the table: its four rows hold atan(c), pi/2 - atan(c),
 * pi/2 + atan(c) and pi - atan(c), and the odd rows take -t. The rows at c = 0 and c = 1
 * are also the exact results for zero and infinite arguments.
 *
 * The series is t (1 + k1 t^2 + k2 t^4 + ...) on |t| <= 0.0475:
 *
 *   float: k1 ... k4, minimax (Sollya fpminimax), k1 and k2 as 48-bit pairs, k3 and k4 as single
 *          floats; relative error below 2^-56.3 for atan and 2^-58.4 for asin.
 *   double: k1 ... k9 as the Chebyshev interpolant of (atan(t) / t - 1) / t^2 (asin likewise),
 *          the first five as pairs; the fit is good to 2^-109 of the result for atan and
 *          2^-111 for asin, which leaves the error of the arithmetic.
 *
 * NaN, infinite and out-of-domain arguments are answered on entry: nothing below relies on
 * them propagating through the arithmetic.
 * ====================================================================
 */

template <typename _FpType>
struct alignas(2 * sizeof(_FpType)) __fpmp2_atan_entry
{
  _FpType __hi;
  _FpType __lo;
};

// Rounded from 600-bit values. A static local of a function with internal linkage, like the
// tables of exp and log and for the same reason.
[[nodiscard]] _CCCL_HOST_DEVICE static _CCCL_FORCEINLINE __fpmp2_atan_entry<float>
__fpmp2_atan_table_fp32(const int __row, const int __i) noexcept
{
  static constexpr __fpmp2_atan_entry<float> __table[5][17] = {
    // atan(i/16)
    {
      {0.0f, 0.0f},
      {0x1.ff55bcp-5f, -0x1.1a6042p-30f},
      {0x1.fd5baap-4f, -0x1.54f424p-30f},
      {0x1.7b97b4p-3f, 0x1.79cb6p-28f},
      {0x1.f5b76p-3f, -0x1.b4dfc8p-29f},
      {0x1.362774p-2f, -0x1.1f0286p-27f},
      {0x1.6f6194p-2f, 0x1.e4defp-30f},
      {0x1.a64eecp-2f, 0x1.e611fep-29f},
      {0x1.dac67p-2f, 0x1.586ed4p-28f},
      {0x1.0657eap-1f, -0x1.6499e6p-26f},
      {0x1.1e00bap-1f, 0x1.7bdfd6p-26f},
      {0x1.345f02p-1f, -0x1.98e422p-28f},
      {0x1.4978fap-1f, 0x1.934f7p-28f},
      {0x1.5d5898p-1f, 0x1.c5a6c6p-27f},
      {0x1.700a7cp-1f, 0x1.5e118cp-27f},
      {0x1.819d0cp-1f, -0x1.1d4eb6p-26f},
      {0x1.921fb6p-1f, -0x1.777a5cp-26f},
    },
    // pi/2 - atan(i/16)
    {
      {0x1.921fb6p0f, -0x1.777a5cp-25f},
      {0x1.822508p0f, -0x1.2ea75ap-25f},
      {0x1.7249fap0f, 0x1.532d44p-25f},
      {0x1.62acbep0f, 0x1.594c38p-25f},
      {0x1.5368cap0f, -0x1.5c2c6p-25f},
      {0x1.4495d8p0f, 0x1.a08c8ap-26f},
      {0x1.36475p0f, 0x1.e57aaep-27f},
      {0x1.288bfap0f, 0x1.a8920cp-27f},
      {0x1.1b6e1ap0f, -0x1.a28838p-25f},
      {0x1.0ef3cp0f, 0x1.3ad296p-25f},
      {0x1.031f58p0f, -0x1.ab5242p-28f},
      {0x1.efe068p-1f, 0x1.77444ep-26f},
      {0x1.dac67p-1f, 0x1.586ed4p-27f},
      {0x1.c6e6d2p-1f, 0x1.71bf18p-29f},
      {0x1.b434eep-1f, 0x1.8809fep-28f},
      {0x1.a2a26p-1f, -0x1.d1a604p-26f},
      {0x1.921fb6p-1f, -0x1.777a5cp-26f},
    },
    // pi/2 + atan(i/16)
    {
      {0x1.921fb6p0f, -0x1.777a5cp-25f},
      {0x1.a21a64p0f, -0x1.c04d6p-25f},
      {0x1.b1f57p0f, -0x1.0887f8p-27f},
      {0x1.c192acp0f, -0x1.2103c4p-27f},
      {0x1.d0d6a2p0f, -0x1.92c85ap-25f},
      {0x1.dfa992p0f, 0x1.031406p-27f},
      {0x1.edf81ap0f, 0x1.2f5936p-26f},
      {0x1.fbb37p0f, 0x1.4dcd86p-26f},
      {0x1.0468a8p1f, 0x1.59c9bep-24f},
      {0x1.0aa5d4p1f, 0x1.eb1c58p-24f},
      {0x1.10900ap1f, -0x1.5cc538p-24f},
      {0x1.16279cp1f, -0x1.d54b7p-24f},
      {0x1.1b6e1ap1f, -0x1.a28838p-24f},
      {0x1.2066p1f, 0x1.7cf7aap-24f},
      {0x1.25127ap1f, -0x1.1ff5fap-25f},
      {0x1.29771ep1f, -0x1.0310dcp-24f},
      {0x1.2d97c8p1f, -0x1.99bc5cp-28f},
    },
    // pi - atan(i/16)
    {
      {0x1.921fb6p1f, -0x1.777a5cp-24f},
      {0x1.8a225ep1f, 0x1.59de48p-25f},
      {0x1.8234d8p1f, -0x1.2268c6p-28f},
      {0x1.7a663ap1f, -0x1.e2e26p-29f},
      {0x1.72c44p1f, -0x1.69d35ep-24f},
      {0x1.6b5ac6p1f, 0x1.ac65f4p-24f},
      {0x1.643382p1f, 0x1.80f228p-24f},
      {0x1.5d55d8p1f, -0x1.0d55dap-25f},
      {0x1.56c6e8p1f, -0x1.8d014ap-24f},
      {0x1.5089bap1f, 0x1.e1ac1cp-24f},
      {0x1.4a9f86p1f, 0x1.298daep-24f},
      {0x1.4507f4p1f, 0x1.a213e6p-24f},
      {0x1.3fc176p1f, 0x1.6f50acp-24f},
      {0x1.3ac99p1f, -0x1.b02f36p-24f},
      {0x1.361d16p1f, 0x1.730dc6p-26f},
      {0x1.31b872p1f, 0x1.9fb2a2p-25f},
      {0x1.2d97c8p1f, -0x1.99bc5cp-28f},
    },
    // cos(atan(i/16))
    {
      {1.0f, 0.0f},
      {0x1.ff00cp-1f, -0x1.3ee8fcp-26f},
      {0x1.fc0bd8p-1f, 0x1.141e3cp-26f},
      {0x1.f73b06p-1f, -0x1.3e058ep-30f},
      {0x1.f0b684p-1f, 0x1.1a55e4p-26f},
      {0x1.e8b19ap-1f, -0x1.ed38d4p-27f},
      {0x1.df668ap-1f, -0x1.20672cp-27f},
      {0x1.d51292p-1f, 0x1.fd94eap-26f},
      {0x1.c9f25cp-1f, 0x1.6ffb76p-27f},
      {0x1.be3f26p-1f, 0x1.7e31cp-29f},
      {0x1.b22cd6p-1f, -0x1.24f05p-26f},
      {0x1.a5e8d2p-1f, 0x1.6be074p-26f},
      {0x1.99999ap-1f, -0x1.99999ap-27f},
      {0x1.8d5edp-1f, 0x1.c3bcap-27f},
      {0x1.8151bcp-1f, -0x1.e40478p-27f},
      {0x1.7585e6p-1f, 0x1.03fcdep-26f},
      {0x1.6a09e6p-1f, 0x1.9fcef4p-27f},
    },
  };
  return __table[__row][__i];
}

[[nodiscard]] _CCCL_HOST_DEVICE static _CCCL_FORCEINLINE __fpmp2_atan_entry<double>
__fpmp2_atan_table_fp64(const int __row, const int __i) noexcept
{
  static constexpr __fpmp2_atan_entry<double> __table[5][17] = {
    // atan(i/16)
    {
      {0.0, 0.0},
      {0x1.ff55bb72cfdeap-5, -0x1.c934d86d23f1dp-60},
      {0x1.fd5ba9aac2f6ep-4, -0x1.cd37686760c17p-59},
      {0x1.7b97b4bce5b02p-3, 0x1.347b0b4f881cap-58},
      {0x1.f5b75f92c80ddp-3, 0x1.8ab6e3cf7afbdp-57},
      {0x1.362773707ebccp-2, -0x1.963a544b672d8p-57},
      {0x1.6f61941e4def1p-2, -0x1.c63aae6f6e918p-56},
      {0x1.a64eec3cc23fdp-2, -0x1.24dec1b50b7ffp-56},
      {0x1.dac670561bb4fp-2, 0x1.a2b7f222f65e2p-56},
      {0x1.0657e94db30dp-1, -0x1.d5b495f6349e6p-56},
      {0x1.1e00babdefeb4p-1, -0x1.928df287a668fp-58},
      {0x1.345f01cce37bbp-1, 0x1.1021137c71102p-55},
      {0x1.4978fa3269ee1p-1, 0x1.2419a87f2a458p-56},
      {0x1.5d58987169b18p-1, 0x1.0028e4bc5e7cap-57},
      {0x1.700a7c5784634p-1, -0x1.8c34d25aadef6p-56},
      {0x1.819d0b7158a4dp-1, -0x1.bf76229d3b917p-56},
      {0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55},
    },
    // pi/2 - atan(i/16)
    {
      {0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54},
      {0x1.82250768ac529p+0, -0x1.e78c96d05afcbp-58},
      {0x1.7249faa996a21p+0, 0x1.a8cc1e7480c68p-54},
      {0x1.62acbeaca61b8p+0, 0x1.c6ac9f134fa91p-60},
      {0x1.5368c951e9cfdp+0, -0x1.96f47948a99f1p-54},
      {0x1.4495d86823225p+0, 0x1.4d29adbab2a62p-54},
      {0x1.3647503caf55cp+0, 0x1.17e21d9a42c9ap-55},
      {0x1.288bfa3512419p+0, 0x1.8e684e7a2281bp-56},
      {0x1.1b6e192ebbe44p+0, 0x1.b1b466a88828ep-54},
      {0x1.0ef3c09d694bp+0, 0x1.8fcf88aed2e8p-54},
      {0x1.031f57e54adbep+0, 0x1.338b4259c027p-54},
      {0x1.efe068bba2275p-1, 0x1.24a3b2e61a70bp-55},
      {0x1.dac670561bb4fp-1, 0x1.a2b7f222f65e2p-55},
      {0x1.c6e6d2171bf18p-1, 0x1.f4ba8d3373e1bp-55},
      {0x1.b434ee31013fdp-1, -0x1.0520d0701d877p-55},
      {0x1.a2a25f172cfe4p-1, -0x1.d700509dad6cep-56},
      {0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55},
    },
    // pi/2 + atan(i/16)
    {
      {0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54},
      {0x1.a21a631fd9508p+0, -0x1.acc270306ecf6p-54},
      {0x1.b1f56fdeef00fp+0, 0x1.17f14fdc1574cp-55},
      {0x1.c192abdbdf879p+0, -0x1.d255ec19c1bddp-54},
      {0x1.d0d6a1369bd34p+0, -0x1.a23602a65700cp-57},
      {0x1.dfa992206280bp+0, 0x1.cf36314fb1b58p-55},
      {0x1.edf81a4bd64d4p+0, 0x1.a8d3b7956a1c1p-54},
      {0x1.fbb3705373617p+0, 0x1.d12ab2c402e07p-54},
      {0x1.0468a8ace4df6p+1, 0x1.0620bf7406affp-55},
      {0x1.0aa5d4f58e2cp+1, 0x1.49ea7b677131bp-55},
      {0x1.109009519d639p+1, 0x1.01398408cb59ep-54},
      {0x1.16279b155a47bp+1, -0x1.76344c4206ddfp-56},
      {0x1.1b6e192ebbe44p+1, 0x1.b1b466a88828ep-53},
      {0x1.206600be7bd52p+1, 0x1.3a677fc8d19p-54},
      {0x1.251279b802819p+1, 0x1.6eaa5d3534893p-55},
      {0x1.29771d7e7791fp+1, 0x1.55426d44fb6e1p-53},
      {0x1.2d97c7f3321d2p+1, 0x1.a79394c9e8a0ap-54},
    },
    // pi - atan(i/16)
    {
      {0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53},
      {0x1.8a225e5677921p+1, -0x1.820b331ddff7bp-53},
      {0x1.8234d7f6ecb9dp+1, -0x1.3cd17e5a39792p-54},
      {0x1.7a6639f874768p+1, 0x1.217d15ad92ff1p-54},
      {0x1.72c43f4b1650ap+1, 0x1.c1b6f4f44e10bp-53},
      {0x1.6b5ac6d632f9fp+1, -0x1.9873ef1407997p-54},
      {0x1.643382c07913ap+1, 0x1.a65371fe67254p-54},
      {0x1.5d55d7bcaa899p+1, -0x1.4101c49818cf9p-53},
      {0x1.56c6e7397f5aep+1, 0x1.660b64ece6f4bp-53},
      {0x1.5089baf0d60e4p+1, 0x1.5518f5f00c544p-53},
      {0x1.4a9f8694c6d6bp+1, 0x1.26f6d2c582f3bp-53},
      {0x1.4507f4d109f29p+1, 0x1.d65a1e52297c6p-53},
      {0x1.3fc176b7a856p+1, -0x1.441a3bd3f1083p-58},
      {0x1.3ac98f27e8652p+1, 0x1.0a5fd4e57fd8ap-53},
      {0x1.361d162e61b8bp+1, 0x1.4be8fd7c9b7e6p-53},
      {0x1.31b87267eca85p+1, 0x1.49449e13b4ca7p-55},
      {0x1.2d97c7f3321d2p+1, 0x1.a79394c9e8a0ap-54},
    },
    // cos(atan(i/16))
    {
      {0x1p+0, 0.0},
      {0x1.ff00bf608b827p-1, 0x1.8a9216b1f05acp-56},
      {0x1.fc0bd88a0f1d9p-1, 0x1.8adb190ec3adep-56},
      {0x1.f73b05f60fd39p-1, 0x1.2f00ac97d4056p-56},
      {0x1.f0b6848d2af1cp-1, 0x1.4662c4cc8a644p-56},
      {0x1.e8b19984b1caep-1, 0x1.ceaf5c1d7522cp-55},
      {0x1.df6689b7e635p-1, -0x1.3fa4698a7aa0bp-55},
      {0x1.d51292feca74cp-1, -0x1.ece020e8807d9p-55},
      {0x1.c9f25c5bfedd9p-1, 0x1.ab294a33804a5p-56},
      {0x1.be3f2617e31cp-1, 0x1.e3f1375357fb6p-57},
      {0x1.b22cd56d87d7ep-1, -0x1.640524fad1881p-55},
      {0x1.a5e8d2b5f03a5p-1, -0x1.89db9ab02ac1cp-56},
      {0x1.999999999999ap-1, -0x1.999999999999ap-55},
      {0x1.8d5ed070ef27dp-1, -0x1.28fb91ebef5f9p-57},
      {0x1.8151bb86fee1dp-1, 0x1.6450ea2746cf5p-57},
      {0x1.7585e681fe6f2p-1, -0x1.94231a8059c23p-55},
      {0x1.6a09e667f3bcdp-1, -0x1.bdd3413b26456p-55},
    },
  };
  return __table[__row][__i];
}

template <typename _FpType>
[[nodiscard]] _CCCL_FPMP_CORE_API __fpmp2_atan_entry<_FpType> __fpmp2_atan_table(const int __row, const int __i) noexcept
{
  if constexpr (__fpmp2_is_fp32_v<_FpType>)
  {
    return ::cuda::__fpmp2_atan_table_fp32(__row, __i);
  }
  else
  {
    return ::cuda::__fpmp2_atan_table_fp64(__row, __i);
  }
}

/*
 * The constants of the entry code for a limb type: the sign mask and the bits of the limits
 * that absolute values are compared with as integers, and the scales that bring the larger
 * operand of atan2 into [1, 2^64) (double: [1, 2^512)). atan(x) is +-pi/2 to the last bit beyond
 * 2^60 (double: 2^120).
 */
template <typename _FpType>
struct __fpmp2_invtrig_consts;

template <>
struct __fpmp2_invtrig_consts<float>
{
  using __uint                       = uint32_t;
  static constexpr __uint __sign_bit = 0x80000000u;
  static constexpr __uint __abs_mask = 0x7FFFFFFFu;
  static constexpr __uint __inf_bits = 0x7F800000u;
  static constexpr __uint __one_bits = 0x3F800000u; // 1

  static constexpr __uint __atan_max_bits = 0x5D800000u; // 2^60
  static constexpr __uint __scale_up_bits = 0x5F800000u; // 2^64
  static constexpr __uint __scale_dn_bits = 0x1F800000u; // 2^-64
  static constexpr float __scale_up       = 0x1p64f;
  static constexpr float __scale_dn       = 0x1p-64f;
  static constexpr float __scale_extra    = 0x1p86f; // 2^-149 __scale_up __scale_extra = 2
};

template <>
struct __fpmp2_invtrig_consts<double>
{
  using __uint                       = uint64_t;
  static constexpr __uint __sign_bit = 0x8000000000000000ull;
  static constexpr __uint __abs_mask = 0x7FFFFFFFFFFFFFFFull;
  static constexpr __uint __inf_bits = 0x7FF0000000000000ull;
  static constexpr __uint __one_bits = 0x3FF0000000000000ull; // 1

  static constexpr __uint __atan_max_bits = 0x4770000000000000ull; // 2^120
  static constexpr __uint __scale_up_bits = 0x5FF0000000000000ull; // 2^512
  static constexpr __uint __scale_dn_bits = 0x1FF0000000000000ull; // 2^-512
  static constexpr double __scale_up      = 0x1p512;
  static constexpr double __scale_dn      = 0x1p-512;
  static constexpr double __scale_extra   = 0x1p562; // 2^-1074 __scale_up __scale_extra = 1
};

/*
 * The series of the double kernel, G(u) = k1 + u (k2 + u (...)) for u = t^2, as tables for
 * __fpmp_poly_head: atan(t) = t + t u G(u), and asin(t) likewise with the second table (`_Unit`).
 */
template <bool _Unit>
struct __fpmp2_atan_poly;

template <>
struct __fpmp2_atan_poly<false>
{
  using __limb                    = double;
  static constexpr int __size     = 9;
  static constexpr int __pairs    = 5;
  static constexpr double __hi[9] = {
    -0x1.5555555555555p-2,
    0x1.999999999999ap-3,
    -0x1.2492492492492p-3,
    0x1.c71c71c71c71cp-4,
    -0x1.745d1745d15ecp-4,
    0x1.3b13b13aa77bp-4,
    -0x1.11110fd2fc05ep-4,
    0x1.e1dd9fa54dcdfp-5,
    -0x1.ab37f21bf33eep-5};
  static constexpr double __lo[5] = {
    -0x1.55555555554a4p-56,
    -0x1.999999b1d7166p-57,
    -0x1.248de9f2d0d38p-57,
    0x1.2bacd8db4ce01p-58,
    0x1.f5f1c19384272p-59};
};

template <>
struct __fpmp2_atan_poly<true>
{
  using __limb                    = double;
  static constexpr int __size     = 9;
  static constexpr int __pairs    = 5;
  static constexpr double __hi[9] = {
    0x1.5555555555555p-3,
    0x1.3333333333333p-4,
    0x1.6db6db6db6db7p-5,
    0x1.f1c71c71c71c7p-6,
    0x1.6e8ba2e8ba3e1p-6,
    0x1.1c4ec4ec01377p-6,
    0x1.c9999b6113ae4p-7,
    0x1.7a847c46060a5p-7,
    0x1.42aca10c0e828p-7};
  static constexpr double __lo[5] = {
    0x1.5555555555595p-57, 0x1.999999883430fp-59, -0x1.248c02f37c635p-60, 0x1.2272f4c7552e8p-67, -0x1.b39bc81a65166p-62};
};

/*
 * y = atan(t) - t (or asin(t) - t with `_Unit`) for a pair |t| <= 0.0475, as a pair that is not
 * renormalized: t u G(u), u = t^2.
 *
 * In float, G is k1 + u (k2 + u (k3 + u k4)) with k3 and k4 in single precision; the step at k2
 * adds its product to the low word of k2, which is exact enough because the product is below
 * 2^-9 of k2. The remaining steps are pair steps whose sums are Fast2Sums: each adds a product
 * to a term at least 2^8 times larger.
 */
template <bool _Unit>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_atan_series(const float __t_hi, const float __t_lo, float* __y_hi, float* __y_lo) noexcept
{
  const float __k1_hi = _Unit ? 0x1.555556p-3f : -0x1.555556p-2f;
  const float __k1_lo = _Unit ? -0x1.5555fcp-28f : 0x1.5556a8p-27f;
  const float __k2_hi = _Unit ? 0x1.333334p-4f : 0x1.99999ap-3f;
  const float __k2_lo = _Unit ? -0x1.834838p-29f : -0x1.f455e8p-29f;
  const float __k3    = _Unit ? 0x1.6db664p-5f : -0x1.2491dp-3f;
  const float __k4    = _Unit ? 0x1.f3bf64p-6f : 0x1.c51d9ap-4f;

  float __e;

  // u = t^2
  float __u_lo;
  const float __u_hi = ::cuda::__fpmp_two_mult_fma(__t_hi, __t_hi, &__u_lo);
  __u_lo             = ::cuda::__fpmp_fma_rn(::cuda::__fpmp_add_rn(__t_hi, __t_hi), __t_lo, __u_lo);

  // q2 = k2 + u (k3 + u k4), as k2_hi plus a low word
  const float __w     = ::cuda::__fpmp_fma_rn(__k4, __u_hi, __k3);
  const float __q2_lo = ::cuda::__fpmp_fma_rn(__w, __u_hi, __k2_lo);

  // q1 = k1 + u q2
  float __p_lo;
  const float __p_hi  = ::cuda::__fpmp_two_mult_fma(__k2_hi, __u_hi, &__p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__q2_lo, __u_hi, __p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__k2_hi, __u_lo, __p_lo);
  const float __q1_hi = ::cuda::__fpmp_fast_two_sum(__k1_hi, __p_hi, &__e);
  const float __q1_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__k1_lo, __p_lo), __e);

  // z = u q1
  const float __z_hi = ::cuda::__fpmp_two_mult_fma(__q1_hi, __u_hi, &__p_lo);
  __p_lo             = ::cuda::__fpmp_fma_rn(__q1_hi, __u_lo, __p_lo);
  const float __z_lo = ::cuda::__fpmp_fma_rn(__q1_lo, __u_hi, __p_lo);

  // y = t z
  *__y_hi = ::cuda::__fpmp_two_mult_fma(__t_hi, __z_hi, &__p_lo);
  __p_lo  = ::cuda::__fpmp_fma_rn(__t_hi, __z_lo, __p_lo);
  *__y_lo = ::cuda::__fpmp_fma_rn(__t_lo, __z_hi, __p_lo);
}

template <bool _Unit>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_atan_series(const double __t_hi, const double __t_lo, double* __y_hi, double* __y_lo) noexcept
{
  using _Tab = __fpmp2_atan_poly<_Unit>;

  double __u_lo;
  const double __u_hi = ::cuda::__fpmp_two_mult_fma(__t_hi, __t_hi, &__u_lo);
  __u_lo              = ::cuda::__fpmp_fma_rn(::cuda::__fpmp_add_rn(__t_hi, __t_hi), __t_lo, __u_lo);

  double __g_hi, __g_lo, __z_hi, __z_lo;
  ::cuda::__fpmp_poly_head<_Tab, 0>(__u_hi, __u_lo, &__g_hi, &__g_lo);
  ::cuda::__internal_fpmp2_mul_unnormalized(__u_hi, __u_lo, __g_hi, __g_lo, &__z_hi, &__z_lo);
  ::cuda::__internal_fpmp2_mul_unnormalized(__t_hi, __t_lo, __z_hi, __z_lo, __y_hi, __y_lo);
}

/*
 * atan(m / M) for pairs 0 <= m <= M (to within rounding), M normal, folded into `__row` of
 * the table; `__rho` is m / M in one limb. With `_Unit`, (M, m) is a point of the unit circle
 * and the reduced argument is a sine (see above).
 */
template <bool _Unit, typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_atan_kernel(
  const _FpType __m_hi,
  const _FpType __m_lo,
  const _FpType __M_hi,
  const _FpType __M_lo,
  const _FpType __rho,
  const int __row,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __e;

  const int __i     = static_cast<int>(::cuda::__fpmp_fma_rn(_FpType(16), __rho, _FpType(0.25)));
  const _FpType __c = ::cuda::__fpmp_mul_rn(static_cast<_FpType>(__i), _FpType(0.0625));

  // n = m - c M: the high limbs cancel exactly, and the difference is renormalized because
  // its low limb can exceed what is left of the high one
  _FpType __cM_lo;
  const _FpType __cM_hi = ::cuda::__fpmp_two_mult_fma(__c, __M_hi, &__cM_lo);
  __cM_lo               = ::cuda::__fpmp_fma_rn(__c, __M_lo, __cM_lo);
  _FpType __n_lo;
  const _FpType __n_hi =
    ::cuda::__fpmp_two_sum(::cuda::__fpmp_sub_rn(__m_hi, __cM_hi), ::cuda::__fpmp_sub_rn(__m_lo, __cM_lo), &__n_lo);

  _FpType __t_hi;
  _FpType __t_lo;
  if constexpr (_Unit)
  {
    // t = n cos(atan(c))
    const __fpmp2_atan_entry<_FpType> __cos = ::cuda::__fpmp2_atan_table<_FpType>(4, __i);
    __t_hi                                  = ::cuda::__fpmp_two_mult_fma(__n_hi, __cos.__hi, &__t_lo);
    __t_lo                                  = ::cuda::__fpmp_fma_rn(__n_hi, __cos.__lo, __t_lo);
    __t_lo                                  = ::cuda::__fpmp_fma_rn(__n_lo, __cos.__hi, __t_lo);
  }
  else
  {
    // t = n / (M + c m)
    _FpType __cm_lo;
    const _FpType __cm_hi = ::cuda::__fpmp_two_mult_fma(__c, __m_hi, &__cm_lo);
    __cm_lo               = ::cuda::__fpmp_fma_rn(__c, __m_lo, __cm_lo);
    const _FpType __d_hi  = ::cuda::__fpmp_fast_two_sum(__M_hi, __cm_hi, &__e);
    const _FpType __d_lo  = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__M_lo, __cm_lo), __e);
    if constexpr (__fpmp2_is_fp32_v<_FpType>)
    {
      ::cuda::__fpmp2_div(__n_hi, __n_lo, __d_hi, __d_lo, &__t_hi, &__t_lo);
    }
    else
    {
      ::cuda::__fpmp_math_div_refined<true>(__n_hi, __n_lo, __d_hi, __d_lo, &__t_hi, &__t_lo);
    }
  }
  if ((__row & 1) != 0)
  {
    __t_hi = -__t_hi;
    __t_lo = -__t_lo;
  }

  _FpType __y_hi, __y_lo;
  ::cuda::__internal_fpmp2_atan_series<_Unit>(__t_hi, __t_lo, &__y_hi, &__y_lo);

  // table entry + t + y: the entry is zero or exceeds |t|, and |y| < 2^-9 |t|
  const __fpmp2_atan_entry<_FpType> __s = ::cuda::__fpmp2_atan_table<_FpType>(__row, __i);
  _FpType __e2;
  const _FpType __h1 = ::cuda::__fpmp_fast_two_sum(__s.__hi, __t_hi, &__e);
  const _FpType __h2 = ::cuda::__fpmp_fast_two_sum(__h1, __y_hi, &__e2);
  if constexpr (__fpmp2_is_fp32_v<_FpType>)
  {
    const _FpType __l = ::cuda::__fpmp_add_rn(
      ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__e, __e2), __s.__lo), ::cuda::__fpmp_add_rn(__t_lo, __y_lo));
    *__res_hi = ::cuda::__fpmp_fast_two_sum(__h2, __l, __res_lo);
  }
  else
  {
    // e, e2 and the entry's low limb are each up to half an ulp of the result: they are summed
    // by error-free steps, so that rounding happens once, in the low limb of the result,
    // instead of once per term
    _FpType __q1, __q2, __g;
    const _FpType __p1 = ::cuda::__fpmp_two_sum(__e, __e2, &__q1);
    const _FpType __p2 = ::cuda::__fpmp_two_sum(__p1, __s.__lo, &__q2);
    const _FpType __small =
      ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__q1, __q2), ::cuda::__fpmp_add_rn(__t_lo, __y_lo));
    const _FpType __h3 = ::cuda::__fpmp_fast_two_sum(__h2, __p2, &__g);
    *__res_hi          = ::cuda::__fpmp_fast_two_sum(__h3, ::cuda::__fpmp_add_rn(__g, __small), __res_lo);
  }
}

/*
 * The pair s = sqrt((1 - a)(1 + a)) for a pair 0 <= a <= 1, and min(a, s) / max(a, s) in
 * one limb (`__rho`).
 *
 * 1 - a and 1 + a are exact up to the rounding of their low limbs, so the product keeps its
 * relative accuracy as a approaches 1. The root is y ~ sqrt(v) and h ~ 1 / (2 sqrt(v)) in
 * one limb, then the residual v - y^2 (exact in its high limb) times h. In double the
 * product is formed exactly and added to y by a Fast2Sum, and the second-order term of the
 * root is subtracted: the correction can exceed an ulp of y, and rounding it would cost
 * up to 4u^2.
 *
 * float: the host takes y from sqrtf; the device refines its approximate reciprocal square
 * root by one coupled Newton step on y and h, and since that instruction flushes subnormals to
 * zero, a product below 2^-64 is scaled first.
 * double: y is the correctly rounded root on both sides, so that the two give the same bits.
 * v is as small as 2^-1073 for a pair next to 1; below 2^-500 it is scaled, so that the
 * residual of the root is a normal number.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_asin_cofunction(
  const _FpType __a_hi, const _FpType __a_lo, _FpType* __s_hi, _FpType* __s_lo, _FpType* __rho) noexcept
{
  _FpType __e;
  _FpType __om_lo;
  const _FpType __h     = ::cuda::__fpmp_fast_two_sum(_FpType(1), -__a_hi, &__e);
  const _FpType __om_hi = ::cuda::__fpmp_fast_two_sum(__h, ::cuda::__fpmp_sub_rn(__e, __a_lo), &__om_lo);
  const _FpType __op_hi = ::cuda::__fpmp_fast_two_sum(_FpType(1), __a_hi, &__e);
  const _FpType __op_lo = ::cuda::__fpmp_add_rn(__e, __a_lo);

  _FpType __v_lo;
  _FpType __v_hi = ::cuda::__fpmp_two_mult_fma(__om_hi, __op_hi, &__v_lo);
  __v_lo         = ::cuda::__fpmp_fma_rn(__om_hi, __op_lo, __v_lo);
  __v_lo         = ::cuda::__fpmp_fma_rn(__om_lo, __op_hi, __v_lo);

  _FpType __hh;
  if constexpr (__fpmp2_is_fp32_v<_FpType>)
  {
    const bool __tiny  = __v_hi < 0x1p-64f;
    const float __up   = __tiny ? 0x1p64f : 1.0f;
    const float __down = __tiny ? 0x1p-32f : 1.0f;
    __v_hi             = ::cuda::__fpmp_mul_rn(__v_hi, __up);
    __v_lo             = ::cuda::__fpmp_mul_rn(__v_lo, __up);

    // v = 0 only for a = 1
    float __y;
    NV_IF_ELSE_TARGET(
      NV_IS_DEVICE,
      ({
        const float __r0 = (__v_hi > 0.0f) ? ::cuda::__fpmp_rsqrt_rn(__v_hi) : 0.0f;
        const float __y0 = ::cuda::__fpmp_mul_rn(__v_hi, __r0);
        const float __h0 = ::cuda::__fpmp_mul_rn(0.5f, __r0);
        const float __d  = ::cuda::__fpmp_fma_rn(-__y0, __h0, 0.5f);
        __y              = ::cuda::__fpmp_fma_rn(__y0, __d, __y0);
        __hh             = ::cuda::__fpmp_fma_rn(__h0, __d, __h0);
      }),
      ({
        __y  = ::sqrtf(__v_hi);
        __hh = (__v_hi > 0.0f) ? 0.5f / __y : 0.0f;
      }))
    float __resid = ::cuda::__fpmp_fma_rn(-__y, __y, __v_hi);
    __resid       = ::cuda::__fpmp_add_rn(__resid, __v_lo);

    *__s_hi = ::cuda::__fpmp_mul_rn(__y, __down);
    *__s_lo = ::cuda::__fpmp_mul_rn(::cuda::__fpmp_mul_rn_nocontract(__resid, __hh), __down);
  }
  else
  {
    _FpType __down = 1.0;
    if (::cuda::std::bit_cast<uint64_t>(__v_hi) < 0x20B0000000000000ull) // 0 <= v_hi < 2^-500
    {
      __v_hi = ::cuda::__fpmp_mul_rn(__v_hi, 0x1p600);
      __v_lo = ::cuda::__fpmp_mul_rn(__v_lo, 0x1p600);
      __down = 0x1p-300;
    }
    const _FpType __y     = ::cuda::std::sqrt(__v_hi);
    __hh                  = (__v_hi > 0.0) ? ::cuda::__fpmp_rcp_rn(__y + __y) : 0.0;
    const _FpType __resid = ::cuda::__fpmp_add_rn(::cuda::__fpmp_fma_rn(-__y, __y, __v_hi), __v_lo);

    // the correction resid h as an exact product, added to y by a Fast2Sum
    _FpType __p_lo, __g;
    const _FpType __p_hi = ::cuda::__fpmp_two_mult_fma(__resid, __hh, &__p_lo);
    *__s_hi              = ::cuda::__fpmp_fast_two_sum(__y, __p_hi, &__g);
    *__s_lo              = ::cuda::__fpmp_add_rn(
      __g, ::cuda::__fpmp_fma_rn(-::cuda::__fpmp_mul_rn_nocontract(__p_hi, __hh), __p_hi, __p_lo));
    *__s_hi = ::cuda::__fpmp_mul_rn(*__s_hi, __down);
    *__s_lo = ::cuda::__fpmp_mul_rn(*__s_lo, __down);
  }

  // a > s: s / a, the only case the scaling above can apply to; else a / s, with 1 / s = 2 h
  *__rho = (__a_hi > *__s_hi) ? ::cuda::__fpmp_mul_rn(*__s_hi, ::cuda::__fpmp_rcp_rn(__a_hi))
                              : ::cuda::__fpmp_mul_rn(__a_hi, ::cuda::__fpmp_add_rn(__hh, __hh));
}

/*
 * ====================================================================
 * fpmp2_accuracy::high kernels for asin, acos, atan and atan2 (fp32mp2)
 * ====================================================================
 *
 * The high level evaluates polynomials in fp32mp2 arithmetic instead of
 * the table: 2 to 3.4 u^2 at most where the table-driven kernel reaches
 * 4 to 7, for two to three times the instructions.  The asin/acos kernels
 * run in pure compensated Horner (M = 0): on their ranges even the
 * highest coefficients carry float-rounding noise above the fp32mp2 ulp
 * when stored as `float`.  The atan kernel's argument is folded once by
 * its callers (see kernel 1), which shrinks its polynomial to 13
 * coefficients with the highest in plain float.
 *
 *   atan(x):   |x| <= sqrt(1/3)          -> kernel 1 on |x|
 *              sqrt(1/3) < |x| < sqrt(3) -> pi/4 + kernel 1 on (|x|-1)/(|x|+1)
 *              |x| >= sqrt(3)            -> pi/2 - kernel 1 on 1/|x|
 *              one refined division in every case, selected branch-free.
 *
 *   atan2(y,x):  one refined division of min/max, or of (|y|-|x|)/(|y|+|x|)
 *              when the ratio exceeds sqrt(1/3), then kernel 1 and the
 *              pi/4, pi/2 and pi anchors.
 *
 *   asin(x):   |x| < 0.575 -> polynomial in x^2, 13 coefficients;
 *                            asin(x) = x + x*(x^2*P(x^2))
 *              |x| >= 0.575 -> y = (1-|x|)/2;
 *                            asin(|x|) = pi/2 - 2*sqrty*(1 + y*P(y))
 *                            sign restored at the end.
 *
 *   acos(x):   |x| < 0.575 -> reuse asin polynomial,
 *                            acos(x) = pi/2 - asin(x)
 *              |x| >= 0.575 -> dedicated polynomial in y = 1 - |x|,
 *                            acos(|x|) = sqrt(2y)*(1 + y*P(y));
 *                            x < 0  -> acos(x) = pi - acos(|x|).
 *
 * These kernels see the arguments the shared entry code leaves them: a
 * finite, in-domain |x| (atan: at most 2^60), or for atan2 a pair of
 * magnitudes already scaled so that the larger lies in [1, 2^64).
 * ====================================================================
 */

/* ---- (kernel 1) atan on |t| <= sqrt(1/3):  atan(t) = t + t * v * P(v), v = t^2 ----
 *
 * P is a 13-coefficient near-minimax fit of (atan(sqrt v)/sqrt v - 1)/v on
 * [0, 1/3] (Chebyshev nodes, error 2^-54.9); the highest coefficient is a
 * plain float.  The callers bring their argument into this range with one
 * fold and a single refined division:
 *     sqrt(1/3) < a < sqrt(3):  atan(a) = pi/4 + atan((a - 1) / (a + 1)),
 *                               |(a - 1)/(a + 1)| <= 2 - sqrt(3) = 0.268
 *     a >= sqrt(3):             atan(a) = pi/2 - atan(1 / a)
 * (atan2 folds the ratio |y|/|x| the same way, directly from y and x.)
 * Only the small correction w = atan(t) - t is returned; the callers
 * compose base + t + w with the helper below.
 * _FpType is unused -- the kernel is fp32mp2-only -- but keeping it a
 * template spares every translation unit that never calls it an
 * unused-function warning. */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_atan_kernel(const fp32mp2_low& __t, fp32mp2_low* __result) noexcept
{
  using __ffloat = fp32mp2_low;

  constexpr __ffloat __atan_c[13] = {
    __ffloat(-3.33333333333333204e-01), /* c0  */
    __ffloat(+1.99999999999893707e-01), /* c1  */
    __ffloat(-1.42857142839203616e-01), /* c2  */
    __ffloat(+1.11111109916979270e-01), /* c3  */
    __ffloat(-9.09090494297958851e-02), /* c4  */
    __ffloat(+7.69222148497070296e-02), /* c5  */
    __ffloat(-6.66550850221702129e-02), /* c6  */
    __ffloat(+5.87182313264359781e-02), /* c7  */
    __ffloat(-5.19665181466080761e-02), /* c8  */
    __ffloat(+4.46653875216280818e-02), /* c9  */
    __ffloat(-3.42420037510217240e-02), /* c10 */
    __ffloat(+1.97768457382240768e-02), /* c11 */
    /* high-order M = 1 entry: .lo() == 0 by construction */
    __ffloat(-6.07076482944944856e-03f), /* c12 */
  };

  const __ffloat __v = __t * __t;
  const __ffloat __p = ::cuda::__fpmp_poly_eval<__fpmp_poly_method::horner_mixed_fast, 1>(__v, __atan_c);
  *__result          = __t * (__v * __p); /* w = atan(t) - t, at most 0.1 |t| */
}

/* ---- composition  r = base + s * (t + w)  for atan, atan2 and asin ----
 * base is a float pair (0, pi/4, pi/2, 3pi/4 or pi), t a possibly
 * unnormalized pair with |t| < base unless base = 0, and w a pair with
 * |w| < |t| (atan: the reduced argument and the kernel's correction
 * atan(t) - t; asin: 2 sqrt(y) and 2 sqrt(y) y P(y)); s = -1 negates both.  Every high-word sum is
 * exact (Fast2Sum applies: |t| < base unless base = 0, |w| < |t|) and the
 * low words are accumulated with error-free sums and folded back into the
 * high word, so the result rounds once at half an ulp of its own low word
 * (~0.5 u^2); summing the low words in plain float cost up to 4 u^2 just
 * above the fold point, where the result is only twice the reduced
 * argument. */
template <typename _FpType>
_CCCL_FPMP_CORE_API fp32mp2_low __internal_fpmp2_high_compose_base_tw(
  const float __b_hi, const float __b_lo, const fp32mp2_low& __t, const fp32mp2_low& __w, const bool __negate) noexcept
{
  using __ffloat   = fp32mp2_low;
  const float __th = __negate ? -__t.hi() : __t.hi();
  const float __tl = __negate ? -__t.lo() : __t.lo();
  const float __wh = __negate ? -__w.hi() : __w.hi();
  const float __wl = __negate ? -__w.lo() : __w.lo();
  float __e1, __e2, __e3, __f1, __f2, __f3;
  const float __s1 = ::cuda::__fpmp_fast_two_sum(__b_hi, __th, &__e1);
  const float __s2 = ::cuda::__fpmp_fast_two_sum(__s1, __wh, &__e2);
  /* exact sum of the three half-ulp-sized low words, folded back into the
   * high word before anything rounds: left as a float it reached three
   * half-ulps and its single rounding cost up to 3 u^2 */
  float __p        = ::cuda::__fpmp_two_sum(__e1, __tl, &__f1);
  __p              = ::cuda::__fpmp_two_sum(__p, __e2, &__f2);
  __p              = ::cuda::__fpmp_two_sum(__p, __b_lo, &__f3);
  const float __s3 = ::cuda::__fpmp_fast_two_sum(__s2, __p, &__e3);
  const float __lo = __e3 + (__wl + ((__f1 + __f2) + __f3));
  float __r_lo;
  const float __r_hi = ::cuda::__fpmp_fast_two_sum(__s3, __lo, &__r_lo);
  return __ffloat(__r_hi, __r_lo);
}

/* ---- (kernel 2) asin polynomial P(y); used by both asin & acos ---- */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_asin_poly(const fpmp2<_FpType>& __y, fpmp2<_FpType>* __result) noexcept
{
  using __ffloat = fp32mp2_low;

  __ffloat __y_fast(__y.hi(), __y.lo());

  /* 13-coefficient minimax; ascending degree.
   * Polynomial P(y) such that asin(z)/z - 1 ~= z^2*P(z^2) for small z,
   * and pi/2 - asin(|x|) = 2*sqrty*(1 + y*P(y)) for y = (1-|x|)/2. */
  constexpr __ffloat __asin_c[13] = {
    __ffloat(1.666666666667375e-01), /* c0  */
    __ffloat(7.499999998342270e-02), /* c1  */
    __ffloat(4.464285849810986e-02), /* c2  */
    __ffloat(3.038188875134962e-02), /* c3  */
    __ffloat(2.237350511593569e-02), /* c4  */
    __ffloat(1.733194598980628e-02), /* c5  */
    __ffloat(1.418108777515123e-02), /* c6  */
    __ffloat(1.000422754245580e-02), /* c7  */
    __ffloat(1.745227928732326e-02), /* c8  */
    __ffloat(-1.787828218369301e-02), /* c9  */
    __ffloat(6.686894879337643e-02), /* c10 */
    __ffloat(-7.620591484676952e-02), /* c11 */
    __ffloat(6.259798167646803e-02), /* c12 */
  };

  __ffloat __q = ::cuda::__fpmp_poly_eval<__fpmp_poly_method::horner_comp>(__y_fast, __asin_c);
  fpmp2<_FpType> __res(__q.hi(), __q.lo());
  *__result = __res;
}

/* ---- (kernel 3) acos large-branch polynomial P(y); used by acos only ----
 *
 * Companion to `__internal_fpmp2_high_asin_poly` for the |x| >= 0.575 branch
 * of acos.  Evaluates the 13-coefficient minimax
 * P(y) such that, for y = 1 - |x|, acos(|x|) = sqrt(2y)*(1 + y*P(y)).
 * Same fp32mp2_low internal evaluation as the asin kernel -- no
 * per-op renormalisation, single conversion in/out around the call. */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_acos_poly(const fpmp2<_FpType>& __y, fpmp2<_FpType>* __result) noexcept
{
  using __ffloat = fp32mp2_low;

  __ffloat __y_fast(__y.hi(), __y.lo());

  constexpr __ffloat __acos_c[13] = {
    __ffloat(8.3333333333333329e-02), /* c0  */
    __ffloat(1.8749999999999475e-02), /* c1  */
    __ffloat(5.5803571429249681e-03), /* c2  */
    __ffloat(1.8988715243469585e-03), /* c3  */
    __ffloat(6.9913006155254860e-04), /* c4  */
    __ffloat(2.7113554445344455e-04), /* c5  */
    __ffloat(1.0911426300865435e-04), /* c6  */
    __ffloat(4.5031965455307141e-05), /* c7  */
    __ffloat(1.9480663162164715e-05), /* c8  */
    __ffloat(6.9283438595562408e-06), /* c9  */
    __ffloat(6.1185294127269731e-06), /* c10 */
    __ffloat(-1.5951212865388395e-06), /* c11 */
    __ffloat(2.7519189493111718e-06), /* c12 */
  };

  __ffloat __q = ::cuda::__fpmp_poly_eval<__fpmp_poly_method::horner_comp>(__y_fast, __acos_c);
  fpmp2<_FpType> __res(__q.hi(), __q.lo());
  *__result = __res;
}

/* ---- sqrt(v) for the asin/acos large branches, v = (1 - |x|)/2 or 2 (1 - |x|) ----
 * The pair square root loses its low word below about 2^-100 and, on the
 * device, returns NaN for a subnormal argument; v gets there for a pair
 * (1, -tiny).  Below 2^-64 the argument is scaled by 2^64 and the root by
 * 2^-32, both exact; elsewhere the factors are 1 and the result is the
 * root's own. */
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_asin_sqrt(const _FpType __v_hi, const _FpType __v_lo, _FpType* __s_hi, _FpType* __s_lo) noexcept
{
  const bool __tiny  = __v_hi < 0x1p-64f;
  const float __up   = __tiny ? 0x1p64f : 1.0f;
  const float __down = __tiny ? 0x1p-32f : 1.0f;
  float __r_hi, __r_lo;
  ::cuda::__fpmp2_sqrt(::cuda::__fpmp_mul_rn(__v_hi, __up), ::cuda::__fpmp_mul_rn(__v_lo, __up), &__r_hi, &__r_lo);
  *__s_hi = ::cuda::__fpmp_mul_rn(__r_hi, __down);
  *__s_lo = ::cuda::__fpmp_mul_rn(__r_lo, __down);
}

/* ---- atan(a) for a pair 0 <= a <= 2^60 ---- */
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_atan_abs(const _FpType __ah, const _FpType __al, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  using __ffloat = fp32mp2_low;

  /* Three ranges, one refined division (exact-remainder variant) in all of
   * them so the warp never diverges; see kernel 1 for the identities.
   * |x| - 1 is exact for |x| in [1/2, 2] (Sterbenz), |x| + 1 is an exact
   * pair.  The entry code answers |x| > 2^60, where the correction
   * atan(1/|x|) is below 2^-60 of the result, and with it |x| = inf. */
  constexpr float __sqrt13(0x1.279a74p-1f); /* sqrt(1/3) */
  constexpr float __sqrt3(0x1.bb67aep+0f);
  constexpr float __pio4_hi(0x1.921fb6p-1f);
  constexpr float __pio4_lo(-0x1.777a5cp-26f);
  const bool __fold = (__ah > __sqrt13) && (__ah < __sqrt3);
  const bool __inv  = __ah >= __sqrt3;

  float __nl, __de;
  const float __nh = ::cuda::__fpmp_fast_two_sum(::cuda::__fpmp_sub_rn(__ah, 1.0f), __al, &__nl);
  const float __dh = ::cuda::__fpmp_two_sum(__ah, 1.0f, &__de);
  const float __dl = __de + __al;

  const float __num_hi = __inv ? 1.0f : (__fold ? __nh : __ah);
  const float __num_lo = __inv ? 0.0f : (__fold ? __nl : __al);
  const float __den_hi = __inv ? __ah : (__fold ? __dh : 1.0f);
  const float __den_lo = __inv ? __al : (__fold ? __dl : 0.0f);
  float __q_hi, __q_lo;
  ::cuda::__fpmp_math_div_refined<true>(__num_hi, __num_lo, __den_hi, __den_lo, &__q_hi, &__q_lo);
  const __ffloat __t = (__fold || __inv) ? __ffloat(__q_hi, __q_lo) : __ffloat(__ah, __al);

  __ffloat __w;
  ::cuda::__internal_fpmp2_high_atan_kernel<float>(__t, &__w);

  /* r = base + (t + w), or pi/2 - (t + w) for the reciprocal range */
  const float __b_hi = __inv ? __pio4_hi * 2.0f : (__fold ? __pio4_hi : 0.0f);
  const float __b_lo = __inv ? __pio4_lo * 2.0f : (__fold ? __pio4_lo : 0.0f);
  const __ffloat __r = ::cuda::__internal_fpmp2_high_compose_base_tw<float>(__b_hi, __b_lo, __t, __w, __inv);

  *__res_hi = __r.hi();
  *__res_lo = __r.lo();
}

/* ---- atan2(|y|, |x|) reflected for x < 0: the angle in [0, pi] of the point (+-|x|, |y|) ----
 * for finite magnitudes, not both zero, the larger in [1, 2^64). */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_atan2_abs(
  const _FpType __ay_hi,
  const _FpType __ay_lo,
  const _FpType __ax_hi,
  const _FpType __ax_lo,
  const bool __x_is_neg,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  using __ffloat = fp32mp2_low;
  const __ffloat __ay(__ay_hi, __ay_lo);
  const __ffloat __ax(__ax_hi, __ax_lo);

  /* One refined division of either min/max or, when the ratio exceeds
   * sqrt(1/3), of (|y| - |x|) / (|y| + |x|), whose magnitude is at most
   * 2 - sqrt(3):
   *     atan2(|y|, |x|) = pi/4 + atan((|y| - |x|) / (|y| + |x|))
   * holds on both sides of the diagonal.  Kernel 1 then sees |t| <=
   * sqrt(1/3).  The scaling of the entry code keeps |y| + |x| finite and
   * the approximate reciprocal in range. */
  constexpr float __sqrt13(0x1.279a74p-1f);
  constexpr float __pio4_hi(0x1.921fb6p-1f);
  constexpr float __pio4_lo(-0x1.777a5cp-26f);
  const bool __y_gt_x  = __ay.hi() > __ax.hi();
  const __ffloat __big = __y_gt_x ? __ay : __ax;
  const __ffloat __sml = __y_gt_x ? __ax : __ay;
  const bool __fold    = __sml.hi() > __big.hi() * __sqrt13;
  float __e1, __e2;
  const float __dh = ::cuda::__fpmp_two_sum(__ay.hi(), -__ax.hi(), &__e1);
  const float __dl = __e1 + (__ay.lo() - __ax.lo());
  const float __sh = ::cuda::__fpmp_two_sum(__ay.hi(), __ax.hi(), &__e2);
  const float __sl = __e2 + (__ay.lo() + __ax.lo());
  float __t_hi, __t_lo;
  ::cuda::__fpmp_math_div_refined<true>(
    __fold ? __dh : __sml.hi(),
    __fold ? __dl : __sml.lo(),
    __fold ? __sh : __big.hi(),
    __fold ? __sl : __big.lo(),
    &__t_hi,
    &__t_lo);
  const __ffloat __t(__t_hi, __t_lo);
  __ffloat __w;
  ::cuda::__internal_fpmp2_high_atan_kernel<float>(__t, &__w);

  /* First octant: atan2(|y|, |x|) = pi/4 + (t + w) folded, pi/2 - (t + w)
   * for |y| > |x|, else t + w; x < 0 mirrors it to pi - that, i.e. the
   * base becomes 3pi/4, pi/2 or pi and the sign of (t + w) flips. */
  constexpr float __pi3o4_hi(0x1.2d97c80000000p+1f);
  constexpr float __pi3o4_lo(-0x1.99bc5c0000000p-28f);
  const bool __neg_w = (!__fold && __y_gt_x) != __x_is_neg;
  float __b_hi, __b_lo;
  if (__fold)
  {
    __b_hi = __x_is_neg ? __pi3o4_hi : __pio4_hi;
    __b_lo = __x_is_neg ? __pi3o4_lo : __pio4_lo;
  }
  else if (__y_gt_x)
  {
    __b_hi = __pio4_hi * 2.0f;
    __b_lo = __pio4_lo * 2.0f;
  }
  else
  {
    __b_hi = __x_is_neg ? __pio4_hi * 4.0f : 0.0f;
    __b_lo = __x_is_neg ? __pio4_lo * 4.0f : 0.0f;
  }
  const __ffloat __r = ::cuda::__internal_fpmp2_high_compose_base_tw<float>(__b_hi, __b_lo, __t, __w, __neg_w);

  *__res_hi = __r.hi();
  *__res_lo = __r.lo();
}

/* ---- asin(a) for a pair 0 <= a <= 1 ---- */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_asin_abs(
  const _FpType __a_hi, const _FpType __a_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  using __ffloat = fpmp2<float>;
  const __ffloat __absx(__a_hi, __a_lo);

  /* Crossover at |x| ~= 0.575 (threshold is
   * the boundary above which the small-branch polynomial loses
   * conditioning and the large-branch sqrt reconstruction wins). */
  constexpr float __branch = float(0.575f);

  __ffloat __r;
  if (__absx.hi() < __branch)
  {
    /* Small branch: asin(|x|) = |x| + |x|*(|x|^2*P(|x|^2)) */
    __ffloat __a2 = __absx * __absx;
    __ffloat __p;
    ::cuda::__internal_fpmp2_high_asin_poly<float>(__a2, &__p);
    __r = renormalize(__absx + __absx * (__a2 * __p));
  }
  else
  {
    /* Large branch: y = (1 - |x|)/2,
     *   asin(|x|) = pi/2 - 2*sqrty*(1 + y*P(y)) */
    __ffloat __y = 0.5f - __absx * 0.5f;
    float __sy_hi, __sy_lo;
    ::cuda::__internal_fpmp2_high_asin_sqrt<float>(__y.hi(), __y.lo(), &__sy_hi, &__sy_lo);
    __ffloat __sy(__sy_hi, __sy_lo);

    __ffloat __p;
    ::cuda::__internal_fpmp2_high_asin_poly<float>(__y, &__p);

    /* 2 sqrt(y) (1 + y P) = 2 sqrt(y) + 2 sqrt(y) (y P): the second term is
     * at most 8 % of the first, so its own roundings are immaterial, and
     * pi/2 - (first + second) is composed with exact low words (the
     * cancellation just above the branch point amplifies every rounding
     * here by 1.5x; the products as float-float operations and plain
     * low-word sums cost ~1 u^2 each, i.e. 44-45 bits). */
    const __ffloat __c = __sy * (__y * __p);
    constexpr float __pio2_hi(0x1.921fb6p+0f);
    constexpr float __pio2_lo(-0x1.777a5cp-25f);
    const fp32mp2_low __r_low = ::cuda::__internal_fpmp2_high_compose_base_tw<float>(
      __pio2_hi,
      __pio2_lo,
      fp32mp2_low(__sy_hi + __sy_hi, __sy_lo + __sy_lo),
      fp32mp2_low(__c.hi() + __c.hi(), __c.lo() + __c.lo()),
      true);
    __r = __ffloat(__r_low.hi(), __r_low.lo());
  }

  *__res_hi = __r.hi();
  *__res_lo = __r.lo();
}

/* ---- acos(+-a) for a pair 0 <= a <= 1 ---- */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_acos_abs(
  const _FpType __a_hi, const _FpType __a_lo, const bool __is_neg, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  using __ffloat = fpmp2<float>;
  const __ffloat __absx(__a_hi, __a_lo);

  constexpr float __branch = float(0.575f);
  constexpr __ffloat __PI(3.141592653589793);
  constexpr __ffloat __PIO2(1.5707963267948966);

  __ffloat __r;
  if (__absx.hi() < __branch)
  {
    /* Small branch: reuse asin polynomial.
     *   acos(x) = pi/2 - asin(x)   (sign of x already in asin) */
    __ffloat __a2 = __absx * __absx;
    __ffloat __p;
    ::cuda::__internal_fpmp2_high_asin_poly<float>(__a2, &__p);
    __ffloat __asin_abs = renormalize(__absx + __absx * (__a2 * __p));
    __r                 = __is_neg ? renormalize(__PIO2 + __asin_abs) : renormalize(__PIO2 - __asin_abs);
  }
  else
  {
    /* Large branch:
     *   y = 1 - |x|;   acos(|x|) = sqrt(2y)*(1 + y*P(y))
     *   x < 0  ->  acos(x) = pi - acos(|x|)
     * Polynomial P(y) is evaluated by `__internal_fpmp2_high_acos_poly`
     * (analogous to `__internal_fpmp2_high_asin_poly` used by the small
     *  branch and by asin). */
    __ffloat __y     = 1.0f - __absx;
    __ffloat __two_y = __y * 2.0f;
    float __s_hi, __s_lo;
    ::cuda::__internal_fpmp2_high_asin_sqrt<float>(__two_y.hi(), __two_y.lo(), &__s_hi, &__s_lo);
    __ffloat __s(__s_hi, __s_lo);

    __ffloat __p;
    ::cuda::__internal_fpmp2_high_acos_poly<float>(__y, &__p);
    /* s (1 + y P) = s + s (y P), the second term at most 4 % of the first: one Fast2Sum. */
    const __ffloat __c = __s * (__y * __p);
    float __al;
    const float __ah    = ::cuda::__fpmp_fast_two_sum(__s_hi, __c.hi(), &__al);
    __ffloat __acos_abs = renormalize(__ffloat(__ah, __al + (__s_lo + __c.lo())));
    __r                 = __is_neg ? renormalize(__PI - __acos_abs) : __acos_abs;
  }

  *__res_hi = __r.hi();
  *__res_lo = __r.lo();
}

/*
 * ====================================================================
 * sincos(x, &s, &c) - sine and cosine of the same argument
 * ====================================================================
 */

/*
 * --------------------------------------------------------------------
 * Sine and cosine sincos(x, &s, &c) - dedicated implementation
 * --------------------------------------------------------------------
 * sincos: compute sin(x) and cos(x) simultaneously.
 * Shared argument reduction, separate sin/cos kernels on |r| <= 0.91 (fp64mp2: pi/4;
 * fpmp2_accuracy::high: the Taylor kernel), quadrant-based swap and
 * sign adjustment. `__high` is a constant at every call.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincos_core(
  const _FpType __x_hi,
  const _FpType __x_lo,
  _FpType* __sin_hi,
  _FpType* __sin_lo,
  _FpType* __cos_hi,
  _FpType* __cos_lo,
  const bool __high) noexcept
{
  int __quadrant;
  _FpType __r_hi, __r_lo;
  ::cuda::__internal_fpmp2_trig_reduction(__x_hi, __x_lo, &__quadrant, &__r_hi, &__r_lo, __high);

  _FpType __s_hi, __s_lo, __c_hi, __c_lo;
  if (__high)
  {
    ::cuda::__internal_fpmp2_sincos_kernel(__r_hi, __r_lo, &__s_hi, &__s_lo, &__c_hi, &__c_lo);
  }
  else
  {
    ::cuda::__internal_fpmp2_sin_kernel(__r_hi, __r_lo, &__s_hi, &__s_lo);
    ::cuda::__internal_fpmp2_cos_kernel(__r_hi, __r_lo, &__c_hi, &__c_lo);
  }

  const int __q = __quadrant & 3;

  if (__q & 1)
  {
    _FpType __t;
    __t    = __s_hi;
    __s_hi = __c_hi;
    __c_hi = __t;
    __t    = __s_lo;
    __s_lo = __c_lo;
    __c_lo = __t;
  }
  if (__q == 1 || __q == 2)
  {
    __c_hi = -__c_hi;
    __c_lo = -__c_lo;
  }
  if (__q == 2 || __q == 3)
  {
    __s_hi = -__s_hi;
    __s_lo = -__s_lo;
  }

  // sin(-0) is -0; the kernels' x + x z is +0 there. Both limbs are tested: a low-accuracy
  // difference can carry a zero high limb over a nonzero low one.
  *__sin_hi = (__x_hi == _FpType(0) && __x_lo == _FpType(0)) ? __x_hi : __s_hi;
  *__sin_lo = __s_lo;
  *__cos_hi = __c_hi;
  *__cos_lo = __c_lo;
}

/* fpmp2_accuracy::low and mid */
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincos(
  const float __x_hi, const float __x_lo, float* __sin_hi, float* __sin_lo, float* __cos_hi, float* __cos_lo) noexcept
{
  ::cuda::__internal_fpmp2_sincos_core(__x_hi, __x_lo, __sin_hi, __sin_lo, __cos_hi, __cos_lo, false);
}

/* fpmp2_accuracy::high: the Taylor kernel and the reduction it was measured with */
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_sincos(
  const float __x_hi, const float __x_lo, float* __sin_hi, float* __sin_lo, float* __cos_hi, float* __cos_lo) noexcept
{
  ::cuda::__internal_fpmp2_sincos_core(__x_hi, __x_lo, __sin_hi, __sin_lo, __cos_hi, __cos_lo, true);
}

_CCCL_FPMP_CORE_API void __internal_fpmp2_sincos(
  const double __x_hi,
  const double __x_lo,
  double* __sin_hi,
  double* __sin_lo,
  double* __cos_hi,
  double* __cos_lo) noexcept
{
  ::cuda::__internal_fpmp2_sincos_core(__x_hi, __x_lo, __sin_hi, __sin_lo, __cos_hi, __cos_lo, false);
}

/* fp64mp2 has one sincos for every level */
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_sincos(
  const double __x_hi,
  const double __x_lo,
  double* __sin_hi,
  double* __sin_lo,
  double* __cos_hi,
  double* __cos_lo) noexcept
{
  ::cuda::__internal_fpmp2_sincos(__x_hi, __x_lo, __sin_hi, __sin_lo, __cos_hi, __cos_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A_2OUT(sincos)
_CCCL_FPMP_MATH_DISPATCH_1A_2OUT(high_sincos)

/*
 * ====================================================================
 * sin(x) - sine
 * ====================================================================
 */

/*
 * --------------------------------------------------------------------
 * Sine sin(x) - dedicated implementation
 * --------------------------------------------------------------------
 * sin: the reduction of sincos, then one kernel. sin(x) is +-sin(r) in an even
 * quadrant and +-cos(r) in an odd one, so the quadrant's parity selects the coefficients of a
 * single polynomial. The result is the sine sincos returns.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_sin_core(const _FpType __x_hi, const _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  int __quadrant;
  _FpType __r_hi, __r_lo;
  ::cuda::__internal_fpmp2_trig_reduction(__x_hi, __x_lo, &__quadrant, &__r_hi, &__r_lo, false);

  _FpType __s_hi, __s_lo;
  ::cuda::__internal_fpmp2_sin_or_cos_kernel((__quadrant & 1) != 0, __r_hi, __r_lo, &__s_hi, &__s_lo);

  const bool __negate = (__quadrant & 2) != 0;
  __s_hi              = __negate ? -__s_hi : __s_hi;
  __s_lo              = __negate ? -__s_lo : __s_lo;

  // sin(-0) is -0; the kernel's x + x z is +0 there.
  *__res_hi = (__x_hi == _FpType(0) && __x_lo == _FpType(0)) ? __x_hi : __s_hi;
  *__res_lo = __s_lo;
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_sin(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_sin_core(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fpmp2_accuracy::high: the sine of the high sincos (the Taylor kernel evaluates both) */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_sin(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  float __c_hi, __c_lo;
  ::cuda::__internal_fpmp2_high_sincos(__x_hi, __x_lo, __res_hi, __res_lo, &__c_hi, &__c_lo);
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_sin(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_sin_core(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fp64mp2 has one sin for every level */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_sin(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_sin(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A(sin)
_CCCL_FPMP_MATH_DISPATCH_1A(high_sin)

/*
 * ====================================================================
 * cos(x) - cosine
 * ====================================================================
 */

/*
 * --------------------------------------------------------------------
 * Cosine cos(x) - dedicated implementation
 * --------------------------------------------------------------------
 * cos: the reduction of sincos, then one kernel. cos(x) is +-cos(r) in an even
 * quadrant and +-sin(r) in an odd one, so the quadrant's parity selects the coefficients of a
 * single polynomial. The result is the cosine sincos returns.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_cos_core(const _FpType __x_hi, const _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  int __quadrant;
  _FpType __r_hi, __r_lo;
  ::cuda::__internal_fpmp2_trig_reduction(__x_hi, __x_lo, &__quadrant, &__r_hi, &__r_lo, false);

  _FpType __c_hi, __c_lo;
  ::cuda::__internal_fpmp2_sin_or_cos_kernel((__quadrant & 1) == 0, __r_hi, __r_lo, &__c_hi, &__c_lo);

  /* Negate in quadrants 1 and 2 (mod 4). */
  const bool __negate = ((__quadrant + 1) & 2) != 0;
  *__res_hi           = __negate ? -__c_hi : __c_hi;
  *__res_lo           = __negate ? -__c_lo : __c_lo;
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_cos(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_cos_core(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fpmp2_accuracy::high: the cosine of the high sincos (the Taylor kernel evaluates both) */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_cos(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  float __s_hi, __s_lo;
  ::cuda::__internal_fpmp2_high_sincos(__x_hi, __x_lo, &__s_hi, &__s_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_cos(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_cos_core(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fp64mp2 has one cos for every level */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_cos(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_cos(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A(cos)
_CCCL_FPMP_MATH_DISPATCH_1A(high_cos)

/*
 * ====================================================================
 * tan(x) - tangent
 * ====================================================================
 */

/*
 * --------------------------------------------------------------------
 * Tangent tan(x) - dedicated implementation
 * --------------------------------------------------------------------
 * Algorithm:
 *   1. Reduce x to r, |r| <= 0.908 (fp64mp2: pi/4), via the shared
 *      __internal_fpmp2_trig_reduction; this also returns the quadrant
 *      index q (modulo 4).
 *   2. Evaluate sin(r) and cos(r) on the reduced interval via the
 *      shared __internal_fpmp2_sin_kernel / __internal_fpmp2_cos_kernel
 *      (fpmp2_accuracy::high: __internal_fpmp2_sincos_kernel).
 *   3. tan has period pi, so only the LSB of q matters:
 *        q even  ->  tan(x) =  sin(r) / cos(r)
 *        q odd   ->  tan(x) = -cos(r) / sin(r)        (= -cot(r))
 *      The full quadrant-mod-4 sign dance used by sincos is unnecessary
 *      here because tan(x + pi) = tan(x) absorbs the q == 2,3 sign
 *      flips that sincos performs on its sin/cos outputs.
 *
 * One shared reduction + one sin kernel + one cos kernel + one pair division.  Reusing the
 * sin/cos kernels inherits their accuracy without having to fit a separate tan polynomial.
 *
 * Singularities at x === pi/2 (mod pi) produce +-inf through the q-odd
 * branch when sin(r) underflows to zero (matches the IEEE
 * convention; signed-infinity direction follows the rounded reduced
 * argument).  Inf / NaN inputs propagate to NaN through the reduction.
 * `__high` is a constant at every call.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_tan_core(
  const _FpType __x_hi, const _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo, const bool __high) noexcept
{
  int __quadrant;
  _FpType __r_hi, __r_lo;
  ::cuda::__internal_fpmp2_trig_reduction(__x_hi, __x_lo, &__quadrant, &__r_hi, &__r_lo, __high);

  _FpType __s_hi, __s_lo, __c_hi, __c_lo;
  if (__high)
  {
    ::cuda::__internal_fpmp2_sincos_kernel(__r_hi, __r_lo, &__s_hi, &__s_lo, &__c_hi, &__c_lo);
  }
  else
  {
    ::cuda::__internal_fpmp2_sin_kernel(__r_hi, __r_lo, &__s_hi, &__s_lo);
    ::cuda::__internal_fpmp2_cos_kernel(__r_hi, __r_lo, &__c_hi, &__c_lo);
  }

  using __mp2_t = fpmp2<_FpType>;
  __mp2_t __s(__s_hi, __s_lo);
  __mp2_t __c(__c_hi, __c_lo);

  // sin(r) / cos(r), or -cos(r) / sin(r) in an odd quadrant: one division of the selected operands
  const bool __odd       = (__quadrant & 1) != 0;
  const __mp2_t __result = (__odd ? -__c : __s) / (__odd ? __s : __c);

  // tan(-0) is -0; the quotient of the kernels is +0 there.
  *__res_hi = (__x_hi == _FpType(0) && __x_lo == _FpType(0)) ? __x_hi : __result.hi();
  *__res_lo = __result.lo();
}

/* fpmp2_accuracy::low and mid */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_tan(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_tan_core(__x_hi, __x_lo, __res_hi, __res_lo, false);
}

/* fpmp2_accuracy::high: the Taylor kernel and the reduction it was measured with */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_tan(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_tan_core(__x_hi, __x_lo, __res_hi, __res_lo, true);
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_tan(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_tan_core(__x_hi, __x_lo, __res_hi, __res_lo, false);
}

/* fp64mp2 has one tan for every level */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_tan(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_tan(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A(tan)
_CCCL_FPMP_MATH_DISPATCH_1A(high_tan)

/*
 * ====================================================================
 * atan(x) - arc tangent
 * ====================================================================
 */

/*
 * --------------------------------------------------------------------
 * Arc tangent atan(x)
 * --------------------------------------------------------------------
 * atan(|x|) is the angle of (1, |x|), or of (|x|, 1) taken from pi/2 for |x| > 1, through
 * the shared kernel; with `_High` (fp32mp2 only), the polynomial kernel of fpmp2_accuracy::high
 * on |x|. Beyond 2^60 (fp64mp2: 2^120), and for an infinite x, the result is +-pi/2 to the last
 * bit; a NaN gives NaN in both limbs. The sign is applied last, so atan(-0) = -0. The entry
 * code is the same at every accuracy level.
 * --------------------------------------------------------------------
 */
template <bool _High, typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_atan_core(const _FpType __x_hi, const _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  using _Cp   = __fpmp2_invtrig_consts<_FpType>;
  using _Uint = typename _Cp::__uint;

  const _Uint __x_bits = ::cuda::std::bit_cast<_Uint>(__x_hi);
  const _Uint __a_bits = __x_bits & _Cp::__abs_mask;
  const bool __neg     = (__x_bits & _Cp::__sign_bit) != 0u;
  const _FpType __a_hi = ::cuda::std::bit_cast<_FpType>(__a_bits);
  const _FpType __a_lo = __neg ? -__x_lo : __x_lo;

  _FpType __r_hi;
  _FpType __r_lo;
  if (__a_bits > _Cp::__atan_max_bits)
  {
    if (__a_bits > _Cp::__inf_bits)
    {
      *__res_hi = __x_hi;
      *__res_lo = __x_hi;
      return;
    }
    __r_hi = ::cuda::__fpmp2_atan_table<_FpType>(1, 0).__hi;
    __r_lo = ::cuda::__fpmp2_atan_table<_FpType>(1, 0).__lo;
  }
  else if constexpr (_High)
  {
    ::cuda::__internal_fpmp2_high_atan_abs(__a_hi, __a_lo, &__r_hi, &__r_lo);
  }
  else
  {
    // |x| > 1: the angle is taken from pi/2
    const bool __swap   = __a_bits > _Cp::__one_bits;
    const _FpType __rho = __swap ? ::cuda::__fpmp_rcp_rn(__a_hi) : __a_hi;
    ::cuda::__internal_fpmp2_atan_kernel<false>(
      __swap ? _FpType(1) : __a_hi,
      __swap ? _FpType(0) : __a_lo,
      __swap ? __a_hi : _FpType(1),
      __swap ? __a_lo : _FpType(0),
      __rho,
      __swap ? 1 : 0,
      &__r_hi,
      &__r_lo);
  }

  *__res_hi = __neg ? -__r_hi : __r_hi;
  *__res_lo = __neg ? -__r_lo : __r_lo;
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_atan(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_atan_core<false>(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_atan(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_atan_core<false>(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fpmp2_accuracy::high: the polynomial kernel behind the same entry code */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_atan(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_atan_core<true>(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fp64mp2 has one atan for every level */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_atan(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_atan(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A(atan)
_CCCL_FPMP_MATH_DISPATCH_1A(high_atan)

/*
 * ====================================================================
 * atan2(y, x) - arc tangent of y/x, quadrant aware
 * ====================================================================
 */

/*
 * --------------------------------------------------------------------
 * Arc tangent atan2(y, x)
 * --------------------------------------------------------------------
 * The angle of (max(|x|, |y|), min(|x|, |y|)) through the shared kernel, in the table row
 * of its octant, with the sign of y applied last; with `_High` (fp32mp2 only), the polynomial
 * kernel of fpmp2_accuracy::high on the same scaled magnitudes. Special values follow C99
 * F.10.1.4:
 *
 *   atan2(+-0, x)   = +-0 for x > 0 or +0, +-pi for x < 0 or -0
 *   atan2(y, +-0)   = +-pi/2 for y != 0
 *   atan2(+-inf, x) = +-pi/2 for finite x, +-pi/4 for +inf, +-3pi/4 for -inf
 *   atan2(y, +inf)  = +-0, atan2(y, -inf) = +-pi for finite y
 *   NaN in either argument gives NaN in both limbs
 *
 * These are the table entries at c = 0 and c = 1 of the same row. Signs are those of the
 * high limbs. A low-accuracy difference can carry a zero high limb over a nonzero low one
 * ((1, 0) - (1, 2^-30) is (0, -2^-30)): such an operand is its low limb.
 *
 * The operands are scaled by a common power of two that brings the larger one into
 * [1, 2^64) (fp64mp2: [1, 2^512)): its reciprocal then stays normal (the device's approximate
 * float reciprocal flushes subnormals to zero, and a double one of a subnormal overflows), the
 * divisor cannot overflow, and the quotient keeps its low limb whenever the result has room for
 * one. Subnormal operands are ordinary inputs. The scale is chosen on the bits of the larger
 * operand. The entry code, special values and scaling included, is the same at every accuracy
 * level.
 * --------------------------------------------------------------------
 */
template <bool _High, typename _FpType>
_CCCL_FPMP_CORE_API void __internal_fpmp2_atan2_core(
  _FpType __y_hi, _FpType __y_lo, _FpType __x_hi, _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  using _Cp   = __fpmp2_invtrig_consts<_FpType>;
  using _Uint = typename _Cp::__uint;

  // An operand with a zero high limb over a nonzero low limb is that low limb. One test of the
  // bit patterns keeps this off the path of ordinary operands.
  const bool __x_hi_zero = (::cuda::std::bit_cast<_Uint>(__x_hi) << 1) == 0u;
  const bool __y_hi_zero = (::cuda::std::bit_cast<_Uint>(__y_hi) << 1) == 0u;
  if (__x_hi_zero | __y_hi_zero)
  {
    if (__x_hi == _FpType(0) && __x_lo != _FpType(0))
    {
      __x_hi = __x_lo;
      __x_lo = _FpType(0);
    }
    if (__y_hi == _FpType(0) && __y_lo != _FpType(0))
    {
      __y_hi = __y_lo;
      __y_lo = _FpType(0);
    }
  }

  const _Uint __x_bits  = ::cuda::std::bit_cast<_Uint>(__x_hi);
  const _Uint __y_bits  = ::cuda::std::bit_cast<_Uint>(__y_hi);
  const _Uint __ax_bits = __x_bits & _Cp::__abs_mask;
  const _Uint __ay_bits = __y_bits & _Cp::__abs_mask;
  const bool __x_neg    = (__x_bits & _Cp::__sign_bit) != 0u;
  const bool __y_neg    = (__y_bits & _Cp::__sign_bit) != 0u;

  // |y| > |x|: the angle is taken from the y axis
  const bool __swap = __ay_bits > __ax_bits;
  const int __row   = (__x_neg ? 3 : 0) ^ (__swap ? 1 : 0);

  _FpType __r_hi;
  _FpType __r_lo;
  if (__ax_bits >= _Cp::__inf_bits || __ay_bits >= _Cp::__inf_bits || (__ax_bits | __ay_bits) == 0u)
  {
    if (__ax_bits > _Cp::__inf_bits || __ay_bits > _Cp::__inf_bits)
    {
      *__res_hi = __x_hi + __y_hi;
      *__res_lo = *__res_hi;
      return;
    }
    // Both infinite: the diagonal. Otherwise an axis: one operand infinite, or both zero.
    const __fpmp2_atan_entry<_FpType> __s =
      ::cuda::__fpmp2_atan_table<_FpType>(__row, (__ax_bits == __ay_bits && __ax_bits != 0u) ? 16 : 0);
    __r_hi = __s.__hi;
    __r_lo = __s.__lo;
  }
  else
  {
    constexpr _FpType __scale_up    = _Cp::__scale_up;
    constexpr _FpType __scale_dn    = _Cp::__scale_dn;
    constexpr _FpType __scale_extra = _Cp::__scale_extra;

    const _FpType __ax_hi = ::cuda::std::bit_cast<_FpType>(__ax_bits);
    const _FpType __ay_hi = ::cuda::std::bit_cast<_FpType>(__ay_bits);
    const _FpType __ax_lo = __x_neg ? -__x_lo : __x_lo;
    const _FpType __ay_lo = __y_neg ? -__y_lo : __y_lo;
    _FpType __m_hi        = __swap ? __ax_hi : __ay_hi;
    _FpType __m_lo        = __swap ? __ax_lo : __ay_lo;
    _FpType __M_hi        = __swap ? __ay_hi : __ax_hi;
    _FpType __M_lo        = __swap ? __ay_lo : __ax_lo;

    // the bits of the larger operand: below 1, or from __scale_up up, or neither
    const _Uint __M_bits = __swap ? __ay_bits : __ax_bits;
    const _FpType __scale =
      (__M_bits < _Cp::__one_bits) ? __scale_up : ((__M_bits >= _Cp::__scale_up_bits) ? __scale_dn : _FpType(1));
    __m_hi = ::cuda::__fpmp_mul_rn(__m_hi, __scale);
    __m_lo = ::cuda::__fpmp_mul_rn(__m_lo, __scale);
    __M_hi = ::cuda::__fpmp_mul_rn(__M_hi, __scale);
    __M_lo = ::cuda::__fpmp_mul_rn(__M_lo, __scale);
    if (__M_bits < _Cp::__scale_dn_bits) // both operands below __scale_dn: still below 1
    {
      __m_hi = ::cuda::__fpmp_mul_rn(__m_hi, __scale_extra);
      __m_lo = ::cuda::__fpmp_mul_rn(__m_lo, __scale_extra);
      __M_hi = ::cuda::__fpmp_mul_rn(__M_hi, __scale_extra);
      __M_lo = ::cuda::__fpmp_mul_rn(__M_lo, __scale_extra);
    }

    if constexpr (_High)
    {
      // back to (|y|, |x|): the polynomial kernel does its own sorting and folding
      ::cuda::__internal_fpmp2_high_atan2_abs(
        __swap ? __M_hi : __m_hi,
        __swap ? __M_lo : __m_lo,
        __swap ? __m_hi : __M_hi,
        __swap ? __m_lo : __M_lo,
        __x_neg,
        &__r_hi,
        &__r_lo);
    }
    else
    {
      const _FpType __rho = ::cuda::__fpmp_mul_rn(__m_hi, ::cuda::__fpmp_rcp_rn(__M_hi));
      ::cuda::__internal_fpmp2_atan_kernel<false>(__m_hi, __m_lo, __M_hi, __M_lo, __rho, __row, &__r_hi, &__r_lo);
    }
  }

  *__res_hi = __y_neg ? -__r_hi : __r_hi;
  *__res_lo = __y_neg ? -__r_lo : __r_lo;
}

_CCCL_FPMP_CORE_API void __internal_fpmp2_atan2(
  const float __y_hi,
  const float __y_lo,
  const float __x_hi,
  const float __x_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_atan2_core<false>(__y_hi, __y_lo, __x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_CORE_API void __internal_fpmp2_atan2(
  const double __y_hi,
  const double __y_lo,
  const double __x_hi,
  const double __x_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_atan2_core<false>(__y_hi, __y_lo, __x_hi, __x_lo, __res_hi, __res_lo);
}

/* fpmp2_accuracy::high: the polynomial kernel behind the same entry code */
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_atan2(
  const float __y_hi,
  const float __y_lo,
  const float __x_hi,
  const float __x_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_atan2_core<true>(__y_hi, __y_lo, __x_hi, __x_lo, __res_hi, __res_lo);
}

/* fp64mp2 has one atan2 for every level */
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_atan2(
  const double __y_hi,
  const double __y_lo,
  const double __x_hi,
  const double __x_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_atan2(__y_hi, __y_lo, __x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_MATH_DISPATCH_2A_YX(atan2)
_CCCL_FPMP_MATH_DISPATCH_2A_YX(high_atan2)

/*
 * ====================================================================
 * asin(x) - arc sine
 * ====================================================================
 */

/*
 * --------------------------------------------------------------------
 * Arc sine asin(x)
 * --------------------------------------------------------------------
 * asin(|x|) is the angle of the unit-circle point (s, |x|), s = sqrt((1 - |x|)(1 + |x|)),
 * through the shared kernel; with `_High` (fp32mp2 only), the polynomial kernel of
 * fpmp2_accuracy::high on |x|. The sign is applied last, so asin(-0) = -0. |x| > 1 (decided
 * on both limbs) and NaN give NaN in both limbs. The entry code is the same at every accuracy
 * level.
 * --------------------------------------------------------------------
 */
template <bool _High, typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_asin_core(const _FpType __x_hi, const _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  using _Cp   = __fpmp2_invtrig_consts<_FpType>;
  using _Uint = typename _Cp::__uint;

  const _Uint __x_bits = ::cuda::std::bit_cast<_Uint>(__x_hi);
  const _Uint __a_bits = __x_bits & _Cp::__abs_mask;
  const bool __neg     = (__x_bits & _Cp::__sign_bit) != 0u;
  const _FpType __a_hi = ::cuda::std::bit_cast<_FpType>(__a_bits);
  const _FpType __a_lo = __neg ? -__x_lo : __x_lo;

  if (__a_bits > _Cp::__one_bits || (__a_bits == _Cp::__one_bits && __a_lo > _FpType(0)))
  {
    *__res_hi = (__a_bits > _Cp::__inf_bits) ? __x_hi : ::cuda::std::__fp_nan<_FpType>();
    *__res_lo = *__res_hi;
    return;
  }

  _FpType __r_hi;
  _FpType __r_lo;
  if constexpr (_High)
  {
    ::cuda::__internal_fpmp2_high_asin_abs(__a_hi, __a_lo, &__r_hi, &__r_lo);
  }
  else
  {
    _FpType __s_hi;
    _FpType __s_lo;
    _FpType __rho;
    ::cuda::__internal_fpmp2_asin_cofunction(__a_hi, __a_lo, &__s_hi, &__s_lo, &__rho);

    // |x| > s: the angle is taken from pi/2
    const bool __swap = __a_hi > __s_hi;
    ::cuda::__internal_fpmp2_atan_kernel<true>(
      __swap ? __s_hi : __a_hi,
      __swap ? __s_lo : __a_lo,
      __swap ? __a_hi : __s_hi,
      __swap ? __a_lo : __s_lo,
      __rho,
      __swap ? 1 : 0,
      &__r_hi,
      &__r_lo);
  }

  *__res_hi = __neg ? -__r_hi : __r_hi;
  *__res_lo = __neg ? -__r_lo : __r_lo;
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_asin(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_asin_core<false>(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_asin(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_asin_core<false>(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fpmp2_accuracy::high: the polynomial kernel behind the same entry code */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_asin(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_asin_core<true>(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fp64mp2 has one asin for every level */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_asin(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_asin(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A(asin)
_CCCL_FPMP_MATH_DISPATCH_1A(high_asin)

/*
 * ====================================================================
 * acos(x) - arc cosine
 * ====================================================================
 */

/*
 * --------------------------------------------------------------------
 * Arc cosine acos(x)
 * --------------------------------------------------------------------
 * acos(x) is the angle of the unit-circle point (x, s), s = sqrt((1 - |x|)(1 + |x|)),
 * through the shared kernel, in the table rows of the right or the left half plane; with
 * `_High` (fp32mp2 only), the polynomial kernel of fpmp2_accuracy::high on |x|. Either way the
 * result stays accurate for x near 1, where it is small, and acos(1) = +0. |x| > 1 (decided on
 * both limbs) and NaN give NaN in both limbs. The entry code is the same at every accuracy
 * level.
 * --------------------------------------------------------------------
 */
template <bool _High, typename _FpType>
_CCCL_FPMP_CORE_API void
__internal_fpmp2_acos_core(const _FpType __x_hi, const _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  using _Cp   = __fpmp2_invtrig_consts<_FpType>;
  using _Uint = typename _Cp::__uint;

  const _Uint __x_bits = ::cuda::std::bit_cast<_Uint>(__x_hi);
  const _Uint __a_bits = __x_bits & _Cp::__abs_mask;
  const bool __neg     = (__x_bits & _Cp::__sign_bit) != 0u;
  const _FpType __a_hi = ::cuda::std::bit_cast<_FpType>(__a_bits);
  const _FpType __a_lo = __neg ? -__x_lo : __x_lo;

  if (__a_bits > _Cp::__one_bits || (__a_bits == _Cp::__one_bits && __a_lo > _FpType(0)))
  {
    *__res_hi = (__a_bits > _Cp::__inf_bits) ? __x_hi : ::cuda::std::__fp_nan<_FpType>();
    *__res_lo = *__res_hi;
    return;
  }

  if constexpr (_High)
  {
    ::cuda::__internal_fpmp2_high_acos_abs(__a_hi, __a_lo, __neg, __res_hi, __res_lo);
  }
  else
  {
    _FpType __s_hi;
    _FpType __s_lo;
    _FpType __rho;
    ::cuda::__internal_fpmp2_asin_cofunction(__a_hi, __a_lo, &__s_hi, &__s_lo, &__rho);

    // s > |x|: the angle is taken from pi/2
    const bool __swap = __s_hi > __a_hi;
    ::cuda::__internal_fpmp2_atan_kernel<true>(
      __swap ? __a_hi : __s_hi,
      __swap ? __a_lo : __s_lo,
      __swap ? __s_hi : __a_hi,
      __swap ? __s_lo : __a_lo,
      __rho,
      (__neg ? 3 : 0) ^ (__swap ? 1 : 0),
      __res_hi,
      __res_lo);
  }
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_acos(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_acos_core<false>(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_CORE_API void
__internal_fpmp2_acos(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_acos_core<false>(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fpmp2_accuracy::high: the polynomial kernel behind the same entry code */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_acos(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_acos_core<true>(__x_hi, __x_lo, __res_hi, __res_lo);
}

/* fp64mp2 has one acos for every level */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_acos(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_acos(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A(acos)
_CCCL_FPMP_MATH_DISPATCH_1A(high_acos)

/*
 * ====================================================================
 * sinpi(x), cospi(x), sincospi(x) - sin(pi*x) and cos(pi*x)
 * ====================================================================
 * fp32mp2 reduces x = n + f, |f| <= 1/2, by splitting the limb pair, and
 * folds f into [-1/4, 1/4]. No radian argument reduction is involved.
 * The default and low levels evaluate minimax polynomials in f itself,
 * sinpi(f) = f (pi + f^2 S(f^2)) and cospi(f) = 1 + f^2 C(f^2), so that
 * f is never multiplied by pi; sinpi and cospi evaluate one of the two,
 * its coefficients selected by the fold. fpmp2_accuracy::high (the
 * __internal_fpmp2_high_ entry points) scales f by pi and evaluates the
 * Taylor kernel of sincos.
 * fp64mp2 splits both limbs the same way, multiplies the folded f by a pi
 * pair and evaluates the kernel of sin and cos, the same at every level.
 */

_CCCL_FPMP_CORE_API void __internal_fpmp2_sincospi(
  const float __x_hi, const float __x_lo, float* __sin_hi, float* __sin_lo, float* __cos_hi, float* __cos_lo) noexcept;
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_sincospi(
  const float __x_hi, const float __x_lo, float* __sin_hi, float* __sin_lo, float* __cos_hi, float* __cos_lo) noexcept;

// Which results a call of __internal_fpmp2_sincospi_core needs.
enum class __fpmp2_trigpi_part
{
  __both,
  __sine,
  __cosine
};
template <__fpmp2_trigpi_part _Part>
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincospi_core(
  const float __x_hi,
  const float __x_lo,
  float* __sin_hi,
  float* __sin_lo,
  float* __cos_hi,
  float* __cos_lo,
  const bool __high) noexcept;

/*
 * --------------------------------------------------------------------
 * Sine of pi*x sinpi(x) (fp32mp2)
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_sinpi(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  float __c_hi, __c_lo;
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__sine>(
    __x_hi, __x_lo, __res_hi, __res_lo, &__c_hi, &__c_lo, false);
}

/* fpmp2_accuracy::high */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_sinpi(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  float __c_hi, __c_lo;
  ::cuda::__internal_fpmp2_high_sincospi(__x_hi, __x_lo, __res_hi, __res_lo, &__c_hi, &__c_lo);
}

/*
 * --------------------------------------------------------------------
 * Sine and cosine of pi*x (fp64mp2)
 * --------------------------------------------------------------------
 * x = n + f, |f| <= 1/2. Each limb is split into its nearest integer and its
 * fraction, both exact, so the parity of n counts the low limb at every
 * magnitude: (2^53, 1) is odd. f is folded into [-1/4, 1/4] as for fp32mp2,
 * multiplied by a pi pair and handed to the kernel of sin and cos. Below
 * 2^-500 the cubic term is under 2^-1000 of pi*f, so sinpi(f) = pi*f and
 * cospi(f) = 1; the product is then formed on f scaled by 2^500 so that its
 * low limb stays normal, and scaled back in two steps so that a denormal
 * result is rounded once.
 */
_CCCL_FPMP_CORE_API bool __internal_fpmp2_is_odd_integer(const double __n) noexcept
{
  // n / 2 is exact, and every double from 2^53 up is even.
  const double __h = __n * 0.5;
  return __h != ::cuda::std::trunc(__h);
}

/* pi * f for |f| <= 1/4: pi_hi + pi_lo is within 2^-109 of pi, and pi_lo * f_lo is dropped */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_pi_times(const double __f_hi, const double __f_lo, double* __a_hi, double* __a_lo) noexcept
{
  constexpr double __pi_hi = 0x1.921fb54442d18p+1;
  constexpr double __pi_lo = 0x1.1a62633145c07p-53;
  double __e;
  const double __p = ::cuda::__fpmp_two_mult_fma(__pi_hi, __f_hi, &__e);
  __e              = ::cuda::__fpmp_fma_rn(__pi_hi, __f_lo, ::cuda::__fpmp_fma_rn(__pi_lo, __f_hi, __e));
  *__a_hi          = ::cuda::__fpmp_fast_two_sum(__p, __e, __a_lo);
}

template <__fpmp2_trigpi_part _Part>
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincospi_core(
  const double __x_hi,
  const double __x_lo,
  double* __sin_hi,
  double* __sin_lo,
  double* __cos_hi,
  double* __cos_lo) noexcept
{
  if (!::cuda::std::isfinite(__x_hi) || !::cuda::std::isfinite(__x_lo))
  {
    *__sin_hi = ::cuda::std::numeric_limits<double>::quiet_NaN();
    *__sin_lo = 0.0;
    *__cos_hi = ::cuda::std::numeric_limits<double>::quiet_NaN();
    *__cos_lo = 0.0;
    return;
  }

  // v - rint(v) is exact for every double v, and at most 1/2 in magnitude.
  const double __n_hi = ::cuda::std::rint(__x_hi);
  const double __n_lo = ::cuda::std::rint(__x_lo);
  bool __odd = ::cuda::__internal_fpmp2_is_odd_integer(__n_hi) != ::cuda::__internal_fpmp2_is_odd_integer(__n_lo);
  double __f_lo;
  double __f_hi =
    ::cuda::__fpmp_two_sum(::cuda::__fpmp_sub_rn(__x_hi, __n_hi), ::cuda::__fpmp_sub_rn(__x_lo, __n_lo), &__f_lo);
  // The two fractions can add up to more than a half. Subtracting 1 from a double in [1/2, 2] is
  // exact; the pair it leaves is renormalized after the fold.
  if (__f_hi > 0.5 || (__f_hi == 0.5 && __f_lo > 0.0))
  {
    __odd  = !__odd;
    __f_hi = ::cuda::__fpmp_sub_rn(__f_hi, 1.0);
  }
  else if (__f_hi < -0.5 || (__f_hi == -0.5 && __f_lo < 0.0))
  {
    __odd  = !__odd;
    __f_hi = ::cuda::__fpmp_add_rn(__f_hi, 1.0);
  }

  // sinpi of an integer has the sign of x (IEEE 754-2019, 9.2); the fraction of one is +0.
  const bool __exact_integer = (__f_hi == 0.0) && (__f_lo == 0.0);

  // Fold into [-1/4, 1/4] exactly as __internal_fpmp2_sincospi_core does for fp32mp2.
  int __q = 0;
  if (__f_hi > 0.25 || (__f_hi == 0.25 && __f_lo > 0.0))
  {
    __q    = 1;
    __f_hi = ::cuda::__fpmp_sub_rn(0.5, __f_hi);
    __f_lo = -__f_lo;
  }
  else if (__f_hi < -0.25 || (__f_hi == -0.25 && __f_lo < 0.0))
  {
    __q    = 3;
    __f_hi = ::cuda::__fpmp_add_rn(__f_hi, 0.5);
  }
  __f_hi = ::cuda::__fpmp_fast_two_sum(__f_hi, __f_lo, &__f_lo);

  double __s_hi = 0.0, __s_lo = 0.0, __c_hi = 1.0, __c_lo = 0.0;
  double __a_hi, __a_lo;
  if (::cuda::std::fabs(__f_hi) < 0x1p-500)
  {
    ::cuda::__internal_fpmp2_pi_times(__f_hi * 0x1p500, __f_lo * 0x1p500, &__a_hi, &__a_lo);
    __s_hi = (__a_hi * 0x1p-250) * 0x1p-250;
    __s_lo = (__a_lo * 0x1p-250) * 0x1p-250;
  }
  else if constexpr (_Part == __fpmp2_trigpi_part::__both)
  {
    ::cuda::__internal_fpmp2_pi_times(__f_hi, __f_lo, &__a_hi, &__a_lo);
    ::cuda::__internal_fpmp2_sin_or_cos_kernel(false, __a_hi, __a_lo, &__s_hi, &__s_lo);
    ::cuda::__internal_fpmp2_sin_or_cos_kernel(true, __a_hi, __a_lo, &__c_hi, &__c_lo);
  }
  else
  {
    // The one kernel the result is taken from after the swap below.
    ::cuda::__internal_fpmp2_pi_times(__f_hi, __f_lo, &__a_hi, &__a_lo);
    const bool __cosine = (_Part == __fpmp2_trigpi_part::__sine) == (__q != 0);
    double __v_hi, __v_lo;
    ::cuda::__internal_fpmp2_sin_or_cos_kernel(__cosine, __a_hi, __a_lo, &__v_hi, &__v_lo);
    __s_hi = __cosine ? 0.0 : __v_hi;
    __s_lo = __cosine ? 0.0 : __v_lo;
    __c_hi = __cosine ? __v_hi : 0.0;
    __c_lo = __cosine ? __v_lo : 0.0;
  }

  if (__q == 1)
  {
    const double __t_hi = __s_hi;
    const double __t_lo = __s_lo;
    __s_hi              = __c_hi;
    __s_lo              = __c_lo;
    __c_hi              = __t_hi;
    __c_lo              = __t_lo;
  }
  else if (__q == 3)
  {
    const double __t_hi = __s_hi;
    const double __t_lo = __s_lo;
    __s_hi              = -__c_hi;
    __s_lo              = -__c_lo;
    __c_hi              = __t_hi;
    __c_lo              = __t_lo;
  }
  if (__odd)
  {
    if (!__exact_integer)
    {
      __s_hi = -__s_hi;
      __s_lo = -__s_lo;
    }
    // 0 - c, not -c: cospi is +0 at every half-integer.
    __c_hi = 0.0 - __c_hi;
    __c_lo = -__c_lo;
  }
  if (__exact_integer)
  {
    // The sign of x is that of its high limb, or of the low one under a zero high limb.
    const double __sign = (__x_hi == 0.0 && __x_lo != 0.0) ? __x_lo : __x_hi;
    __s_hi              = ::cuda::std::copysign(0.0, __sign);
    __s_lo              = 0.0;
  }

  *__sin_hi = __s_hi;
  *__sin_lo = __s_lo;
  *__cos_hi = __c_hi;
  *__cos_lo = __c_lo;
}

/*
 * --------------------------------------------------------------------
 * Sine of pi*x sinpi(x) (fp64mp2)
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_sinpi(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  double __c_hi, __c_lo;
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__sine>(
    __x_hi, __x_lo, __res_hi, __res_lo, &__c_hi, &__c_lo);
}

/* fp64mp2 has one sinpi for every level */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_sinpi(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_sinpi(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A(sinpi)
_CCCL_FPMP_MATH_DISPATCH_1A(high_sinpi)

/*
 * ====================================================================
 * cospi(x) - cos(pi * x)
 * ====================================================================
 */

/*
 * --------------------------------------------------------------------
 * Cosine of pi*x cospi(x) (fp32mp2)
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_cospi(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  float __s_hi, __s_lo;
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__cosine>(
    __x_hi, __x_lo, &__s_hi, &__s_lo, __res_hi, __res_lo, false);
}

/* fpmp2_accuracy::high */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_cospi(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  float __s_hi, __s_lo;
  ::cuda::__internal_fpmp2_high_sincospi(__x_hi, __x_lo, &__s_hi, &__s_lo, __res_hi, __res_lo);
}

/*
 * --------------------------------------------------------------------
 * Cosine of pi*x cospi(x) (fp64mp2)
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_cospi(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  double __s_hi, __s_lo;
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__cosine>(
    __x_hi, __x_lo, &__s_hi, &__s_lo, __res_hi, __res_lo);
}

/* fp64mp2 has one cospi for every level */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_high_cospi(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__internal_fpmp2_cospi(__x_hi, __x_lo, __res_hi, __res_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A(cospi)
_CCCL_FPMP_MATH_DISPATCH_1A(high_cospi)

/*
 * ====================================================================
 * sincospi(x, &s, &c) - sin(pi * x) and cos(pi * x)
 * ====================================================================
 */

/*
 * pi * f as a float-float, for the fraction f of sinpi/cospi (|f| <= 1/4,
 * or any f for the tiny-argument path).  pi = pi1 + pi2 + pi3 + pi4 is the
 * doubled 4-piece pi/2 of the Cody-Waite reduction (doubling is exact).
 * The three first-order products are split exactly; the two smaller ones
 * are folded into the leading one with Fast2Sum (each is below 2^-24 of
 * it), the second-order parts are summed with error-free sums and the
 * third-order parts in float, so the angle is accurate to ~1 u^2.
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_pi_times(const float __f_hi, const float __f_lo, float* __a_hi, float* __a_lo) noexcept
{
  constexpr float __pi1 = 2.0f * 0x1.921fb40000000p+0f;
  constexpr float __pi2 = 2.0f * 0x1.4442d00000000p-24f;
  constexpr float __pi3 = 2.0f * 0x1.84698a0000000p-48f;

  float __pl, __ql, __ul;
  const float __ph = ::cuda::__fpmp_two_mult_fma(__f_hi, __pi1, &__pl);
  const float __qh = ::cuda::__fpmp_two_mult_fma(__f_lo, __pi1, &__ql);
  const float __uh = ::cuda::__fpmp_two_mult_fma(__f_hi, __pi2, &__ul);

  float __a1, __a2, __g1, __g2;
  float __a = ::cuda::__fpmp_fast_two_sum(__ph, __qh, &__a1);
  __a       = ::cuda::__fpmp_fast_two_sum(__a, __uh, &__a2);
  float __t = ::cuda::__fpmp_two_sum(__a1, __a2, &__g1);
  __t       = ::cuda::__fpmp_two_sum(__t, __pl, &__g2);
  const float __third =
    ((__g1 + __g2) + (__ql + __ul)) + ::cuda::__fpmp_fma_rn(__f_lo, __pi2, ::cuda::__fpmp_mul_rn(__f_hi, __pi3));

  *__a_hi = ::cuda::__fpmp_fast_two_sum(__a, __t + __third, __a_lo);
}

/*
 * Split a float into a nearby integer and an exact residual in [-1/2, 1/2].
 * The integer is returned mod 2; only its parity changes sin(pi*x) and cos(pi*x).
 */
[[nodiscard]] _CCCL_FPMP_CORE_API int __internal_fpmp2_pi_limb(float __x, float* __f) noexcept
{
  // |x| >= 2^23: ulp >= 1, so a finite float is an integer and the fraction is 0.
  // |x| >= 2^24: ulp >= 2, so it is an even integer and its parity is 0.
  constexpr float __integral_threshold      = 0x1p23f;
  constexpr float __even_integral_threshold = 0x1p24f;

  const float __abs = ::cuda::std::fabs(__x);
  if (__abs >= __even_integral_threshold)
  {
    *__f = 0.0f;
    return 0;
  }
  if (__abs >= __integral_threshold)
  {
    const int __n = ::cuda::__fpmp_fp2int_rn(__x);
    *__f          = 0.0f;
    return __n & 1;
  }

  int __n          = ::cuda::__fpmp_fp2int_rn(__x);
  const float __nf = ::cuda::__fpmp_int2fp_rn<float>(__n);
  float __frac     = __x - __nf;
  if (__frac > 0.5f)
  {
    ++__n;
    __frac -= 1.0f;
  }
  else if (__frac < -0.5f)
  {
    --__n;
    __frac += 1.0f;
  }
  *__f = __frac;
  return __n & 1;
}

/*
 * Kernel polynomial of sinpi and cospi: the unnormalized pair
 * z = u (k1 + k2 u + ... + k6 u^5) for u = f^2, |f| <= 1/4, where
 *   sinpi(f) = f (pi + z)  with the sine coefficients,
 *   cospi(f) = 1 + z       with the cosine coefficients,
 * both minimax in the relative error of the result (weighted Remez; k1..k3 as 48-bit pairs
 * and k4..k6 as single floats, rounded one at a time with the others refitted). The relative
 * error is below 2^-55.4 and 2^-50.3; for the cosine it is what rounding k1 = -pi^2 / 2 to a
 * pair leaves. `__cosine` selects the set, at compile time when it is a constant.
 *
 * The steps are those of __internal_fpmp2_trig_poly, one degree shorter: k4..k6 run in single
 * precision, and the rounding error of the last of those steps (up to 2^-25 k4 u^4, or 2^-42
 * of cospi(f)) is recovered (k4 - w is exact, as |t u| < k4 / 100) and carried into the pair
 * steps. Each pair step adds its product to a coefficient at least 19 times larger, so the sum
 * is a Fast2Sum. f_lo^2 and the products of two low words are dropped.
 */
_CCCL_FPMP_CORE_API void __internal_fpmp2_trigpi_poly(
  const bool __cosine, const float __f_hi, const float __f_lo, float* __z_hi, float* __z_lo) noexcept
{
  // k1 hi, k1 lo, k2 hi, k2 lo, k3 hi, k3 lo, k4, k5, k6
  constexpr float __sin_k[9] = {
    -0x1.4abbcep+2f,
    -0x1.896f9p-24f,
    0x1.466bc6p+1f,
    0x1.dd61f8p-25f,
    -0x1.32d2ccp-1f,
    -0x1.c60192p-26f,
    0x1.50783p-4f,
    -0x1.e30094p-8f,
    0x1.e3fd2p-12f,
  };
  constexpr float __cos_k[9] = {
    -0x1.3bd3ccp+2f,
    -0x1.37c8cep-23f,
    0x1.03c1fp+2f,
    0x1.036b7ap-23f,
    -0x1.55d3c8p+0f,
    0x1.0dd93ap-27f,
    0x1.e1f4fcp-3f,
    -0x1.a6c9c4p-6f,
    0x1.f3da7ap-10f,
  };
  float __k[9];
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __i = 0; __i < 9; ++__i)
  {
    __k[__i] = __cosine ? __cos_k[__i] : __sin_k[__i];
  }

  float __p_lo;
  float __e;

  // u = f^2
  const float __u_hi = ::cuda::__fpmp_two_mult_fma(__f_hi, __f_hi, &__p_lo);
  const float __u_lo = ::cuda::__fpmp_fma_rn(::cuda::__fpmp_add_rn(__f_hi, __f_hi), __f_lo, __p_lo);

  // w + d = k4 + u (k5 + u k6), d the rounding error of the last step
  const float __t = ::cuda::__fpmp_fma_rn(__k[8], __u_hi, __k[7]);
  const float __w = ::cuda::__fpmp_fma_rn(__t, __u_hi, __k[6]);
  const float __d = ::cuda::__fpmp_fma_rn(__t, __u_hi, ::cuda::__fpmp_sub_rn(__k[6], __w));

  // q3 = k3 + u (w + d)
  float __p_hi        = ::cuda::__fpmp_two_mult_fma(__w, __u_hi, &__p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__w, __u_lo, __p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__d, __u_hi, __p_lo);
  const float __q3_hi = ::cuda::__fpmp_fast_two_sum(__k[4], __p_hi, &__e);
  const float __q3_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__k[5], __p_lo), __e);

  // q2 = k2 + u q3
  __p_hi              = ::cuda::__fpmp_two_mult_fma(__q3_hi, __u_hi, &__p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__q3_hi, __u_lo, __p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__q3_lo, __u_hi, __p_lo);
  const float __q2_hi = ::cuda::__fpmp_fast_two_sum(__k[2], __p_hi, &__e);
  const float __q2_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__k[3], __p_lo), __e);

  // q1 = k1 + u q2
  __p_hi              = ::cuda::__fpmp_two_mult_fma(__q2_hi, __u_hi, &__p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__q2_hi, __u_lo, __p_lo);
  __p_lo              = ::cuda::__fpmp_fma_rn(__q2_lo, __u_hi, __p_lo);
  const float __q1_hi = ::cuda::__fpmp_fast_two_sum(__k[0], __p_hi, &__e);
  const float __q1_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__k[1], __p_lo), __e);

  // z = u q1
  *__z_hi = ::cuda::__fpmp_two_mult_fma(__q1_hi, __u_hi, &__p_lo);
  __p_lo  = ::cuda::__fpmp_fma_rn(__q1_hi, __u_lo, __p_lo);
  *__z_lo = ::cuda::__fpmp_fma_rn(__q1_lo, __u_hi, __p_lo);
}

/*
 * cospi(f) when `__cosine`, else sinpi(f), for |f| <= 1/4: a (b + z) with a = 1, b = 1 or
 * a = f, b = pi and the matching coefficients. One polynomial serves sinpi and cospi of a
 * folded fraction whose fold picks the function. |z| < 1/3, so b + z is a Fast2Sum.
 */
_CCCL_FPMP_CORE_API void __internal_fpmp2_sinpi_or_cospi_kernel(
  const bool __cosine, const float __f_hi, const float __f_lo, float* __res_hi, float* __res_lo) noexcept
{
  // pi in three limbs. The pair of the first two is a relative 2^-49.7 above pi, a third of
  // u^2 that every sine would be high by; the third limb joins z_lo, the smallest of the low
  // words.
  constexpr float __pi_hi  = 0x1.921fb6p+1f;
  constexpr float __pi_lo  = -0x1.777a5cp-24f;
  constexpr float __pi_lo2 = -0x1.ee59dap-49f;

  float __z_hi;
  float __z_lo;
  ::cuda::__internal_fpmp2_trigpi_poly(__cosine, __f_hi, __f_lo, &__z_hi, &__z_lo);

  const float __a_hi = __cosine ? 1.0f : __f_hi;
  const float __a_lo = __cosine ? 0.0f : __f_lo;
  const float __b_hi = __cosine ? 1.0f : __pi_hi;
  const float __b_lo = __cosine ? 0.0f : __pi_lo;
  const float __b_l2 = __cosine ? 0.0f : __pi_lo2;

  float __e;
  const float __w_hi = ::cuda::__fpmp_fast_two_sum(__b_hi, __z_hi, &__e);
  const float __w_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__b_lo, __e), ::cuda::__fpmp_add_rn(__z_lo, __b_l2));

  float __y_lo;
  const float __y_hi = ::cuda::__fpmp_two_mult_fma(__a_hi, __w_hi, &__y_lo);
  __y_lo             = ::cuda::__fpmp_fma_rn(__a_hi, __w_lo, __y_lo);
  __y_lo             = ::cuda::__fpmp_fma_rn(__a_lo, __w_hi, __y_lo);
  *__res_hi          = ::cuda::__fpmp_fast_two_sum(__y_hi, __y_lo, __res_lo);
}

/*
 * cospi(f) = 1 + z for |f| <= 1/4. The same value as __internal_fpmp2_sinpi_or_cospi_kernel
 * gives with a = 1, without its products by 1 and 0.
 */
_CCCL_FPMP_CORE_API void
__internal_fpmp2_cospi_kernel(const float __f_hi, const float __f_lo, float* __res_hi, float* __res_lo) noexcept
{
  float __z_hi;
  float __z_lo;
  ::cuda::__internal_fpmp2_trigpi_poly(true, __f_hi, __f_lo, &__z_hi, &__z_lo);

  float __e;
  const float __r_hi = ::cuda::__fpmp_fast_two_sum(1.0f, __z_hi, &__e);
  const float __r_lo = ::cuda::__fpmp_add_rn(__z_lo, __e);
  *__res_hi          = ::cuda::__fpmp_fast_two_sum(__r_hi, __r_lo, __res_lo);
}

/*
 * --------------------------------------------------------------------
 * Sine and cosine of pi*x sincospi(x, &s, &c) (fp32mp2)
 * --------------------------------------------------------------------
 * x = n + f, |f| <= 1/2. Fold f into [-1/4, 1/4], then apply the
 * cofunction identity and the sign (-1)^n.
 * `__high` (a constant at every call) selects the Taylor kernel of
 * fpmp2_accuracy::high on pi * f; the other levels evaluate the kernels
 * of sinpi and cospi on f. `_Part` says which results the caller needs:
 * sinpi and cospi then evaluate one kernel instead of two, and return the
 * value sincospi does.
 */
template <__fpmp2_trigpi_part _Part>
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincospi_core(
  const float __x_hi,
  const float __x_lo,
  float* __sin_hi,
  float* __sin_lo,
  float* __cos_hi,
  float* __cos_lo,
  const bool __high) noexcept
{
  const float __abs_hi = ::cuda::std::fabs(__x_hi);
  // Inf and NaN share an all-ones exponent. isfinite(-0) is true, so this does not
  // treat a signed zero as non-finite the way a raw sign-bit check would.
  if (!::cuda::std::isfinite(__x_hi) || !::cuda::std::isfinite(__x_lo))
  {
    *__sin_hi = ::cuda::std::numeric_limits<float>::quiet_NaN();
    *__sin_lo = 0.0f;
    *__cos_hi = ::cuda::std::numeric_limits<float>::quiet_NaN();
    *__cos_lo = 0.0f;
    return;
  }

  /* |x| < 2^-64: sinpi(x) = pi * x to fp32mp2 precision (the cubic term is
   * below 2^-128 of it) and cospi(x) = 1.  The products are formed on x
   * scaled by 2^64 so that their low parts stay normal even for a
   * denormal x -- unscaled they flush and the result degrades to float
   * precision (23 bits on the pattern dataset) -- then scaled back in two
   * steps so a denormal result is rounded once. */
  if (__abs_hi < 0x1p-64f)
  {
    float __a_hi, __a_lo;
    ::cuda::__internal_fpmp2_pi_times(__x_hi * 0x1p64f, __x_lo * 0x1p64f, &__a_hi, &__a_lo);
    // sinpi(-0) is -0; the sum of the products is +0 there.
    *__sin_hi = (__x_hi == 0.0f && __x_lo == 0.0f) ? __x_hi : (__a_hi * 0x1p-32f) * 0x1p-32f;
    *__sin_lo = (__a_lo * 0x1p-32f) * 0x1p-32f;
    *__cos_hi = 1.0f;
    *__cos_lo = 0.0f;
    return;
  }

  int __odd;
  float __f_hi;
  float __f_lo;
  // Same thresholds as __internal_fpmp2_pi_limb: below 2^23 the high limb still has a fraction.
  constexpr float __integral_threshold      = 0x1p23f;
  constexpr float __even_integral_threshold = 0x1p24f;
  if (__abs_hi < __integral_threshold)
  {
    int __n           = ::cuda::__fpmp_fp2int_rn(__x_hi);
    const float __n_f = ::cuda::__fpmp_int2fp_rn<float>(__n);
    const float __e   = __x_hi - __n_f;
    // The fraction as a normalized pair, whatever the limbs of x overlap by.
    __f_hi = ::cuda::__fpmp_two_sum(__e, __x_lo, &__f_lo);
    // x_lo can carry it past a half. Subtracting 1 from a float in [1/2, 2] is exact; the
    // pair it leaves, next to -1/2, is folded and renormalized below.
    if (__f_hi > 0.5f || (__f_hi == 0.5f && __f_lo > 0.0f))
    {
      ++__n;
      __f_hi = ::cuda::__fpmp_sub_rn(__f_hi, 1.0f);
    }
    else if (__f_hi < -0.5f || (__f_hi == -0.5f && __f_lo < 0.0f))
    {
      --__n;
      __f_hi = ::cuda::__fpmp_add_rn(__f_hi, 1.0f);
    }
    __odd = __n & 1;
  }
  else
  {
    const int __odd_hi = (__abs_hi < __even_integral_threshold) ? (::cuda::__fpmp_fp2int_rn(__x_hi) & 1) : 0;
    float __lo_f       = 0.0f;
    const int __odd_lo = ::cuda::__internal_fpmp2_pi_limb(__x_lo, &__lo_f);
    __odd              = __odd_hi ^ __odd_lo;
    __f_hi             = __lo_f;
    __f_lo             = 0.0f;
  }

  // Captured before the fold. CUDA's contract is sinpi(-0) == -0. The fraction of an
  // integer is +0, and the sine kernel keeps the sign it is given, so the
  // input sign has to be put back when the fraction is exactly zero. The odd
  // negation stays on the cosine and is not applied to that sine zero.
  const bool __exact_integer = (__f_hi == 0.0f) && (__f_lo == 0.0f);

  /* Fold into [-1/4, 1/4]. q == 1 uses sin=cos, cos=sin; q == 3 uses sin=-cos, cos=sin.
   * 1/2 - f_hi and f_hi + 1/2 are exact for |f_hi| in [1/4, 1/2]. Either is zero or at
   * least an ulp of f_hi, which f_lo does not exceed, so that a Fast2Sum renormalizes the
   * folded pair; it returns the pair of an unfolded fraction as it is. */
  int __q = 0;
  if (__f_hi > 0.25f || (__f_hi == 0.25f && __f_lo > 0.0f))
  {
    __q    = 1;
    __f_hi = ::cuda::__fpmp_sub_rn(0.5f, __f_hi);
    __f_lo = -__f_lo;
  }
  else if (__f_hi < -0.25f || (__f_hi == -0.25f && __f_lo < 0.0f))
  {
    __q    = 3;
    __f_hi = ::cuda::__fpmp_add_rn(__f_hi, 0.5f);
  }
  __f_hi = ::cuda::__fpmp_fast_two_sum(__f_hi, __f_lo, &__f_lo);

  float __s_hi = 0.0f, __s_lo = 0.0f, __c_hi = 0.0f, __c_lo = 0.0f;
  if (__high)
  {
    /* angle = pi * f, see __internal_fpmp2_pi_times */
    float __angle_hi, __angle_lo;
    ::cuda::__internal_fpmp2_pi_times(__f_hi, __f_lo, &__angle_hi, &__angle_lo);
    ::cuda::__internal_fpmp2_sincos_kernel(__angle_hi, __angle_lo, &__s_hi, &__s_lo, &__c_hi, &__c_lo);
  }
  else if constexpr (_Part == __fpmp2_trigpi_part::__both)
  {
    ::cuda::__internal_fpmp2_sinpi_or_cospi_kernel(false, __f_hi, __f_lo, &__s_hi, &__s_lo);
    ::cuda::__internal_fpmp2_cospi_kernel(__f_hi, __f_lo, &__c_hi, &__c_lo);
  }
  else
  {
    // The one kernel the result is taken from after the swap below: sinpi(x) is the sine of
    // an unfolded fraction and the cosine of a folded one, and cospi(x) the other way round.
    const bool __want_sine = _Part == __fpmp2_trigpi_part::__sine;
    const bool __cosine    = __want_sine == (__q != 0);
    float __v_hi, __v_lo;
    ::cuda::__internal_fpmp2_sinpi_or_cospi_kernel(__cosine, __f_hi, __f_lo, &__v_hi, &__v_lo);
    __s_hi = __cosine ? 0.0f : __v_hi;
    __s_lo = __cosine ? 0.0f : __v_lo;
    __c_hi = __cosine ? __v_hi : 0.0f;
    __c_lo = __cosine ? __v_lo : 0.0f;
  }

  if (__q == 1)
  {
    const float __t_hi = __s_hi;
    const float __t_lo = __s_lo;
    __s_hi             = __c_hi;
    __s_lo             = __c_lo;
    __c_hi             = __t_hi;
    __c_lo             = __t_lo;
  }
  else if (__q == 3)
  {
    const float __t_hi = __s_hi;
    const float __t_lo = __s_lo;
    __s_hi             = -__c_hi;
    __s_lo             = -__c_lo;
    __c_hi             = __t_hi;
    __c_lo             = __t_lo;
  }
  if (__odd != 0)
  {
    if (!__exact_integer)
    {
      __s_hi = -__s_hi;
      __s_lo = -__s_lo;
    }
    // 0 - c, not -c: cospi is +0 at every half-integer (IEEE 754-2019, 9.2). There the cosine
    // is the kernel's sine of a zero fraction, +0, and the subtraction leaves it +0.
    __c_hi = 0.0f - __c_hi;
    __c_lo = -__c_lo;
  }
  if (__exact_integer)
  {
    __s_hi = ::cuda::std::copysign(__s_hi, __x_hi);
    __s_lo = ::cuda::std::copysign(__s_lo, __x_hi);
  }

  *__sin_hi = __s_hi;
  *__sin_lo = __s_lo;
  *__cos_hi = __c_hi;
  *__cos_lo = __c_lo;
}

/* fpmp2_accuracy::low and mid */
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincospi(
  const float __x_hi, const float __x_lo, float* __sin_hi, float* __sin_lo, float* __cos_hi, float* __cos_lo) noexcept
{
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__both>(
    __x_hi, __x_lo, __sin_hi, __sin_lo, __cos_hi, __cos_lo, false);
}

/* fpmp2_accuracy::high: the Taylor kernel */
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_sincospi(
  const float __x_hi, const float __x_lo, float* __sin_hi, float* __sin_lo, float* __cos_hi, float* __cos_lo) noexcept
{
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__both>(
    __x_hi, __x_lo, __sin_hi, __sin_lo, __cos_hi, __cos_lo, true);
}

/*
 * --------------------------------------------------------------------
 * Sine and cosine of pi*x sincospi(x, &s, &c) (fp64mp2)
 * --------------------------------------------------------------------
 */
_CCCL_FPMP_CORE_API void __internal_fpmp2_sincospi(
  const double __x_hi,
  const double __x_lo,
  double* __sin_hi,
  double* __sin_lo,
  double* __cos_hi,
  double* __cos_lo) noexcept
{
  ::cuda::__internal_fpmp2_sincospi_core<__fpmp2_trigpi_part::__both>(
    __x_hi, __x_lo, __sin_hi, __sin_lo, __cos_hi, __cos_lo);
}

/* fp64mp2 has one sincospi for every level */
_CCCL_FPMP_CORE_API void __internal_fpmp2_high_sincospi(
  const double __x_hi,
  const double __x_lo,
  double* __sin_hi,
  double* __sin_lo,
  double* __cos_hi,
  double* __cos_lo) noexcept
{
  ::cuda::__internal_fpmp2_sincospi(__x_hi, __x_lo, __sin_hi, __sin_lo, __cos_hi, __cos_lo);
}

_CCCL_FPMP_MATH_DISPATCH_1A_2OUT(sincospi)
_CCCL_FPMP_MATH_DISPATCH_1A_2OUT(high_sincospi)

#endif // _CCCL_FPMP_USE_LIB
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___FP_FPMP_MATH_IMPL_TRIG_H
