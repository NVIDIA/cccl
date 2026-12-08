//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FP_FPMP_IMPL_DIVSQRT_H
#define _CUDA___FP_FPMP_IMPL_DIVSQRT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

/*
    fpmp_impl_divsqrt.h - fpmp2 division, square root and reciprocal square root
    ==================================================================================================
    Per-operation implementation core split out of <cuda/__fp/fpmp_impl.h>. It carries the
    division, square root and reciprocal square root
    for the fpmp2 double-word type, for both the header-only (inline) mode and the library
    (_CCCL_FPMP_USE_LIB) mode. All shared macros, the fp128 vocabulary type, and the __fpmp_*
    error-free-transform primitives live in <cuda/__fp/fpmp_impl.h>, which this header includes.
*/

#include <cuda/__fp/fpmp_impl.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
#ifndef _CCCL_FPMP_USE_LIB
/*
 * --------------------------------------------------------------------
 * Division operations
 * --------------------------------------------------------------------
 */
/* Compute a low-accuracy quotient: the Nagai iteration of __fpmp2_div below, stopped after
the first residual correction and without the closing renormalization. The hi word is the
native quotient estimate and the lo word carries the residual a - b*q divided by b, which
puts the pair in the same precision class as the mid-accuracy quotient for about half the
arithmetic, at the cost of leaving it unnormalized - as the low accuracy level does
throughout. The residual itself is exact: q is within an ulp or two of a_hi/b_hi, so the
subtraction inside the fma cancels without rounding. The lo word is a product that only
the caller's adds consume, so it is formed by __fpmp_mul_rn_nocontract.
*/
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_low_div(
  const _FpType __a_hi,
  const _FpType __a_lo,
  const _FpType __b_hi,
  const _FpType __b_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  const _FpType __r = ::cuda::__fpmp_low_div_seed(__b_hi);
  const _FpType __q = ::cuda::__fpmp_mul_rn(__a_hi, __r);

  _FpType __e = ::cuda::__fpmp_fma_rn(__b_hi, -__q, __a_hi);
  __e         = ::cuda::__fpmp_add_rn(__a_lo, __e);
  __e         = ::cuda::__fpmp_fma_rn(__b_lo, -__q, __e);

  *__res_hi = __q;
  *__res_lo = ::cuda::__fpmp_mul_rn_nocontract(__r, __e);
} // __fpmp2_low_div

/* Compute high-accuracy quotient, using Newton-
Raphson iteration. Derived from: T. Nagai, H. Yoshida, H. Kuroda, Y. Kanada.
Fast Quadruple Precision Arithmetic Library on Parallel Computer SR11000/J2.
In Proceedings of the 8th International Conference on Computational Science,
ICCS '08, Part I, pp. 446-455.
*/
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_div(
  const _FpType __a_hi,
  const _FpType __a_lo,
  const _FpType __b_hi,
  const _FpType __b_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __t_hi, __t_lo;
  _FpType __e, __r;
  __r    = ::cuda::__fpmp_div_seed(__b_hi, __a_hi);
  __t_hi = ::cuda::__fpmp_mul_rn(__a_hi, __r);
  __e    = ::cuda::__fpmp_fma_rn(__b_hi, -__t_hi, __a_hi);
  __t_hi = ::cuda::__fpmp_fma_rn(__r, __e, __t_hi);
  __t_lo = ::cuda::__fpmp_fma_rn(__b_hi, -__t_hi, __a_hi);
  __t_lo = ::cuda::__fpmp_add_rn(__a_lo, __t_lo);
  __t_lo = ::cuda::__fpmp_fma_rn(__b_lo, -__t_hi, __t_lo);
  __e    = ::cuda::__fpmp_mul_rn(__r, __t_lo);
  __t_lo = ::cuda::__fpmp_fma_rn(__b_hi, -__e, __t_lo);
  __t_lo = ::cuda::__fpmp_fma_rn(__r, __t_lo, __e);
  __e    = ::cuda::__fpmp_add_rn(__t_hi, __t_lo);

  *__res_lo = ::cuda::__fpmp_add_rn(__t_hi - __e, __t_lo);
  *__res_hi = __e;
} // __fpmp2_div

/*
 * --------------------------------------------------------------------
 * Accurate Division with Conditional Scaling
 * --------------------------------------------------------------------
 * This implementation handles division when operands are near the
 * denormal range by using branch-free conditional scaling.
 *
 * For division a/b:
 *   - If 'a' is small (near denormal), intermediate computations may
 *     lose precision due to denormal arithmetic
 *   - If 'b' is small, the reciprocal computation is affected
 *   - The result exponent is approximately exp(a) - exp(b)
 *
 * Strategy:
 *   1. Check if either operand is in the "danger zone" (small exponent)
 *   2. Scale the small operand up before division
 *   3. Perform division using the Nagai et al. algorithm
 *   4. Scale the result back
 *
 * The scaling keeps the reciprocal in range at BOTH ends of the exponent axis:
 * small operands near denormal, and large divisors whose reciprocal would
 * otherwise underflow to a denormal and be flushed to zero by FTZ. It costs
 * about 1.5x over the plain Nagai division and is the path taken by
 * fpmp2_accuracy::high; def/low are unaffected.
 *
 * Reference:
 *   Nagai, Yoshida, Kuroda, Kanada (2008). Fast Quadruple Precision
 *   Arithmetic Library on Parallel Computer SR11000/J2.
 *   Conditional scaling adapted from QD library techniques.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_high_div(
  const _FpType __a_hi,
  const _FpType __a_lo,
  const _FpType __b_hi,
  const _FpType __b_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  // Type-specific constants for conditional scaling
  using UintType = ::cuda::std::conditional_t<__fpmp2_is_fp32_v<_FpType>, uint32_t, uint64_t>;

  constexpr int __exp_bits      = __fpmp2_is_fp32_v<_FpType> ? 8 : 11;
  constexpr int __mant_bits     = __fpmp2_is_fp32_v<_FpType> ? 23 : 52;
  constexpr UintType __exp_mask = ((UintType(1) << __exp_bits) - 1) << __mant_bits;

  // Highest biased exponent of a finite normal (all-ones encodes inf/nan).
  constexpr int __exp_max = __fpmp2_is_fp32_v<_FpType> ? 254 : 2046;

  // The reciprocal step (__r = rcp(__sb_hi)) is the fragile part of the Nagai
  // iteration and it fails at BOTH ends of the exponent range:
  //   - divisor too SMALL (exp < low): rcp overflows / the operand is denormal;
  //   - divisor too LARGE (exp > high): rcp underflows to a denormal, which the
  //     GPU flushes to zero under FTZ, collapsing the whole quotient to 0
  //     (e.g. fp32mp2 a/b with b ~ 2^126: 1/b < 2^-126 -> denormal -> 0).
  // We pull the offending operand's exponent back into the safe band with ONE
  // bounded, always-normal power-of-two step (2^+/-K; K = 64 for float, 512 for
  // double). K exceeds the width of each danger zone, so a single step clears
  // it, and both the operand scale and the result-compensation factor stay
  // normal powers of two -- never denormal -- so the fix is itself FTZ-safe.
  // (Full exponent normalization, scaling b_hi into [1,2) with 2^-E_b, would
  //  reintroduce the bug: for b near max, 2^-E_b is denormal and FTZ-flushed.)
  constexpr int __exp_threshold_low  = __fpmp2_is_fp32_v<_FpType> ? 32 : 64;
  constexpr int __exp_threshold_high = __exp_max - __exp_threshold_low;

  // Scale factors (all normal powers of two).
  constexpr _FpType __scale_up   = __fpmp2_is_fp32_v<_FpType> ? _FpType(0x1.0p64f) : _FpType(0x1.0p512);
  constexpr _FpType __scale_down = __fpmp2_is_fp32_v<_FpType> ? _FpType(0x1.0p-64f) : _FpType(0x1.0p-512);

  const UintType __up_bits   = ::cuda::std::bit_cast<UintType>(__scale_up);
  const UintType __down_bits = ::cuda::std::bit_cast<UintType>(__scale_down);
  const UintType __one_bits  = ::cuda::std::bit_cast<UintType>(_FpType(1.0));

  // Extract hi-component exponents.
  const UintType __a_bits = ::cuda::std::bit_cast<UintType>(__a_hi);
  const UintType __b_bits = ::cuda::std::bit_cast<UintType>(__b_hi);
  const int __a_exp       = static_cast<int>((__a_bits & __exp_mask) >> __mant_bits);
  const int __b_exp       = static_cast<int>((__b_bits & __exp_mask) >> __mant_bits);

  // Branch-free up/down masks (-1 = active). "up" and "down" are mutually
  // exclusive: an operand cannot be both too small and too large.
  const int __a_up   = (__a_exp - __exp_threshold_low) >> 31; // a small -> scale up
  const int __a_down = (__exp_threshold_high - __a_exp) >> 31; // a large -> scale down
  const int __b_up   = (__b_exp - __exp_threshold_low) >> 31; // b small -> scale up
  const int __b_down = (__exp_threshold_high - __b_exp) >> 31; // b large -> scale down

  // Operand scale factors: up ? 2^+K : (down ? 2^-K : 1).
  const UintType __scale_a_bits =
    (__up_bits & UintType(__a_up)) | (__down_bits & UintType(__a_down)) | (__one_bits & UintType(~(__a_up | __a_down)));
  const UintType __scale_b_bits =
    (__up_bits & UintType(__b_up)) | (__down_bits & UintType(__b_down)) | (__one_bits & UintType(~(__b_up | __b_down)));
  const _FpType __scale_a = ::cuda::std::bit_cast<_FpType>(__scale_a_bits);
  const _FpType __scale_b = ::cuda::std::bit_cast<_FpType>(__scale_b_bits);

  // Scale operands (exact: power-of-two multiply).
  const _FpType __sa_hi = ::cuda::__fpmp_mul_rn(__a_hi, __scale_a);
  const _FpType __sa_lo = ::cuda::__fpmp_mul_rn(__a_lo, __scale_a);
  const _FpType __sb_hi = ::cuda::__fpmp_mul_rn(__b_hi, __scale_b);
  const _FpType __sb_lo = ::cuda::__fpmp_mul_rn(__b_lo, __scale_b);

  // Perform division on scaled operands using Nagai et al. algorithm
  _FpType __t_hi, __t_lo;
  _FpType __e, __r;
  __r    = ::cuda::__fpmp_div_seed(__sb_hi);
  __t_hi = ::cuda::__fpmp_mul_rn(__sa_hi, __r);
  __e    = ::cuda::__fpmp_fma_rn(__sb_hi, -__t_hi, __sa_hi);
  __t_hi = ::cuda::__fpmp_fma_rn(__r, __e, __t_hi);
  __t_lo = ::cuda::__fpmp_fma_rn(__sb_hi, -__t_hi, __sa_hi);
  __t_lo = ::cuda::__fpmp_add_rn(__sa_lo, __t_lo);
  __t_lo = ::cuda::__fpmp_fma_rn(__sb_lo, -__t_hi, __t_lo);
  __e    = ::cuda::__fpmp_mul_rn(__r, __t_lo);
  __t_lo = ::cuda::__fpmp_fma_rn(__sb_hi, -__e, __t_lo);
  __t_lo = ::cuda::__fpmp_fma_rn(__r, __t_lo, __e);
  __e    = ::cuda::__fpmp_add_rn(__t_hi, __t_lo);

  _FpType __r_hi = __e;
  _FpType __r_lo = ::cuda::__fpmp_add_rn(__t_hi - __e, __t_lo);

  // Undo the operand scaling on the result: a/b = (sa/sb) * (scale_b / scale_a).
  //   inv_scale_a = 1 / scale_a   (a up -> 2^-K, a down -> 2^+K, none -> 1)
  //   times scale_b               (b up -> 2^+K, b down -> 2^-K, none -> 1)
  // Each factor is a normal power of two; their product is exact unless the true
  // quotient itself overflows/underflows (a genuine range result, not an artifact).
  const UintType __inv_scale_a_bits =
    (__down_bits & UintType(__a_up)) | (__up_bits & UintType(__a_down)) | (__one_bits & UintType(~(__a_up | __a_down)));
  const _FpType __inv_scale_a = ::cuda::std::bit_cast<_FpType>(__inv_scale_a_bits);
  const _FpType __final_scale = ::cuda::__fpmp_mul_rn(__inv_scale_a, __scale_b);

  // Scale result back
  __r_hi = ::cuda::__fpmp_mul_rn(__r_hi, __final_scale);
  __r_lo = ::cuda::__fpmp_mul_rn(__r_lo, __final_scale);

  // Final normalization to ensure (hi, lo) invariant after scaling
  *__res_hi = ::cuda::__fpmp_fast_two_sum(__r_hi, __r_lo, __res_lo);
} // __fpmp2_high_div

/*
 * --------------------------------------------------------------------
 * Square root & reciprocal square root operations
 * --------------------------------------------------------------------
 */
/* Compute the reciprocal square root in two Newton steps from the seed r0.

The first step is in single limbs and leaves r within about an ulp of 1 / sqrt(a_hi):
r = r0 (1 + q), q = (1 - a_hi r0^2) / 2. On the binary64 device the seed is good to 2^-20
only, and the step carries the terms up to s0^3 of (1 - s0)^(-1/2), s0 = 1 - a_hi r0^2.

The second step is r + (r / 2) s, s = 1 - a r^2. With r this close, 1 - (a_hi r) r is exact,
and the error of a_hi r, to which the low limb's a_lo r is added, enters s through one fma
(Karp and Markstein, High Precision Division and Square Root, ACM TOMS 23(4), 1997,
equation 4). The correction (r / 2) s is below an ulp of r and is rounded once.

fp32mp2 scales s by the half seed r0 / 2, which is off by the seed's 2^-22: 14 operations
with the seed, 5.9 u^2 on the device (u = 2^-24), against 17 operations and 13 u^2 for the
one-step form. fp64mp2 cannot (2^-20 of the correction is far above u^2 = 2^-106): it
corrects the half seed by q and adds the second-order term (3 / 4) s of the step, 19
operations on the device and 4.9 u^2.
*/
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__fpmp2_rsqrt(const _FpType __a_hi, const _FpType __a_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  const _FpType __one  = static_cast<_FpType>(1.0);
  const _FpType __half = static_cast<_FpType>(0.5);
  const _FpType __r0   = ::cuda::__fpmp_rsqrt_seed(__a_hi);
  const _FpType __h    = ::cuda::__fpmp_mul_rn(__half, __r0);
  const _FpType __t    = ::cuda::__fpmp_mul_rn(__a_hi, __r0);
  _FpType __q          = ::cuda::__fpmp_fma_rn(-__t, __h, __half);
  if constexpr (sizeof(_FpType) == 8)
  {
    // q = s0 (1/2 + (3/8) s0 + (5/16) s0^2) with s0 = 2 q, for the gross seed of the device
    NV_IF_TARGET(NV_IS_DEVICE,
                 (const _FpType __p = ::cuda::__fpmp_fma_rn(
                    __q, ::cuda::__fpmp_fma_rn(__q, static_cast<_FpType>(2.5), static_cast<_FpType>(1.5)), __one);
                  __q = ::cuda::__fpmp_mul_rn(__q, __p);))
  }
  const _FpType __r = ::cuda::__fpmp_fma_rn(__r0, __q, __r0);
  _FpType __e       = ::cuda::__fpmp_mul_rn(__a_hi, __r);
  _FpType __s       = ::cuda::__fpmp_fma_rn(-__e, __r, __one);
  __e               = ::cuda::__fpmp_fma_rn(__a_hi, __r, -__e);
  __e               = ::cuda::__fpmp_fma_rn(__a_lo, __r, __e);
  __s               = ::cuda::__fpmp_fma_rn(-__e, __r, __s);
  if constexpr (sizeof(_FpType) == 8)
  {
    // r / 2 = (r0 / 2) (1 + q), and the step's second-order term
    __s = ::cuda::__fpmp_fma_rn(__s, ::cuda::__fpmp_fma_rn(static_cast<_FpType>(0.75), __s, __q), __s);
  }
  *__res_hi = ::cuda::__fpmp_fast_two_sum(__r, ::cuda::__fpmp_mul_rn(__h, __s), __res_lo);
} // __fpmp2_rsqrt

/* Compute the square root. Newton-Raphson iteration based on equation 4 from a paper by Alan
Karp and Peter Markstein, High Precision Division and Square Root, ACM TOMS, vol. 23, no. 4,
December 1997, pp. 561-589.

y0 = a_hi r is within a few ulps of sqrt(a_hi) for a seed r of the reciprocal square root
(the approximate instruction on the fp32 device), s0 = a_hi - y0^2 is its residual and
h = r / 2 the seed's half reciprocal root. a_lo joins the Newton step, so y is the rounded
root of a_hi + a_lo, which halves the correction. The correction (a_hi - y^2 + a_lo) is then
scaled by the half reciprocal root refined once, h (1 + d), and the pair is normalized.
Against MPFR: 2.5 u^2 max, 0.23 u^2 mean, independent of the seed's accuracy. 13 operations
after the seed.

On the binary64 device the seed is the gross reciprocal square root, good to 2^-20 where the
steps above need 2^-27: y takes one more Newton step before a_lo joins, and the half
reciprocal root takes the second-order term of its refinement, h (1 + d + d^2). 16 operations
after the seed, against 13 and the cost of a correctly rounded reciprocal square root, which
is about as much again, and 2.6 u^2.
*/
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__fpmp2_sqrt(const _FpType __a_hi, const _FpType __a_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  const _FpType __zero = static_cast<_FpType>(0.0);
  const _FpType __half = static_cast<_FpType>(0.5);
  _FpType __r          = ::cuda::__fpmp_rsqrt_seed(__a_hi);
  if (::cuda::__fpmp_is_zero(__a_hi))
  {
    __r = __zero;
  }
  _FpType __y       = ::cuda::__fpmp_mul_rn(__a_hi, __r);
  const _FpType __h = ::cuda::__fpmp_mul_rn(__half, __r);
  _FpType __s       = ::cuda::__fpmp_fma_rn(__y, -__y, __a_hi);
  if constexpr (sizeof(_FpType) == 8)
  {
    NV_IF_TARGET(NV_IS_DEVICE,
                 (__y = ::cuda::__fpmp_fma_rn(__h, __s, __y); __s = ::cuda::__fpmp_fma_rn(__y, -__y, __a_hi);))
  }
  __y         = ::cuda::__fpmp_fma_rn(__h, __s + __a_lo, __y);
  _FpType __d = ::cuda::__fpmp_fma_rn(-__y, __r, static_cast<_FpType>(1.0));
  __s         = ::cuda::__fpmp_fma_rn(__y, -__y, __a_hi);
  if constexpr (sizeof(_FpType) == 8)
  {
    NV_IF_TARGET(NV_IS_DEVICE, (__d = ::cuda::__fpmp_fma_rn(__d, __d, __d);))
  }
  const _FpType __hr = ::cuda::__fpmp_fma_rn(__h, __d, __h);
  const _FpType __e  = ::cuda::__fpmp_add_rn(__s, __a_lo);
  const _FpType __t  = ::cuda::__fpmp_mul_rn(__hr, __e);
  *__res_hi          = ::cuda::__fpmp_fast_two_sum(__y, __t, __res_lo);
} // __fpmp2_sqrt

/*
 * --------------------------------------------------------------------
 * Square root & reciprocal square root, fpmp2_accuracy::high
 * --------------------------------------------------------------------
 * Both kernels are one Newton step from a single-limb seed, in the form of Alan Karp and
 * Peter Markstein, High Precision Division and Square Root, ACM TOMS, vol. 23, no. 4,
 * December 1997, pp. 561-589, with the step's own second-order term added, so that the
 * error of the seed, squared, does not remain in the result.
 *
 * Like the kernels above they take no branch. They expect a positive, finite operand whose
 * high limb is not below 2^-96 (fp32mp2) or 2^-960 (fp64mp2): under that the residual of the
 * square root is subnormal, and the device's seed of a subnormal operand is infinite or
 * inaccurate. They return NaN for a zero, negative, infinite or NaN operand.
 * __fpmp2_high_sqrt_scaled and __fpmp2_high_rsqrt_scaled, which the high types call, add the
 * operands below that range.
 */

/* Compute high-accuracy reciprocal square root. With r the seed and s = 1 - a r^2,
1/sqrt(a) = r (1 - s)^(-1/2) = r + (r/2) s + (3r/8) s^2 + O(s^3). a r is the single-limb
product e and its error, to which the low limb's a_lo r is added before both enter s.
Within 2.9 u^2 on the host and 4.2 u^2 on the device (fp32mp2, u = 2^-24), against 4.7 u^2
and 5.9 u^2 for __fpmp2_rsqrt, at 18 against 14 operations.
*/
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__fpmp2_high_rsqrt(const _FpType __a_hi, const _FpType __a_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  const _FpType __r    = ::cuda::__fpmp_rsqrt_rn(__a_hi);
  _FpType __e          = ::cuda::__fpmp_mul_rn(__a_hi, __r);
  _FpType __s          = ::cuda::__fpmp_fma_rn(__e, -__r, static_cast<_FpType>(1.0));
  __e                  = ::cuda::__fpmp_fma_rn(__a_hi, __r, -__e);
  __e                  = ::cuda::__fpmp_fma_rn(__a_lo, __r, __e);
  __s                  = ::cuda::__fpmp_fma_rn(__e, -__r, __s);
  const _FpType __h    = ::cuda::__fpmp_mul_rn(static_cast<_FpType>(0.5), __r);
  const _FpType __z_hi = ::cuda::__fpmp_mul_rn(__h, __s);
  _FpType __z_lo       = ::cuda::__fpmp_fma_rn(__h, __s, -__z_hi);
  // The second-order term (3r/8) s^2 = (3/4) s z.
  __z_lo            = ::cuda::__fpmp_fma_rn(::cuda::__fpmp_mul_rn(static_cast<_FpType>(0.75), __s), __z_hi, __z_lo);
  const _FpType __t = ::cuda::__fpmp_add_rn(__r, __z_hi);
  _FpType __u       = ::cuda::__fpmp_add_rn(::cuda::__fpmp_sub_rn(__r, __t), __z_hi);
  __u               = ::cuda::__fpmp_add_rn(__u, __z_lo);

  *__res_hi = ::cuda::__fpmp_fast_two_sum(__t, __u, __res_lo);
} // __fpmp2_high_rsqrt

/* Compute high-accuracy square root. With y ~ sqrt(a_hi) and e = a - y^2,
sqrt(a) = y + t - t^2 / (2y) + O(t^3),  t = e / (2y).  t is the product of e and the seed
h ~ 1 / (2y), corrected by h times the remainder a - (y + t)^2, so that the accuracy of h
does not enter. y is the correctly rounded root of a_hi but for operands next to a rounding
boundary, which makes s = a_hi - y^2 exact.
*/
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__fpmp2_high_sqrt(const _FpType __a_hi, const _FpType __a_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  _FpType __h;
  const _FpType __y = ::cuda::__fpmp_sqrt_seed(__a_hi, &__h);
  const _FpType __s = ::cuda::__fpmp_fma_rn(-__y, __y, __a_hi);
  const _FpType __e = ::cuda::__fpmp_add_rn(__s, __a_lo);
  const _FpType __t = ::cuda::__fpmp_mul_rn(__h, __e);
  if constexpr (sizeof(_FpType) == 4)
  {
    /* fp32mp2: the remainder is s - 2 y t + a_lo - t^2, whose first sum is rounded once (it
     * is about -a_lo), and the correction joins t before the pair is formed, which rounds a
     * t of more than half an ulp of y once more. Against MPFR, on the host and on the device:
     * 1.26 u^2 max, 0.15 u^2 mean, against 2.5 u^2 and 0.23 u^2 for __fpmp2_sqrt, at 19
     * against 16 operations. Carrying the rounding error of e and adding t to y before the
     * correction (the fp64mp2 branch) reaches 0.5 u^2 at 24 operations. */
    _FpType __rem          = ::cuda::__fpmp_fma_rn(-::cuda::__fpmp_add_rn(__y, __y), __t, __s);
    __rem                  = ::cuda::__fpmp_add_rn(__rem, __a_lo);
    __rem                  = ::cuda::__fpmp_fma_rn(-__t, __t, __rem);
    const _FpType __t_corr = ::cuda::__fpmp_add_rn(__t, ::cuda::__fpmp_mul_rn(__h, __rem));
    *__res_hi              = ::cuda::__fpmp_fast_two_sum(__y, __t_corr, __res_lo);
  }
  else
  {
    /* fp64mp2: the device's seed is a few ulps from the root, so t is added to y with its
     * rounding error kept, and the remainder is formed from e and its own rounding error:
     * 0.5 u^2 on the host and 1.9 u^2 on the device. */
    const _FpType __e_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_sub_rn(__s, __e), __a_lo);
    _FpType __t_lo       = ::cuda::__fpmp_fma_rn(-::cuda::__fpmp_add_rn(__y, __y), __t, __e);
    __t_lo               = ::cuda::__fpmp_add_rn(__t_lo, __e_lo);
    __t_lo               = ::cuda::__fpmp_fma_rn(-__t, __t, __t_lo);
    __t_lo               = ::cuda::__fpmp_mul_rn(__h, __t_lo);
    const _FpType __r    = ::cuda::__fpmp_add_rn(__y, __t);
    _FpType __u          = ::cuda::__fpmp_add_rn(::cuda::__fpmp_sub_rn(__y, __r), __t);
    __u                  = ::cuda::__fpmp_add_rn(__u, __t_lo);
    *__res_hi            = ::cuda::__fpmp_fast_two_sum(__r, __u, __res_lo);
  }
} // __fpmp2_high_sqrt

#else // _CCCL_FPMP_USE_LIB

// -- fp32 (single precision) built-in declarations --
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_div(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_mid_div(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_low_div(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_high_div(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp32mp2_sqrt(const float __a_hi, const float __a_lo, float* __res_hi, float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp32mp2_rsqrt(const float __a_hi, const float __a_lo, float* __res_hi, float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp32mp2_high_sqrt(const float __a_hi, const float __a_lo, float* __res_hi, float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp32mp2_high_rsqrt(const float __a_hi, const float __a_lo, float* __res_hi, float* __res_lo) noexcept;

// -- fp64 (double precision) built-in declarations --
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_div(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_mid_div(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_low_div(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_high_div(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp64mp2_sqrt(const double __a_hi, const double __a_lo, double* __res_hi, double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp64mp2_rsqrt(const double __a_hi, const double __a_lo, double* __res_hi, double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp64mp2_high_sqrt(const double __a_hi, const double __a_lo, double* __res_hi, double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp64mp2_high_rsqrt(const double __a_hi, const double __a_lo, double* __res_hi, double* __res_lo) noexcept;

// -- type-generic template declarations (dispatch to fp32/fp64) --
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_div(
  const _Tp __a_hi, const _Tp __a_lo, const _Tp __b_hi, const _Tp __b_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_div(
  const _Tp __a_hi, const _Tp __a_lo, const _Tp __b_hi, const _Tp __b_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_div(
  const _Tp __a_hi, const _Tp __a_lo, const _Tp __b_hi, const _Tp __b_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_div(
  const _Tp __a_hi, const _Tp __a_lo, const _Tp __b_hi, const _Tp __b_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_sqrt(const _Tp __a_hi, const _Tp __a_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_rsqrt(const _Tp __a_hi, const _Tp __a_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_high_sqrt(const _Tp __a_hi, const _Tp __a_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_high_rsqrt(const _Tp __a_hi, const _Tp __a_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;

// -- fp32 template specializations --
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_div<float>(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_div(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_div<float>(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_mid_div(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_div<float>(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_low_div(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_div<float>(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_high_div(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_sqrt<float>(const float __a_hi, const float __a_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_sqrt(__a_hi, __a_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_rsqrt<float>(const float __a_hi, const float __a_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_rsqrt(__a_hi, __a_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_high_sqrt<float>(const float __a_hi, const float __a_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_high_sqrt(__a_hi, __a_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_high_rsqrt<float>(const float __a_hi, const float __a_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_high_rsqrt(__a_hi, __a_lo, __res_hi, __res_lo);
}

// -- fp64 template specializations --
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_div<double>(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_div(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_div<double>(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_mid_div(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_div<double>(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_low_div(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_div<double>(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_high_div(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_sqrt<double>(const double __a_hi, const double __a_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_sqrt(__a_hi, __a_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_rsqrt<double>(const double __a_hi, const double __a_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_rsqrt(__a_hi, __a_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_high_sqrt<double>(const double __a_hi, const double __a_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_high_sqrt(__a_hi, __a_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_high_rsqrt<double>(const double __a_hi, const double __a_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_high_rsqrt(__a_hi, __a_lo, __res_hi, __res_lo);
}

#endif // _CCCL_FPMP_USE_LIB

/*
 * --------------------------------------------------------------------
 * Square root & reciprocal square root of the fpmp2_accuracy::high types
 * --------------------------------------------------------------------
 * The high kernels with the operands below their range added. An operand whose high limb is
 * under 2^-96 (fp32mp2) or 2^-960 (fp64mp2) in magnitude, a subnormal one included, is scaled
 * by 2^64 or 2^256, and the kernel's result by the reciprocal of the root of that factor
 * (sqrt) or by the root (rsqrt). All of that is exact, so such an operand gets the accuracy of
 * the kernel. A negative one
 * gives NaN, like any other negative operand. sqrt(0) is the zero operand itself and
 * rsqrt(0) is NaN; a zero high limb with a NaN or infinite low limb gives NaN.
 *
 * The kernel runs on the operand as it is, and again on the scaled one if the operand is
 * tiny. On a GPU that test and branch cost the fp32mp2 sqrt 5 to 10 % and rsqrt 10 to 16 % of
 * the throughput of a loop of nothing but the call; the fp64mp2 sqrt loses nothing, as the
 * test replaces the one for zero its seed had. Selecting the scale factors ahead of a single
 * kernel run costs 15 to 20 %.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__fpmp2_high_sqrt_scaled(const _FpType __a_hi, const _FpType __a_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  ::cuda::__fpmp2_high_sqrt(__a_hi, __a_lo, __res_hi, __res_lo);
  if (::cuda::__fpmp_sqrt_is_tiny(__a_hi))
  {
    const _FpType __zero = static_cast<_FpType>(0.0);
    const _FpType __up   = static_cast<_FpType>(sizeof(_FpType) == 4 ? 0x1p+64 : 0x1p+256);
    const _FpType __down = static_cast<_FpType>(sizeof(_FpType) == 4 ? 0x1p-32 : 0x1p-128);
    _FpType __r_hi, __r_lo;
    // The fused multiply-add takes a subnormal operand as it is under --use_fast_math too, where
    // the device compares one equal to zero: the test for zero is on the scaled high limb.
    const _FpType __s_hi = ::cuda::__fpmp_fma_rn(__a_hi, __up, -__zero);
    ::cuda::__fpmp2_high_sqrt(__s_hi, ::cuda::__fpmp_fma_rn(__a_lo, __up, -__zero), &__r_hi, &__r_lo);
    // A zero operand returns itself. |lo| * 0 is +0, which leaves the sign of a zero high limb,
    // or NaN for a NaN or infinite low limb, which makes both limbs NaN.
    const bool __is_zero    = ::cuda::__fpmp_is_zero(__s_hi);
    const _FpType __lo_zero = ::cuda::__fpmp_mul_rn(::cuda::__fpmp_internal_fabs(__a_lo), __zero);
    *__res_hi = __is_zero ? ::cuda::__fpmp_sub_rn(__a_hi, __lo_zero) : ::cuda::__fpmp_mul_rn(__r_hi, __down);
    *__res_lo = __is_zero ? ::cuda::__fpmp_mul_rn(__a_lo, __zero) : ::cuda::__fpmp_mul_rn(__r_lo, __down);
  }
} // __fpmp2_high_sqrt_scaled

template <typename _FpType>
_CCCL_FPMP_CORE_API void
__fpmp2_high_rsqrt_scaled(const _FpType __a_hi, const _FpType __a_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  ::cuda::__fpmp2_high_rsqrt(__a_hi, __a_lo, __res_hi, __res_lo);
  // The fp64mp2 kernel needs no scaling: its seed takes a subnormal operand, and nothing else
  // in it depends on the magnitude of the operand.
  if constexpr (sizeof(_FpType) == 4)
  {
    if (::cuda::__fpmp_sqrt_is_tiny(__a_hi))
    {
      const _FpType __zero = static_cast<_FpType>(0.0);
      const _FpType __up   = static_cast<_FpType>(0x1p+64);
      const _FpType __down = static_cast<_FpType>(0x1p+32);
      _FpType __r_hi, __r_lo;
      ::cuda::__fpmp2_high_rsqrt(
        ::cuda::__fpmp_fma_rn(__a_hi, __up, -__zero), ::cuda::__fpmp_fma_rn(__a_lo, __up, -__zero), &__r_hi, &__r_lo);
      *__res_hi = ::cuda::__fpmp_mul_rn(__r_hi, __down);
      *__res_lo = ::cuda::__fpmp_mul_rn(__r_lo, __down);
    }
  }
} // __fpmp2_high_rsqrt_scaled

// a / c for a scalar c that one limb holds exactly: the low and default divisions without
// the term that multiplies the divisor's zero low limb, which for finite operands leaves
// the value unchanged up to the sign of a zero low limb. high keeps the scaled division.
template <fpmp2_accuracy _Acc, typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE void __fpmp2_div_limb(
  const _FpType __a_hi, const _FpType __a_lo, const _FpType __c, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  if constexpr (_Acc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_div(__a_hi, __a_lo, __c, _FpType{0}, __res_hi, __res_lo);
  }
  else
  {
    const _FpType __r =
      (_Acc == fpmp2_accuracy::low) ? ::cuda::__fpmp_low_div_seed(__c) : ::cuda::__fpmp_div_seed(__c, __a_hi);
    _FpType __t_hi = ::cuda::__fpmp_mul_rn(__a_hi, __r);
    _FpType __e    = ::cuda::__fpmp_fma_rn(__c, -__t_hi, __a_hi);
    if constexpr (_Acc == fpmp2_accuracy::low)
    {
      *__res_hi = __t_hi;
      *__res_lo = ::cuda::__fpmp_mul_rn_nocontract(__r, ::cuda::__fpmp_add_rn(__a_lo, __e));
    }
    else
    {
      __t_hi         = ::cuda::__fpmp_fma_rn(__r, __e, __t_hi);
      _FpType __t_lo = ::cuda::__fpmp_fma_rn(__c, -__t_hi, __a_hi);
      __t_lo         = ::cuda::__fpmp_add_rn(__a_lo, __t_lo);
      __e            = ::cuda::__fpmp_mul_rn(__r, __t_lo);
      __t_lo         = ::cuda::__fpmp_fma_rn(__c, -__e, __t_lo);
      __t_lo         = ::cuda::__fpmp_fma_rn(__r, __t_lo, __e);
      __e            = ::cuda::__fpmp_add_rn(__t_hi, __t_lo);
      *__res_lo      = ::cuda::__fpmp_add_rn(::cuda::__fpmp_sub_rn(__t_hi, __e), __t_lo);
      *__res_hi      = __e;
    }
  }
}
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___FP_FPMP_IMPL_DIVSQRT_H
