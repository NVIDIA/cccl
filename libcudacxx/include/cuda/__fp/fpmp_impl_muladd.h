//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FP_FPMP_IMPL_MULADD_H
#define _CUDA___FP_FPMP_IMPL_MULADD_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

/*
    fpmp_impl_muladd.h - fpmp2 addition, subtraction, accumulate, multiply, renormalize, fma/mad and negation
    ==================================================================================================
    Per-operation implementation core split out of <cuda/__fp/fpmp_impl.h>. It carries the
    addition, subtraction, accumulate, multiply, renormalize, fma/mad and negation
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
 * Re-normalization operations
 * --------------------------------------------------------------------
 */
// Renormalize a multi-precision (double-float) number
// to ensure that the hi and lo parts are non-overlapping
// This is useful for fast mode to ensure that the result is accurate
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__fpmp2_renormalize(const _FpType __x_hi, const _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  *__res_hi = ::cuda::__fpmp_fast_two_sum(__x_hi, __x_lo, __res_lo);
}

/*
 * --------------------------------------------------------------------
 * Addition operations
 * --------------------------------------------------------------------
 */
/*
 * Fast addition operation
 * This is a simple addition operation with no normalization.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_low_add(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __r_hi, __r_lo;

  // Add high parts using general 2-Sum (no magnitude assumption)
  __r_hi = ::cuda::__fpmp_two_sum(__x_hi, __y_hi, &__r_lo);
  // Add low parts
  __r_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__x_lo, __y_lo), __r_lo);

  *__res_hi = __r_hi;
  *__res_lo = __r_lo;
} // __fpmp2_low_add

/*
 * Dekker addition operation
 * This is classic split and error accumulation addition operation with normalization.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_add(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __r_lo_refine;
  _FpType __r_hi, __r_lo;

  // Add high parts using general 2-Sum (no magnitude assumption)
  __r_hi = ::cuda::__fpmp_two_sum(__x_hi, __y_hi, &__r_lo);
  // Add low parts
  __r_lo_refine = ::cuda::__fpmp_add_rn(::cuda::__fpmp_add_rn(__x_lo, __y_lo), __r_lo);
  // Normalize:
  *__res_hi = ::cuda::__fpmp_fast_two_sum(__r_hi, __r_lo_refine, __res_lo);
} // __fpmp2_add

/*
 * FPAN-style accurate addition (compile-time selectable normalization strategy)
 * Optimized for instruction-level parallelism with branch-free structure.
 * Algorithm:
 *   (s_h, s_l) = TwoSum(a_hi, b_hi)   // Level 1 (parallel)
 *   (t_h, t_l) = TwoSum(a_lo, b_lo)   // Level 1 (parallel)
 *   c = s_l + t_h                      // Level 2: merge middle terms
 *   (v_h, v_l) = Fast2Sum(s_h, c)      // Level 3: normalize
 *   w = t_l + v_l                      // Level 4: absorb error
 *   (r_h, r_l) = Fast2Sum(v_h, w)      // Level 5: final normalize
 *
 * Total: 20 ops, Critical path: 14 ops (vs Thall's 17 ops sequential)
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __internal_nv_fpmp2_add_fpan(
  const _FpType __a_hi,
  const _FpType __a_lo,
  const _FpType __b_hi,
  const _FpType __b_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  // Level 1: Two independent 2Sums - can execute in parallel
  // Inline two_sum for a_hi + b_hi to help compiler see independence
  _FpType __s_h = ::cuda::__fpmp_add_rn(__a_hi, __b_hi);
  _FpType __s_a = ::cuda::__fpmp_sub_rn(__s_h, __b_hi);
  _FpType __s_b = ::cuda::__fpmp_sub_rn(__s_h, __s_a);

  // Inline two_sum for a_lo + b_lo (parallel with above)
  _FpType __t_h = ::cuda::__fpmp_add_rn(__a_lo, __b_lo);
  _FpType __t_a = ::cuda::__fpmp_sub_rn(__t_h, __b_lo);
  _FpType __t_b = ::cuda::__fpmp_sub_rn(__t_h, __t_a);

  // Complete the error calculations (can interleave)
  _FpType __s_da = ::cuda::__fpmp_sub_rn(__a_hi, __s_a);
  _FpType __s_db = ::cuda::__fpmp_sub_rn(__b_hi, __s_b);
  _FpType __s_l  = ::cuda::__fpmp_add_rn(__s_da, __s_db);

  _FpType __t_da = ::cuda::__fpmp_sub_rn(__a_lo, __t_a);
  _FpType __t_db = ::cuda::__fpmp_sub_rn(__b_lo, __t_b);
  _FpType __t_l  = ::cuda::__fpmp_add_rn(__t_da, __t_db);

  // Level 2: Merge middle terms
  _FpType __c = ::cuda::__fpmp_add_rn(__s_l, __t_h);

  // Level 3: First normalization (Fast2Sum since |s_h| >= |c| typically)
  _FpType __v_h   = ::cuda::__fpmp_add_rn(__s_h, __c);
  _FpType __v_tmp = ::cuda::__fpmp_sub_rn(__v_h, __s_h);
  _FpType __v_l   = ::cuda::__fpmp_sub_rn(__c, __v_tmp);

  // Level 4: Absorb remaining error
  _FpType __w = ::cuda::__fpmp_add_rn(__t_l, __v_l);

  // Level 5: Final normalization
  *__res_hi       = ::cuda::__fpmp_add_rn(__v_h, __w);
  _FpType __r_tmp = ::cuda::__fpmp_sub_rn(*__res_hi, __v_h);
  *__res_lo       = ::cuda::__fpmp_sub_rn(__w, __r_tmp);
} // __fpmp2_add_fpan

template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_high_add(
  const _FpType __a_hi,
  const _FpType __a_lo,
  const _FpType __b_hi,
  const _FpType __b_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  ::cuda::__internal_nv_fpmp2_add_fpan(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}

/*
 * --------------------------------------------------------------------
 * Subtraction operations
 * --------------------------------------------------------------------
 */
/*
 * Fast subtraction operation
 * This is a simple subtraction operation with no normalization.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_low_sub(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  ::cuda::__fpmp2_low_add(__x_hi, __x_lo, -__y_hi, -__y_lo, __res_hi, __res_lo);
}
/*
 * Classic split and error accumulation subtraction operation
 * This is a Dekker subtraction operation with normalization.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_sub(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  ::cuda::__fpmp2_add(__x_hi, __x_lo, -__y_hi, -__y_lo, __res_hi, __res_lo);
}
/*
 * Thall accurate subtraction operation
 * This implementation is based on: Andrew Thall, Extended-Precision
 * Floating-Point Numbers for GPU Computation. Retrieved on 7/12/2011
 * from http://andrewthall.org/papers/df64_qf128.pdf.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_high_sub(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  ::cuda::__fpmp2_high_add(__x_hi, __x_lo, -__y_hi, -__y_lo, __res_hi, __res_lo);
}

/*
 * --------------------------------------------------------------------
 * Accumulate operations (single-component addition to multi-precision)
 * --------------------------------------------------------------------
 * These functions efficiently accumulate a single-precision value into
 * a multi-precision (hi, lo) pair. More efficient than full mp2+mp2
 * addition since only one 2Sum is needed (the contribution has lo=0).
 *
 * Algorithm (Dekker-style):
 *   (new_hi, err) = 2Sum(acc_hi, c)      // Add c to high part
 *   new_lo = acc_lo + err                 // Accumulate error into low part
 *   (res_hi, res_lo) = Fast2Sum(new_hi, new_lo)  // Normalize
 *
 * This saves ~6 operations vs full addition (no 2Sum for low parts).
 */

/*
 * Fast accumulate: no final normalization
 * Result may have overlapping hi/lo components until renormalized.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_low_acc(const _FpType __c, _FpType* __acc_hi, _FpType* __acc_lo) noexcept
{
  _FpType __err;
  // Add c to high part with error capture
  _FpType __new_hi = ::cuda::__fpmp_two_sum(*__acc_hi, __c, &__err);
  // Accumulate error into low part (no normalization)
  *__acc_hi = __new_hi;
  *__acc_lo = ::cuda::__fpmp_add_rn(*__acc_lo, __err);
}

/*
 * Default accumulate: Dekker-style with normalization
 * Result is properly normalized (non-overlapping hi/lo).
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_acc(const _FpType __c, _FpType* __acc_hi, _FpType* __acc_lo) noexcept
{
  _FpType __err;
  // Add c to high part with error capture
  _FpType __new_hi = ::cuda::__fpmp_two_sum(*__acc_hi, __c, &__err);
  // Combine error with existing low part
  _FpType __new_lo = ::cuda::__fpmp_add_rn(*__acc_lo, __err);
  // Normalize result
  *__acc_hi = ::cuda::__fpmp_fast_two_sum(__new_hi, __new_lo, __acc_lo);
}

/*
 * Accurate accumulate: the default accumulate already attains the 2u^2 bound of DWPlusFP
 * for every operand pair, and a second Fast2Sum of its normalized result returns it unchanged.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_high_acc(const _FpType __c, _FpType* __acc_hi, _FpType* __acc_lo) noexcept
{
  ::cuda::__fpmp2_acc(__c, __acc_hi, __acc_lo);
}

/*
 * --------------------------------------------------------------------
 * Multiplication operations
 * --------------------------------------------------------------------
 */
/*
 * Fast multiplication operation
 * This is a simple multiplication operation with no normalization.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_low_mul(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __t_hi = ::cuda::__fpmp_mul_rn(__x_hi, __y_hi);
  _FpType __t_lo = ::cuda::__fpmp_fma_rn(__x_hi, __y_hi, -__t_hi);
  __t_lo         = ::cuda::__fpmp_fma_rn(__x_lo, __y_lo, __t_lo);
  __t_lo         = ::cuda::__fpmp_fma_rn(__x_hi, __y_lo, __t_lo);
  __t_lo         = ::cuda::__fpmp_fma_rn(__x_lo, __y_hi, __t_lo);

  *__res_hi = __t_hi;
  *__res_lo = __t_lo;
} // __fpmp2_low_mul

/*
 * Default multiplication, 8 operations: the cross terms are summed by one fma off the path
 * of the exact residual of x_hi * y_hi, and x_lo * y_lo is dropped. In a chain of products
 * x_lo arrives last and enters only that fma, so the dependent latency is that of a Fast2Sum
 * plus one fma and one add. To first order the relative error is below 6u^2; it measures
 * 5.0u^2 at most, as Algorithm 10 of Joldes, Muller & Popescu (2017) does.
 */
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_mul(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __c_lo;
  const _FpType __c_hi = ::cuda::__fpmp_two_mult_fma(__x_hi, __y_hi, &__c_lo);
  const _FpType __s    = ::cuda::__fpmp_fma_rn(__x_lo, __y_hi, ::cuda::__fpmp_mul_rn(__x_hi, __y_lo));
  *__res_hi            = ::cuda::__fpmp_fast_two_sum(__c_hi, ::cuda::__fpmp_add_rn(__c_lo, __s), __res_lo);
} // __fpmp2_mul

/* Compute fused multiply-add x*y+z, 13 operations, no normalization.
    The main term is exact:
      x_hi*y_hi = p + q  (two_mult_fma)
      p + z_hi  = s + t  (two_sum)
    so x_hi*y_hi + z_hi = s + (t + q), and s is the high limb. The cross terms and z_lo are
    summed by three fmas, smallest term first, off the path of q and t, and join their sum
    last. Rounding x_hi*y_hi + z_hi once with a hardware fma for the high limb would only
    move up to an ulp of the product between the limbs, for three more operations. Where
    p and z_hi cancel, s is zero and the low limb carries the whole result.
*/
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_low_fma(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  const _FpType __z_hi,
  const _FpType __z_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __q, __t;
  const _FpType __p = ::cuda::__fpmp_two_mult_fma(__x_hi, __y_hi, &__q);
  const _FpType __s = ::cuda::__fpmp_two_sum(__p, __z_hi, &__t);

  _FpType __r_lo = ::cuda::__fpmp_fma_rn(__x_lo, __y_lo, __z_lo);
  __r_lo         = ::cuda::__fpmp_fma_rn(__x_hi, __y_lo, __r_lo);
  __r_lo         = ::cuda::__fpmp_fma_rn(__x_lo, __y_hi, __r_lo);

  *__res_hi = __s;
  *__res_lo = ::cuda::__fpmp_add_rn(__r_lo, ::cuda::__fpmp_add_rn(__q, __t));
} // __fpmp2_low_fma

/* Compute fused multiply-add x*y+z, 16 operations: __fpmp2_low_fma with the closing
    normalization, so that both return the same value. Against the 19 operations of the form
    that takes the high limb from a hardware fma, the largest error is lower by a few percent
    and the mean error by one to three percent.
*/
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_fma(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  const _FpType __z_hi,
  const _FpType __z_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __r_hi, __r_lo;
  ::cuda::__fpmp2_low_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, &__r_hi, &__r_lo);

  // Normalize
  *__res_hi = ::cuda::__fpmp_fast_two_sum(__r_hi, __r_lo, __res_lo);
} // __fpmp2_fma

/* Compute accurate fused multiply-add: x*y+z
    Uses hardware FMA for the high limb (single rounding), then recovers
    its error via the Boldo-Muller EFT:
      x_hi*y_hi = p + q  (exact, via two_mult_fma)
      p + z_hi  = s + t  (exact, via two_sum)
      => error  = (s - r_hi) + t + q
    where (s - r_hi) is exact by the Boldo-Muller theorem. Unlike
    __fpmp2_fma, the cross terms are computed exactly via two_mult_fma
    and accumulated with two_sum error tracking. This avoids precision
    loss when cross terms are of similar magnitude to r_lo (e.g.
    catastrophic cancellation in the main term).
*/
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_high_fma(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  const _FpType __z_hi,
  const _FpType __z_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __r_hi = ::cuda::__fpmp_fma_rn(__x_hi, __y_hi, __z_hi);

  _FpType __q;
  _FpType __p = ::cuda::__fpmp_two_mult_fma(__x_hi, __y_hi, &__q);
  _FpType __t;
  _FpType __s    = ::cuda::__fpmp_two_sum(__p, __z_hi, &__t);
  _FpType __r_lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_sub_rn(__s, __r_hi), ::cuda::__fpmp_add_rn(__t, __q));

  _FpType __c1_lo;
  _FpType __c1_hi = ::cuda::__fpmp_two_mult_fma(__x_hi, __y_lo, &__c1_lo);

  _FpType __c2_lo;
  _FpType __c2_hi = ::cuda::__fpmp_two_mult_fma(__x_lo, __y_hi, &__c2_lo);

  _FpType __cross_err;
  _FpType __cross = ::cuda::__fpmp_two_sum(__c1_hi, __c2_hi, &__cross_err);

  _FpType __acc_err;
  __r_lo = ::cuda::__fpmp_two_sum(__r_lo, __cross, &__acc_err);

  _FpType __residual =
    ::cuda::__fpmp_add_rn(__acc_err, ::cuda::__fpmp_add_rn(__cross_err, ::cuda::__fpmp_add_rn(__c1_lo, __c2_lo)));
  __residual = ::cuda::__fpmp_fma_rn(__x_lo, __y_lo, __residual);
  __residual = ::cuda::__fpmp_add_rn(__residual, __z_lo);

  __r_lo = ::cuda::__fpmp_add_rn(__r_lo, __residual);

  *__res_hi = ::cuda::__fpmp_fast_two_sum(__r_hi, __r_lo, __res_lo);
} // __fpmp2_high_fma

/*
 * --------------------------------------------------------------------
 * Fused multiply-add with rounding operations
 * --------------------------------------------------------------------
 */
// multiply-add at the default level: the fma kernel, which sums the terms of a fast product
// followed by the default addition in as many operations and a better order
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_mad(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  const _FpType __z_hi,
  const _FpType __z_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  ::cuda::__fpmp2_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}

// multiply-add fast: the fast fma kernel, as many operations as a fast product followed by a
// fast addition
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_low_mad(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  const _FpType __z_hi,
  const _FpType __z_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  ::cuda::__fpmp2_low_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}

// multiply-add accurate (default mul + accurate add)
template <typename _FpType>
_CCCL_FPMP_CORE_API void __fpmp2_high_mad(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  const _FpType __z_hi,
  const _FpType __z_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __t_hi, __t_lo;
  ::cuda::__fpmp2_mul(__x_hi, __x_lo, __y_hi, __y_lo, &__t_hi, &__t_lo);
  ::cuda::__fpmp2_high_add(__t_hi, __t_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}

/*
 * --------------------------------------------------------------------
 * Negation operations
 * --------------------------------------------------------------------
 */
// negation
template <typename _FpType>
_CCCL_FPMP_CORE_API void
__fpmp2_neg(const _FpType __x_hi, const _FpType __x_lo, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  *__res_hi = -__x_hi;
  *__res_lo = -__x_lo;
}

#else // _CCCL_FPMP_USE_LIB

// -- fp32 (single precision) built-in declarations --
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_add(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_mid_add(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_low_add(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_high_add(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_sub(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_mid_sub(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_low_sub(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_high_sub(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_acc(const float __c, float* __acc_hi, float* __acc_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_mid_acc(const float __c, float* __acc_hi, float* __acc_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_low_acc(const float __c, float* __acc_hi, float* __acc_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_high_acc(const float __c, float* __acc_hi, float* __acc_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_mul(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_mid_mul(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_low_mul(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp32mp2_renormalize(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_mad(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_mid_mad(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_low_mad(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_high_mad(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_fma(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_mid_fma(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_low_fma(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp32mp2_high_fma(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp32mp2_neg(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept;

// -- fp64 (double precision) built-in declarations --
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_add(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_mid_add(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_low_add(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_high_add(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_sub(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_mid_sub(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_low_sub(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_high_sub(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_acc(const double __c, double* __acc_hi, double* __acc_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_mid_acc(const double __c, double* __acc_hi, double* __acc_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_low_acc(const double __c, double* __acc_hi, double* __acc_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_high_acc(const double __c, double* __acc_hi, double* __acc_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_mul(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_mid_mul(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_low_mul(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp64mp2_renormalize(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_mad(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_mid_mad(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_low_mad(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_high_mad(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_fma(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_mid_fma(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_low_fma(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void __fp64mp2_high_fma(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept;
_CCCL_FPMP_BUILTIN_DECL void
__fp64mp2_neg(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept;

// -- type-generic template declarations (dispatch to fp32/fp64) --
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_add(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_add(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_add(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_add(
  const _Tp __a_hi, const _Tp __a_lo, const _Tp __b_hi, const _Tp __b_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_sub(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_sub(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_sub(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_sub(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_acc(const _Tp __c, _Tp* __acc_hi, _Tp* __acc_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_acc(const _Tp __c, _Tp* __acc_hi, _Tp* __acc_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_acc(const _Tp __c, _Tp* __acc_hi, _Tp* __acc_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_acc(const _Tp __c, _Tp* __acc_hi, _Tp* __acc_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mul(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_mul(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_mul(
  const _Tp __x_hi, const _Tp __x_lo, const _Tp __y_hi, const _Tp __y_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_renormalize(const _Tp __x_hi, const _Tp __x_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mad(
  const _Tp __x_hi,
  const _Tp __x_lo,
  const _Tp __y_hi,
  const _Tp __y_lo,
  const _Tp __z_hi,
  const _Tp __z_lo,
  _Tp* __res_hi,
  _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_mad(
  const _Tp __x_hi,
  const _Tp __x_lo,
  const _Tp __y_hi,
  const _Tp __y_lo,
  const _Tp __z_hi,
  const _Tp __z_lo,
  _Tp* __res_hi,
  _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_mad(
  const _Tp __x_hi,
  const _Tp __x_lo,
  const _Tp __y_hi,
  const _Tp __y_lo,
  const _Tp __z_hi,
  const _Tp __z_lo,
  _Tp* __res_hi,
  _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_mad(
  const _Tp __x_hi,
  const _Tp __x_lo,
  const _Tp __y_hi,
  const _Tp __y_lo,
  const _Tp __z_hi,
  const _Tp __z_lo,
  _Tp* __res_hi,
  _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_fma(
  const _Tp __x_hi,
  const _Tp __x_lo,
  const _Tp __y_hi,
  const _Tp __y_lo,
  const _Tp __z_hi,
  const _Tp __z_lo,
  _Tp* __res_hi,
  _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_fma(
  const _Tp __x_hi,
  const _Tp __x_lo,
  const _Tp __y_hi,
  const _Tp __y_lo,
  const _Tp __z_hi,
  const _Tp __z_lo,
  _Tp* __res_hi,
  _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_fma(
  const _Tp __x_hi,
  const _Tp __x_lo,
  const _Tp __y_hi,
  const _Tp __y_lo,
  const _Tp __z_hi,
  const _Tp __z_lo,
  _Tp* __res_hi,
  _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_fma(
  const _Tp __x_hi,
  const _Tp __x_lo,
  const _Tp __y_hi,
  const _Tp __y_lo,
  const _Tp __z_hi,
  const _Tp __z_lo,
  _Tp* __res_hi,
  _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_fma_exp(
  const _Tp __x_hi,
  const _Tp __x_lo,
  const _Tp __y_hi,
  const _Tp __y_lo,
  const _Tp __z_hi,
  const _Tp __z_lo,
  _Tp* __res_hi,
  _Tp* __res_lo) noexcept;
template <typename _Tp>
_CCCL_HOST_DEVICE_API inline void __fpmp2_neg(const _Tp __x_hi, const _Tp __x_lo, _Tp* __res_hi, _Tp* __res_lo) noexcept;

// -- fp32 template specializations --
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_add<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_add(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_add<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_mid_add(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_add<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_low_add(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_add<float>(
  const float __a_hi,
  const float __a_lo,
  const float __b_hi,
  const float __b_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_high_add(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_sub<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_sub(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_sub<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_mid_sub(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_sub<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_low_sub(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_sub<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_high_sub(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_acc<float>(const float __c, float* __acc_hi, float* __acc_lo) noexcept
{
  ::cuda::__fp32mp2_acc(__c, __acc_hi, __acc_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_acc<float>(const float __c, float* __acc_hi, float* __acc_lo) noexcept
{
  ::cuda::__fp32mp2_mid_acc(__c, __acc_hi, __acc_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_acc<float>(const float __c, float* __acc_hi, float* __acc_lo) noexcept
{
  ::cuda::__fp32mp2_low_acc(__c, __acc_hi, __acc_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_acc<float>(const float __c, float* __acc_hi, float* __acc_lo) noexcept
{
  ::cuda::__fp32mp2_high_acc(__c, __acc_hi, __acc_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mul<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_mul(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_mul<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_mid_mul(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_mul<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_low_mul(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_renormalize<float>(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_renormalize(__x_hi, __x_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mad<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_mad(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_mad<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_mid_mad(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_mad<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_low_mad(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_mad<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_high_mad(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_fma<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_fma<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_mid_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_fma<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_low_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_fma<float>(
  const float __x_hi,
  const float __x_lo,
  const float __y_hi,
  const float __y_lo,
  const float __z_hi,
  const float __z_lo,
  float* __res_hi,
  float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_high_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_neg<float>(const float __x_hi, const float __x_lo, float* __res_hi, float* __res_lo) noexcept
{
  ::cuda::__fp32mp2_neg(__x_hi, __x_lo, __res_hi, __res_lo);
}

// -- fp64 template specializations --
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_add<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_add(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_add<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_mid_add(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_add<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_low_add(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_add<double>(
  const double __a_hi,
  const double __a_lo,
  const double __b_hi,
  const double __b_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_high_add(__a_hi, __a_lo, __b_hi, __b_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_sub<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_sub(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_sub<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_mid_sub(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_sub<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_low_sub(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_sub<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_high_sub(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_acc<double>(const double __c, double* __acc_hi, double* __acc_lo) noexcept
{
  ::cuda::__fp64mp2_acc(__c, __acc_hi, __acc_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_acc<double>(const double __c, double* __acc_hi, double* __acc_lo) noexcept
{
  ::cuda::__fp64mp2_mid_acc(__c, __acc_hi, __acc_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_acc<double>(const double __c, double* __acc_hi, double* __acc_lo) noexcept
{
  ::cuda::__fp64mp2_low_acc(__c, __acc_hi, __acc_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_acc<double>(const double __c, double* __acc_hi, double* __acc_lo) noexcept
{
  ::cuda::__fp64mp2_high_acc(__c, __acc_hi, __acc_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mul<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_mul(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_mul<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_mid_mul(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_mul<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_low_mul(__x_hi, __x_lo, __y_hi, __y_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_renormalize<double>(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_renormalize(__x_hi, __x_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mad<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_mad(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_mad<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_mid_mad(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_mad<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_low_mad(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_mad<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_high_mad(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_fma<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_mid_fma<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_mid_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_low_fma<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_low_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void __fpmp2_high_fma<double>(
  const double __x_hi,
  const double __x_lo,
  const double __y_hi,
  const double __y_lo,
  const double __z_hi,
  const double __z_lo,
  double* __res_hi,
  double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_high_fma(__x_hi, __x_lo, __y_hi, __y_lo, __z_hi, __z_lo, __res_hi, __res_lo);
}
template <>
_CCCL_HOST_DEVICE_API inline void
__fpmp2_neg<double>(const double __x_hi, const double __x_lo, double* __res_hi, double* __res_lo) noexcept
{
  ::cuda::__fp64mp2_neg(__x_hi, __x_lo, __res_hi, __res_lo);
}

#endif // _CCCL_FPMP_USE_LIB

// Pair x = (x_hi, x_lo) with a scalar c that one limb holds exactly. Built only from
// primitives and operations available in both the inline and the library mode.

// x + c. DWPlusFP (Joldes, Muller & Popescu 2017, Algorithm 4): relative error at most
// 2u^2 for every operand pair, cancellation included. Its value equals that of the pair
// addition at every level with (c, 0) as the second operand, up to the sign of a zero
// low limb; low skips the closing renormalization.
template <fpmp2_accuracy _Acc, typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE void __fpmp2_add_limb(
  const _FpType __x_hi, const _FpType __x_lo, const _FpType __c, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  _FpType __hi = __x_hi;
  _FpType __lo = __x_lo;
  if constexpr (_Acc == fpmp2_accuracy::low)
  {
    ::cuda::__fpmp2_low_acc(__c, &__hi, &__lo);
  }
  else
  {
    ::cuda::__fpmp2_acc(__c, &__hi, &__lo);
  }
  *__res_hi = __hi;
  *__res_lo = __lo;
}

// x + m * y for a scalar m whose products with the limbs of y are exact, as they are for a
// multiplier of 0, +-1 or any other power of two. The pair addition of each level, operation
// for operation, with the multiplier folded into its 2Sums and, at low and mid, into the sum
// of the low limbs: the product is never formed and costs nothing. The result is that of the
// addition at that level for the operands x and (m * y_hi, m * y_lo), bit for bit. With
// m == 1 that is x + y, with m == -1 it is x - y, and with m == 0 it is x, which mid and
// high renormalize. The very top of the range is excepted: the 2Sum here overflows an
// intermediate where m * y_hi is the largest finite number in magnitude, and the one of the
// addition where x_hi is, so for such operands one result is not finite where the other is.
template <fpmp2_accuracy _Acc, typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE void __fpmp2_add_scaled(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  const _FpType __m,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __s_lo;
  const _FpType __s_hi = ::cuda::__fpmp_two_sum_scaled(__x_hi, __y_hi, __m, &__s_lo);
  if constexpr (_Acc == fpmp2_accuracy::high)
  {
    // As in __internal_nv_fpmp2_add_fpan: a second 2Sum for the low limbs, then two
    // normalizations, each after one addition.
    _FpType __t_lo;
    const _FpType __t_hi = ::cuda::__fpmp_two_sum_scaled(__x_lo, __y_lo, __m, &__t_lo);
    _FpType __v_lo;
    const _FpType __v_hi = ::cuda::__fpmp_fast_two_sum(__s_hi, ::cuda::__fpmp_add_rn(__s_lo, __t_hi), &__v_lo);
    *__res_hi            = ::cuda::__fpmp_fast_two_sum(__v_hi, ::cuda::__fpmp_add_rn(__t_lo, __v_lo), __res_lo);
  }
  else
  {
    // As in __fpmp2_low_add and __fpmp2_add: the low limbs in one rounded sum.
    const _FpType __lo = ::cuda::__fpmp_add_rn(::cuda::__fpmp_fma_rn(__y_lo, __m, __x_lo), __s_lo);
    if constexpr (_Acc == fpmp2_accuracy::low)
    {
      *__res_hi = __s_hi;
      *__res_lo = __lo;
    }
    else
    {
      *__res_hi = ::cuda::__fpmp_fast_two_sum(__s_hi, __lo, __res_lo);
    }
  }
}

// x * c, 6 operations. With x_hi and c scaled into [1, 2), |x_lo * c + residual| < 4u, so
// the one fma rounds by at most 2u^2: relative error below 2u^2 to first order. low skips
// the renormalization; mid and high are the same code. (Algorithm 7 of Joldes, Muller &
// Popescu 2017 measures at most 1.5u^2 but takes 10 operations, one more than the pair
// product at high.)
template <fpmp2_accuracy _Acc, typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE void __fpmp2_mul_limb(
  const _FpType __x_hi, const _FpType __x_lo, const _FpType __c, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  _FpType __p_lo;
  const _FpType __p_hi = ::cuda::__fpmp_two_mult_fma(__x_hi, __c, &__p_lo);
  const _FpType __lo   = ::cuda::__fpmp_fma_rn(__x_lo, __c, __p_lo);
  if constexpr (_Acc == fpmp2_accuracy::low)
  {
    *__res_hi = __p_hi;
    *__res_lo = __lo;
  }
  else
  {
    *__res_hi = ::cuda::__fpmp_fast_two_sum(__p_hi, __lo, __res_lo);
  }
}

// x * m for a scalar m whose products with the limbs of x are exact, as they are for a
// multiplier of 0, +-1 or any other power of two: the two products and nothing else, 2
// operations at every level where the product above takes 3 at low and 6 otherwise. Nothing
// is rounded and nothing is renormalized. For those multipliers the limbs keep the relation
// they have: a normalized pair stays normalized, and one whose hi is hi + lo rounded, as
// after any operation at mid or high, gets the bits of the product above at every level. Any
// other pair is left as it is, where that product renormalizes it at mid and high: one with
// overlapping limbs, and a normalized one on the half-ulp tie that rounds away from hi. A
// multiplier that is not a power of two can have exact products too, as 1.5 has with limbs
// that are short enough, and can then leave the limbs of a normalized pair overlapping by
// less than a bit.
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE void __fpmp2_scale_exact(
  const _FpType __x_hi, const _FpType __x_lo, const _FpType __m, _FpType* __res_hi, _FpType* __res_lo) noexcept
{
  *__res_hi = ::cuda::__fpmp_mul_rn(__x_hi, __m);
  *__res_lo = ::cuda::__fpmp_mul_rn(__x_lo, __m);
}

// Pair product at high accuracy, 9 operations: x_lo * y_lo and the cross terms, smallest
// first, summed by two fmas off the residual's path, then added to it. Nothing is dropped,
// and to first order the relative error is below 5u^2; it measures 4.0u^2 at most (3.5u^2
// for squares) against 5.0u^2 for the default product.
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE void __fpmp2_high_mul(
  const _FpType __x_hi,
  const _FpType __x_lo,
  const _FpType __y_hi,
  const _FpType __y_lo,
  _FpType* __res_hi,
  _FpType* __res_lo) noexcept
{
  _FpType __c_lo;
  const _FpType __c_hi = ::cuda::__fpmp_two_mult_fma(__x_hi, __y_hi, &__c_lo);
  const _FpType __s =
    ::cuda::__fpmp_fma_rn(__x_hi, __y_lo, ::cuda::__fpmp_fma_rn(__x_lo, __y_hi, ::cuda::__fpmp_mul_rn(__x_lo, __y_lo)));
  *__res_hi = ::cuda::__fpmp_fast_two_sum(__c_hi, ::cuda::__fpmp_add_rn(__c_lo, __s), __res_lo);
}
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___FP_FPMP_IMPL_MULADD_H
