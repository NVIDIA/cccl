//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FP_FPEMU_LIB_H
#define _CUDA___FP_FPEMU_LIB_H

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header
/**
 * @file fpemu_lib.h
 * @brief Core function APIs for FPEMU floating point scalar emulation library
 *
 * This header provides the core function APIs for the FPEMU library for emulating
 * IEEE-754 double precision floating point scalar operations. It defines:
 *
 * - Arithmetic operation APIs (add, multiply, divide, etc)
 * - Comparison operation APIs (equals, less than, etc)
 * - Conversion operation APIs (float/double conversions)
 * - Special function APIs (sqrt, fma, mad, dot, cmul, etc)
 *
 * Built-in naming convention (packed __fpbits64):
 *   __fp64emu_<op>_<rm>            — correctly rounded, full IEEE-754 range
 *   __fp64emu_high_<op>_<rm>   — same as above, explicitly named
 *   __fp64emu_mid_<op>_<rm>        — up to 1-2 least significant mantissa bits of error,
 *                                        limited INF, NaN and subnormal support
 *   __fp64emu_low_<op>_<rm>       — up to half mantissa bits lost,
 *                                        limited INF, NaN and subnormal support
 *
 * Built-in naming convention (unpacked __fpbits64_unpacked):
 *   __fp64emu_unpacked_<op>_<rm>            — correctly rounded, full IEEE-754 range
 *   __fp64emu_unpacked_high_<op>_<rm>   — same as above, explicitly named
 *   __fp64emu_unpacked_mid_<op>_<rm>        — up to 1-2 least significant mantissa bits of error,
 *                                                  limited INF, NaN and subnormal support
 *   __fp64emu_unpacked_low_<op>_<rm>       — up to half mantissa bits lost,
 *                                                  limited INF, NaN and subnormal support
 *
 * where <op> is the operation (dadd, dmul, dsub, ddiv, dsqrt, fma, mad, dot, cmul)
 * and <rm> is the rounding mode (rn, rz, ru, rd).
 *
 * The APIs are designed to work across both host and device code through
 * appropriate decorators and provide bit-exact results matching hardware
 * floating point units.
 */

#include <cuda/__fp/fpemu_impl.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
/*
// Comparison operations
*/
/**
 * @brief Comparison API APIs for 64-bit Floating-Point Operations
 *
 * This section provides a set of comparison functions for 64-bit floating-point values (__fpbits64)
 * that follow IEEE-754 floating-point comparison rules. These functions are fundamental building blocks
 * used throughout the library for implementing various mathematical operations and are particularly
 * important for range checking, conditional operations, and validation of input parameters.
 *
 * The comparison functions handle all special cases properly:
 * - NaN comparisons (always return false for equality/inequality)
 * - Infinities
 * - Zero values (both +0 and -0)
 *
 * Available comparison operations:
 * - __fp64emu_cmp_eq: Equality comparison (x == y)
 * - __fp64emu_cmp_ne: Inequality comparison (x != y)
 * - __fp64emu_cmp_le: Less than or equal comparison (x <= y)
 * - __fp64emu_cmp_lt: Less than comparison (x < y)
 * - __fp64emu_cmp_ge: Greater than or equal comparison (x >= y)
 * - __fp64emu_cmp_gt: Greater than comparison (x > y)
 *
 */
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_cmp_eq(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_cmp_ne(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_cmp_le(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_cmp_lt(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_cmp_ge(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_cmp_gt(__fpbits64 __x, __fpbits64 __y) noexcept;

/*
// Conversion operations
*/
/**
 * @brief Conversion functions from 64-bit floating-point to double-precision floating-point
 *
 * This group of functions converts a 64-bit floating-point value (__fpbits64) to a double-precision
 * floating-point value (double). The conversion follows IEEE-754 floating-point conversion rules.
 *
 * Functions:
 * - __fp64emu_to_double: Convert from __fpbits64 to double
 * - __fp64emu_from_double: Convert from double to __fpbits64
 * - __fp64emu_to_float: Convert from __fpbits64 to float
 * - __fp64emu_from_float: Convert from float to __fpbits64
 * - __fp64emu_to_int: Convert from __fpbits64 to int32_t
 *
 */
_CCCL_FPEMU_BUILTIN_DECL double __fp64emu_to_double(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_from_double(double __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL float __fp64emu_to_float(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_from_float(float __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_from_int(int32_t __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_from_uint(uint32_t __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_from_ll(int64_t __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_from_ull(uint64_t __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL uint64_t __fp64emu_fpbits64_cast_ull(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ull_cast_fpbits64(uint64_t __x) noexcept;

/**
 * @brief Conversion functions from 64-bit floating-point to 32-bit integer
 *
 * This group of functions converts a 64-bit floating-point value (__fpbits64) to a 32-bit integer (int32_t)
 * by different rounding modes. The conversion follows IEEE-754 floating-point to integer conversion rules.
 *
 * Functions:
 * - __fp64emu_to_int_rn: Convert with round-to-nearest rounding
 * - __fp64emu_to_int_rz: Convert with round-toward-zero rounding
 * - __fp64emu_to_int_ru: Convert with round-toward-positive-infinity rounding
 * - __fp64emu_to_int_rd: Convert with round-toward-negative-infinity rounding
 *
 */
_CCCL_FPEMU_BUILTIN_DECL int32_t __fp64emu_to_int_rn(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL int32_t __fp64emu_to_int_rz(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL int32_t __fp64emu_to_int_ru(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL int32_t __fp64emu_to_int_rd(__fpbits64 __x) noexcept;

/**
 * @brief Conversion functions from 64-bit floating-point to unsigned 32-bit integer
 *
 * This group of functions converts a 64-bit floating-point value (__fpbits64) to an unsigned 32-bit integer (uint32_t)
 * by different rounding modes. The conversion follows IEEE-754 floating-point to integer conversion rules.
 *
 * Functions:
 * - __fp64emu_to_uint_rn: Convert with round-to-nearest rounding
 * - __fp64emu_to_uint_rz: Convert with round-toward-zero rounding
 * - __fp64emu_to_uint_ru: Convert with round-toward-positive-infinity rounding
 * - __fp64emu_to_uint_rd: Convert with round-toward-negative-infinity rounding
 *
 */
_CCCL_FPEMU_BUILTIN_DECL uint32_t __fp64emu_to_uint_rn(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL uint32_t __fp64emu_to_uint_rz(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL uint32_t __fp64emu_to_uint_ru(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL uint32_t __fp64emu_to_uint_rd(__fpbits64 __x) noexcept;

/**
 * @brief Conversion functions from 64-bit floating-point to 64-bit integer
 *
 * This group of functions converts a 64-bit floating-point value (__fpbits64) to a 64-bit integer (int64_t)
 * by different rounding modes. The conversion follows IEEE-754 floating-point to integer conversion rules.
 *
 * Functions:
 * - __fp64emu_to_ll_rn: Convert with round-to-nearest rounding
 * - __fp64emu_to_ll_rz: Convert with round-toward-zero rounding
 * - __fp64emu_to_ll_ru: Convert with round-toward-positive-infinity rounding
 * - __fp64emu_to_ll_rd: Convert with round-toward-negative-infinity rounding
 *
 */
_CCCL_FPEMU_BUILTIN_DECL int64_t __fp64emu_to_ll_rn(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL int64_t __fp64emu_to_ll_rz(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL int64_t __fp64emu_to_ll_ru(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL int64_t __fp64emu_to_ll_rd(__fpbits64 __x) noexcept;

/**
 * @brief Conversion functions from 64-bit floating-point to unsigned 64-bit integer
 *
 * This group of functions converts a 64-bit floating-point value (__fpbits64) to an unsigned 64-bit integer (uint64_t)
 * by different rounding modes. The conversion follows IEEE-754 floating-point to integer conversion rules.
 *
 * Functions:
 * - __fp64emu_to_ull_rn: Convert with round-to-nearest rounding
 * - __fp64emu_to_ull_rz: Convert with round-toward-zero rounding
 * - __fp64emu_to_ull_ru: Convert with round-toward-positive-infinity rounding
 * - __fp64emu_to_ull_rd: Convert with round-toward-negative-infinity rounding
 *
 */
_CCCL_FPEMU_BUILTIN_DECL uint64_t __fp64emu_to_ull_rn(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL uint64_t __fp64emu_to_ull_rz(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL uint64_t __fp64emu_to_ull_ru(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL uint64_t __fp64emu_to_ull_rd(__fpbits64 __x) noexcept;

/**
 * @brief Double-precision floating-point addition kernels
 *
 * Collection of addition kernels with different accuracy, range, and rounding modes:
 * - Accuracy: cr (correct rounding), ha (high accuracy), la (low accuracy)
 * - Range: full (IEEE-754), finite (no inf/NaN), normal (no inf/NaN/subnormals)
 * - Rounding: rn (nearest), rz (zero), ru (up), rd (down)
 *
 * Each kernel takes two __fpbits64 operands and returns their sum as __fpbits64.
 * The default kernel __fp64emu_dadd_rn uses correct rounding and full IEEE range.
 */
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dadd_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dadd_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dadd_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dadd_rd(__fpbits64 __x, __fpbits64 __y) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_dadd_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dadd_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dadd_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dadd_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dadd_rd(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dadd_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dadd_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dadd_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dadd_rd(__fpbits64 __x, __fpbits64 __y) noexcept;

/**
 * Collection of multiplication kernels with different accuracy, range, and rounding modes:
 * - Accuracy: cr (correct rounding), ha (high accuracy), la (low accuracy)
 * - Range: full (IEEE-754), finite (no inf/NaN), normal (no inf/NaN/subnormals)
 * - Rounding: rn (nearest), rz (zero), ru (up), rd (down)
 *
 * Each kernel takes two __fpbits64 operands and returns their product as __fpbits64.
 * The default kernel __fp64emu_dmul_rn uses correct rounding and full IEEE range.
 */
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dmul_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dmul_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dmul_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dmul_rd(__fpbits64 __x, __fpbits64 __y) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_dmul_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dmul_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dmul_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dmul_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dmul_rd(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dmul_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dmul_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dmul_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dmul_rd(__fpbits64 __x, __fpbits64 __y) noexcept;

/**
 * Collection of subtraction kernels with different accuracy, range, and rounding modes:
 * - Accuracy: cr (correct rounding), ha (high accuracy), la (low accuracy)
 * - Range: full (IEEE-754), finite (no inf/NaN), normal (no inf/NaN/subnormals)
 * - Rounding: rn (nearest), rz (zero), ru (up), rd (down)
 *
 * Each kernel takes two __fpbits64 operands and returns their difference (x-y) as __fpbits64.
 * The default kernel __fp64emu_dsub_rn uses correct rounding and full IEEE range.
 */
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsub_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsub_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsub_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsub_rd(__fpbits64 __x, __fpbits64 __y) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_dsub_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dsub_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dsub_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dsub_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dsub_rd(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dsub_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dsub_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dsub_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dsub_rd(__fpbits64 __x, __fpbits64 __y) noexcept;

// Negate
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_neg(__fpbits64 __x) noexcept;

/**
 * Collection of division kernels with different accuracy, range, and rounding modes:
 * - Accuracy: cr (correct rounding), ha (high accuracy), la (low accuracy)
 * - Range: full (IEEE-754), finite (no inf/NaN), normal (no inf/NaN subnormals)
 * - Rounding: rn (nearest), rz (zero), ru (up), rd (down)
 *
 * Each kernel takes two __fpbits64 operands and returns their quotient as __fpbits64.
 * The default kernel __fp64emu_ddiv_rn uses correct rounding and full IEEE range.
 */
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_rz(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_ru(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_ddiv_rd(__fpbits64 __x, __fpbits64 __y) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_ddiv_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_ddiv_rn(__fpbits64 __x, __fpbits64 __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_ddiv_rn(__fpbits64 __x, __fpbits64 __y) noexcept;

/**
 * Collection of sqrt kernels with different accuracy, range, and rounding modes:
 * - Accuracy: cr (correct rounding), ha (high accuracy), la (low accuracy)
 * - Range: full (IEEE-754), finite (no inf/NaN), normal (no inf/NaN subnormals)
 * - Rounding: rn (nearest), rz (zero), ru (up), rd (down)
 *
 * Each kernel takes one __fpbits64 operand and returns its square root as __fpbits64.
 * The default kernel __fp64emu_dsqrt_rn uses correct rounding and full IEEE range.
 */
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_rn(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_rz(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_ru(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_dsqrt_rd(__fpbits64 __x) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_dsqrt_rn(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_dsqrt_rn(__fpbits64 __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_dsqrt_rn(__fpbits64 __x) noexcept;

/**
 * Collection of fused multiply-add (FMA) kernels with different accuracy, range, and rounding modes:
 * - Accuracy: cr (correct rounding), ha (high accuracy), la (low accuracy)
 * - Range: full (IEEE-754), finite (no inf/NaN), normal (no inf/NaN/subnormals)
 * - Rounding: rn (nearest), rz (zero), ru (up), rd (down)
 *
 * Each kernel takes three __fpbits64 operands and returns (x*y)+z as __fpbits64.
 * The default kernel __fp64emu_fma_rn uses correct rounding and full IEEE range.
 */
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_rz(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_ru(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_fma_rd(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_fma_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_rz(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_ru(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_fma_rd(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_rz(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_ru(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_fma_rd(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;

/*
 * Collection of MAD kernels with different accuracy, range, and rounding modes:
 * - Accuracy: cr (correct rounding), ha (high accuracy), la (low accuracy)
 * - Range: full (IEEE-754), finite (no inf/NaN), normal (no inf/NaN/subnormals)
 * - Rounding: rn (nearest), rz (zero), ru (up), rd (down)
 *
 * Each kernel takes three __fpbits64 operands and returns (x*y)+z as __fpbits64.
 * The default kernel __fp64emu_mad_rn uses correct rounding and full IEEE range.
 */
// Custom accuracy built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mad_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_high_mad_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_mid_mad_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_low_mad_rn(__fpbits64 __x, __fpbits64 __y, __fpbits64 __z) noexcept;

/**
 * Collection of dot product kernels with default and specific accuracy, range, and rounding mode:
 * - Accuracy: ha (high accuracy)
 * - Range: normal (no inf/NaN/subnormals)
 * - Rounding: rn (nearest)
 *
 * Each kernel takes four __fpbits64 operands and returns their dot product as __fpbits64.
 * The default kernel __fp64emu_dot_rn uses correct rounding and full IEEE range.
 */
// Custom accuracy built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64
__fp64emu_dot_rn(__fpbits64 __x1, __fpbits64 __y1, __fpbits64 __x2, __fpbits64 __y2) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64
__fp64emu_high_dot_rn(__fpbits64 __x1, __fpbits64 __y1, __fpbits64 __x2, __fpbits64 __y2) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64
__fp64emu_mid_dot_rn(__fpbits64 __x1, __fpbits64 __y1, __fpbits64 __x2, __fpbits64 __y2) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64
__fp64emu_low_dot_rn(__fpbits64 __x1, __fpbits64 __y1, __fpbits64 __x2, __fpbits64 __y2) noexcept;

/**
 * Collection of complex multiplication kernels with default and specific accuracy, range, and rounding mode:
 * - Accuracy: ha (high accuracy)
 * - Range: normal (no inf/NaN/subnormals)
 * - Rounding: rn (nearest)
 *
 * Each kernel takes five __fpbits64 operands and returns the product of the two complex numbers as __fpbits64.
 * The default kernel __fp64emu_cmul_rn uses correct rounding and full IEEE range.
 */
// Custom accuracy built-ins
_CCCL_FPEMU_BUILTIN_DECL void __fp64emu_cmul_rn(
  __fpbits64 __x_re,
  __fpbits64 __x_im,
  __fpbits64 __y_re,
  __fpbits64 __y_im,
  __fpbits64& __r_re,
  __fpbits64& __r_im) noexcept;
_CCCL_FPEMU_BUILTIN_DECL void __fp64emu_high_cmul_rn(
  __fpbits64 __x_re,
  __fpbits64 __x_im,
  __fpbits64 __y_re,
  __fpbits64 __y_im,
  __fpbits64& __r_re,
  __fpbits64& __r_im) noexcept;
_CCCL_FPEMU_BUILTIN_DECL void __fp64emu_mid_cmul_rn(
  __fpbits64 __x_re,
  __fpbits64 __x_im,
  __fpbits64 __y_re,
  __fpbits64 __y_im,
  __fpbits64& __r_re,
  __fpbits64& __r_im) noexcept;
_CCCL_FPEMU_BUILTIN_DECL void __fp64emu_low_cmul_rn(
  __fpbits64 __x_re,
  __fpbits64 __x_im,
  __fpbits64 __y_re,
  __fpbits64 __y_im,
  __fpbits64& __r_re,
  __fpbits64& __r_im) noexcept;

// Unpack (exact, method/rounding-independent)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpack(__fpbits64 __a) noexcept;
// Packs (per rounding mode)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_pack_rn(__fpbits64_unpacked __a) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_pack_rz(__fpbits64_unpacked __a) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_pack_ru(__fpbits64_unpacked __a) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64 __fp64emu_pack_rd(__fpbits64_unpacked __a) noexcept;
// Conversions to other types
_CCCL_FPEMU_BUILTIN_DECL int32_t __fp64emu_unpacked_to_int(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL uint32_t __fp64emu_unpacked_to_uint(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL int64_t __fp64emu_unpacked_to_ll(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL uint64_t __fp64emu_unpacked_to_ull(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL float __fp64emu_unpacked_to_float(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL double __fp64emu_unpacked_to_double(__fpbits64_unpacked __x) noexcept;
// Custom accuracy built-ins
_CCCL_FPEMU_BUILTIN_DECL double __fp64emu_unpacked_high_to_double(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL double __fp64emu_unpacked_mid_to_double(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL double __fp64emu_unpacked_low_to_double(__fpbits64_unpacked __x) noexcept;
// Conversions from other types
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_from_int(int32_t __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_from_uint(uint32_t __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_from_ll(int64_t __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_from_ull(uint64_t __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_from_float(float __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_from_double(double __x) noexcept;
// Custom accuracy built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_high_from_double(double __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_mid_from_double(double __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_low_from_double(double __x) noexcept;
// Casts
_CCCL_FPEMU_BUILTIN_DECL uint64_t __fp64emu_unpacked_fpbits64_cast_ull(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_ull_cast_fpbits64(uint64_t __x) noexcept;
// Comparisons
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_unpacked_cmp_eq(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_unpacked_cmp_ne(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_unpacked_cmp_le(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_unpacked_cmp_lt(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_unpacked_cmp_gt(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL bool __fp64emu_unpacked_cmp_ge(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
// Negate
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_neg(__fpbits64_unpacked __x) noexcept;
// Add
//  IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_dadd(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_dadd(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_dadd(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_dadd(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
// Mul
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_dmul(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_dmul(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_dmul(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_dmul(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
// Sub
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_dsub(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_dsub(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_dsub(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_dsub(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
// Div
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_ddiv(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_ddiv(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_ddiv(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_ddiv(__fpbits64_unpacked __x, __fpbits64_unpacked __y) noexcept;
// Sqrt
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_dsqrt(__fpbits64_unpacked __x) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_high_dsqrt(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_mid_dsqrt(__fpbits64_unpacked __x) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_low_dsqrt(__fpbits64_unpacked __x) noexcept;
// Fma
// IEEE-754 compliant built-ins
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_fma(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept;
// Custom accuracy built-ins (accurate = IEEE-754 compliant)
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_fma(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_fma(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_fma(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept;
// Mad
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mad(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_high_mad(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_mid_mad(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked
__fp64emu_unpacked_low_mad(__fpbits64_unpacked __x, __fpbits64_unpacked __y, __fpbits64_unpacked __z) noexcept;
// Dot
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_dot(
  __fpbits64_unpacked __x1, __fpbits64_unpacked __y1, __fpbits64_unpacked __x2, __fpbits64_unpacked __y2) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_high_dot(
  __fpbits64_unpacked __x1, __fpbits64_unpacked __y1, __fpbits64_unpacked __x2, __fpbits64_unpacked __y2) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_mid_dot(
  __fpbits64_unpacked __x1, __fpbits64_unpacked __y1, __fpbits64_unpacked __x2, __fpbits64_unpacked __y2) noexcept;
_CCCL_FPEMU_BUILTIN_DECL __fpbits64_unpacked __fp64emu_unpacked_low_dot(
  __fpbits64_unpacked __x1, __fpbits64_unpacked __y1, __fpbits64_unpacked __x2, __fpbits64_unpacked __y2) noexcept;
// Cmul
_CCCL_FPEMU_BUILTIN_DECL void __fp64emu_unpacked_cmul(
  __fpbits64_unpacked __x_re,
  __fpbits64_unpacked __x_im,
  __fpbits64_unpacked __y_re,
  __fpbits64_unpacked __y_im,
  __fpbits64_unpacked& __r_re,
  __fpbits64_unpacked& __r_im) noexcept;
_CCCL_FPEMU_BUILTIN_DECL void __fp64emu_unpacked_high_cmul(
  __fpbits64_unpacked __x_re,
  __fpbits64_unpacked __x_im,
  __fpbits64_unpacked __y_re,
  __fpbits64_unpacked __y_im,
  __fpbits64_unpacked& __r_re,
  __fpbits64_unpacked& __r_im) noexcept;
_CCCL_FPEMU_BUILTIN_DECL void __fp64emu_unpacked_mid_cmul(
  __fpbits64_unpacked __x_re,
  __fpbits64_unpacked __x_im,
  __fpbits64_unpacked __y_re,
  __fpbits64_unpacked __y_im,
  __fpbits64_unpacked& __r_re,
  __fpbits64_unpacked& __r_im) noexcept;
_CCCL_FPEMU_BUILTIN_DECL void __fp64emu_unpacked_low_cmul(
  __fpbits64_unpacked __x_re,
  __fpbits64_unpacked __x_im,
  __fpbits64_unpacked __y_re,
  __fpbits64_unpacked __y_im,
  __fpbits64_unpacked& __r_re,
  __fpbits64_unpacked& __r_im) noexcept;
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___FP_FPEMU_LIB_H
