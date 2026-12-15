//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FP_FPMP_H
#define _CUDA___FP_FPMP_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header
/*
    fpmp.h - Multi-Precision Floating-Point Types and Core Operations (double-float / double-double)
    ======================================================================================================
    This header defines the primary public types and core operations for multi-component floating-point
    arithmetic using pairs of IEEE-754 floating-point values. It supports both "double-float" (fp32mp2)
    and "double-double" (fp64mp2) representations and can be used from both CPU and GPU (CUDA) code.

    Example:
    - Code:        https://github.com/NVIDIA/cccl/blob/main/examples/cudax/fp/fpmp.cu
    - Walkthrough: https://github.com/NVIDIA/cccl/blob/main/examples/cudax/fp/README_fpmp.md

    Linkage note:
    - In header mode (default, CCCL_FPMP_INLINE=1), built-in entry points are defined as inline/static.
    - In library mode (CCCL_FPMP_LIB=1), built-in entry points are provided by a
      separately compiled object/library, while the C++ API remains header-based.

    Supported Formats:
    -------------------------------------------------------------------------
    - Double-Float (fp32mp2): Pairs of single-precision floats (2×32-bit), representing 48 contiguous significand bits.
   Arithmetic accuracy is algorithm/method dependent. Ideal for consumer GPUs where FP64
   performance is limited (often 1/32 of FP32 throughput).
    - Double-Double (fp64mp2): Pairs of double-precision floats (2×64-bit), representing 106 contiguous significand
   bits. Arithmetic accuracy is algorithm/method dependent (between IEEE-754 double and binary128). For both formats,
   full contiguous precision requires an exponent where the high component does not overflow and the low component
   remains normal.

    Key Features:
    -------------------------------------------------------------------------
    - Data Types
        - fp32mp2 : Double-float type using two single-precision floats (hi, lo), representing a number as the
   unevaluated sum hi + lo.
        - fpmp2<FpType, fpmp2_accuracy> : C++ class template providing operator overloading and type safety.
          * FpType=float for double-float, FpType=double for double-double.

    - Operations Supported
        * Conversion: Safe conversion from/to double, float, int32_t, uint32_t, int64_t, uint64_t.
        * Normalization: Ensures the two-float representation maintains strict ordering and non-overlapping components.
        * Basic Arithmetic: Addition, subtraction, multiplication, negation, and division for double-float.
        * Accuracy-Explicit Arithmetic: Free functions add<m>, sub<m>, add_scaled<m>, mul<m>, div<m>, fma<m>,
          mad<m> that override the arithmetic method for a single operation without changing the type.
        * Exact Scaling: for a multiplier k of 0, +-1 or another power of two, add_scaled(x, y, k) is
          x + k * y at the cost of x + y, and scale_exact(x, k) is k * x in two operations; a multiplier
          known only at run time can stand for a branch.
        * Advanced: Square root, reciprocal square root, fused multiply-add (FMA), multiply-add (MAD).
        * Utility: Renormalization, error-aware summation and multiplication with or without FMA.
        * Error-Free Transformations: two_sum, fast_two_sum, two_prod, two_sum_scaled and fast_two_fma take
          limbs and return one rounded operation together with its rounding error, as a pair.
        * Comparison: Supports all common relational operators (==, !=, <, <=, >, >=).
        * Atomic Operations: Supports atomic addition and subtraction on multi-precision floating point numbers (CUDA
   only).
        * Warp Shuffle: Overloads of CUDA's __shfl_sync family for fpmp2 pairs (CUDA only, header-only,
          declared in this header; not exposed as library ABI symbols).
        * GPU & Host Compatibility: All operations and members are decorated for both device and host use.

    - Implementation Aspects
        * Header-based C++ API with optional library-provided built-in symbols (see linkage note above).
        * Multiple accuracy levels: mid (default, Dekker-based), low (minimal renormalization), and high (Thall-based).
        * Template-based design allows compile-time selection of arithmetic precision/speed trade-offs.
        * Error-free transformations using Dekker's 2Sum and 2Mult algorithms.

    - Usage Scenarios
        * Double-float (fp32mp2): Useful in numerical algorithms requiring more accuracy than float, without the full
   cost of FP64. Particularly suitable for GPUs with limited FP64 performance (consumer GPUs).
        * Double-double (fp64mp2): For applications requiring quad-like accuracy (extended precision beyond IEEE
   double). Ideal for scientific computing, high-precision simulations, and financial calculations. Suitable when
   expensive FP128 operations are not required and GPU .
        * Both formats are suitable for high-performance computing, GPGPU kernels requiring extended precision.
        * Applications needing reproducible results across different hardware platforms.

    Example Usage:
    -------------------------------------------------------------------------
        #include <cuda/fpmp>

        // Basic arithmetic with double-float precision
        fp32mp2 a = 1.23456789123456789;       // double-float precision from double value
        fp32mp2 b = 9.87654321987654321;       // double-float precision from double value
        auto sum = a + b;                        // High-precision addition
        auto product = a * b;                    // High-precision multiplication
        auto result  = fma(a, b, sum);           // Fused multiply-add: a*b + sum
        auto root = sqrt(a);                     // High-precision square root
        double d = static_cast<double>(result);  // Convert to double
        float f  = static_cast<float>(result);   // Convert to float (high part only)
        float hi = result.hi(), lo = result.lo(); // The two components, to inspect or store

        // Accuracy-explicit operations: override arithmetic accuracy for a single operation
        fp32mp2_low x = ..., y = ...;
        auto diff = sub<fpmp2_accuracy::high>(x, y); // Accurate subtraction, result stays fp32mp2_low

    Naming Convention:
    -------------------------------------------------------------------------
    - Built-in functions (C-style API):
        * __fpmp2_add, __fpmp2_sub, __fpmp2_mul, __fpmp2_div : Basic arithmetic operations
        * __fpmp2_acc, __fpmp2_low_acc, __fpmp2_high_acc : Optimized single-component accumulate
        * __fpmp2_low_add, __fpmp2_high_add : Method-specific variants
        * __fpmp2_fma, __fpmp2_mad : Fused multiply-add and multiply-add operations
        * __fpmp2_sqrt, __fpmp2_rsqrt : Square root and reciprocal square root
        * __fpmp2_from_double, __fpmp2_to_double : Type conversions (low, mid)
        * __fpmp2_high_from_double, __fpmp2_high_to_double : Type conversions (high, exact)
        * __fpmp2_cmp_eq, __fpmp2_cmp_lt, etc. : Comparison operations
        * __fpmp2_atomicAdd, __fpmp2_atomicSub : Atomic operations (CUDA only, slower than hardware atomics)
        * __shfl_sync, __shfl_xor_sync, __shfl_down_sync, __shfl_up_sync :
          Warp shuffle overloads for fpmp2 pairs (CUDA only, header-only).

    - C++ class template:
        * fpmp2<FpType, fpmp2_accuracy> : Template class with operator overloading
        * fp32mp2, fp32mp2_low, fp32mp2_high : Double-float type aliases
        * fp64mp2, fp64mp2_low, fp64mp2_high : Double-double type aliases

    - Accuracy-explicit free functions:
        * add<fpmp2_accuracy::m>(x, y) : Addition with explicit accuracy override
        * sub<fpmp2_accuracy::m>(x, y) : Subtraction with explicit accuracy override
        * add_scaled<fpmp2_accuracy::m>(x, y, k) : x + k * y with explicit accuracy override, for an exact
          k * y (k of 0, +-1 or another power of two); add_scaled(x, y, k) takes the accuracy of the type
        * scale_exact(x, k) : k * x for an exact k * x, the same at every accuracy
        * mul<fpmp2_accuracy::m>(x, y) : Multiplication with explicit accuracy override
        * div<fpmp2_accuracy::m>(x, y) : Division with explicit accuracy override
        * fma<fpmp2_accuracy::m>(x, y, z) : Fused multiply-add with explicit accuracy override
        * mad<fpmp2_accuracy::m>(x, y, z) : Multiply-add with explicit accuracy override
        where m is one of: def, low, mid, high
        Each operation also has a mixed-type overload: any operand may be
        a built-in arithmetic scalar as long as at least one operand is
        fpmp2. The scalar is converted to the fpmp2 side's type.
        Example:  ffloat r = sub<fpmp2_accuracy::high>(a, 1.0f);

    - Error-free transformations of limbs (float or double), returning a pair:
        * two_sum(a, b)           : a + b and its rounding error
        * fast_two_sum(a, b)      : the same in half the operations, for a == 0 or exponent(a) >= exponent(b)
        * two_prod(a, b)          : a * b and its rounding error
        * two_sum_scaled(a, b, m) : a + m * b and its rounding error, for an exact m * b (m a power of two)
        * fast_two_fma(x, y, s)   : x * y + s and its rounding error, rounded, for an exact fl(x * y + s) - s
        The accuracy tag of the result is a defaulted template parameter: two_sum<fpmp2_accuracy::low>(a, b).
        Example:  fp32mp2 r = two_prod(a, b);   // r.hi() == a * b rounded, r.hi() + r.lo() == a * b

    Reference Papers:
    -------------------------------------------------------------------------
    [1] Dekker, T. (1971). A floating-point technique for extending the available precision. Numerische Mathematik, 18,
   224–242. [2] Karp, A. H., & Markstein, P. (1997). High Precision Division and Square Root. ACM Transactions on
   Mathematical Software, 23(4), 561–589. [3] Thall, Andrew. Extended-Precision Floating-Point Numbers for GPU
   Computation. (http://andrewthall.org/papers/df64_qf128.pdf) [4] Nagai et al. (2008). Fast Quadruple Precision
   Arithmetic Library on Parallel Computer SR11000/J2. ICCS '08.

    Configuration Macros:
    -------------------------------------------------------------------------
    - CCCL_FPMP_EXPLICIT_CASTS: When 1 (default), lossy/narrowing conversions INTO fpmp2 (e.g., double
      to fp32mp2, fp64mp2 to fp32mp2, and integer (int32/uint32/int64/uint64) to fpmp2) require explicit casts, matching
      CCCL's strict-cast conventions. The widening conversion OUT to double (operator double()) is
      always implicit and is not affected by this macro. Set to 0 to restore the fully-implicit model
      (all conversions implicit) for easier migration of existing code from standard types. Setting 0
      helps when fpmp2 is a near drop-in for double/float in a large codebase (existing call sites and
      mixed-type expressions compile unchanged instead of needing an explicit cast at every narrowing
      boundary) or for rapid prototyping. Warning: implicit casts let the compiler silently narrow
      INTO fpmp2, which can drop precision at unintended conversions or introduce accidental
      round-trips / FP64 use (accuracy/perf) with no diagnostic; keep the default 1 unless the
      migration benefit outweighs that risk.
    - CCCL_FPMP_IMPLICIT_CONSTANTS: When 1, a double the compiler knows the value of (a literal, a
      constexpr constant) converts to fp32mp2 implicitly while CCCL_FPMP_EXPLICIT_CASTS stays 1, so
      `fp32mp2 a = 0.1;` compiles and `fp32mp2 b = d;` with a run-time double d does not. Enforced
      by the language in C++20; in C++17 only GCC and Clang report a run-time double, and only in
      optimized host code. Default 0, because it changes overload resolution (see fpmp_common.h).
    - CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP*: When 1 (default), double-to-fpmp2 conversion uses integer
      bit manipulation instead of FP64 casts. Avoids the slow FP64 pipeline on GPUs with limited
      double-precision throughput (e.g. consumer GPUs with a 1:64 ratio). When 0, uses standard casts.
    - CCCL_FPMP_OPTIMIZED_FPMP_TO_DOUBLE*: When 1 (default), fpmp2-to-double conversion reconstructs
      the double bit pattern using integer arithmetic (no FP64 ops). When 0, uses (double)hi + (double)lo.
    * Tuning the double<->fp32mp2 conversions: both macros above default to 1 because the integer
      path is a large win on FP64-throttled GPUs (measured several-x faster than the FP64 casts on
      an L40S) and applies to the FP32-based fp32mp2 (fp64mp2 conversions are inherently FP64 either
      way). Set either to 0 to fall back to the plain FP64 casts if you hit: (a) register pressure /
      reduced occupancy from the extra integer work in large kernels, or (b) a GPU with high FP64
      throughput (e.g. datacenter A100/H100, ~1:2) where the FP64 path is already cheap.
      e.g. -DCCCL_FPMP_OPTIMIZED_FPMP_TO_DOUBLE=0 (and/or -DCCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP=0).

    The _CCCL_FPMP_* switches those knobs map to, and the fp128 switches the library detects on
    its own, are documented where they are defined: fpmp_impl.h for the ones that shape the class
    (_CCCL_FPMP_FP128_ENABLE, _CCCL_FPMP_FP128_DEVICE_OPS) and fpmp_math_impl.h for the one that
    only picks math bodies (_CCCL_FPMP_FP128_MATH_FALLBACK).

    Important Notes:
    -------------------------------------------------------------------------
    - The error-free transformations (e.g., 2Sum, 2Mult) are essential for guaranteeing that hi/lo have the
   non-overlapping property.
    - It is possible to mix and match routines according to desired accuracy, speed, and hardware FMA support.
    - The library requires C++11 minimum (for alignas, constexpr) and works best with C++17 or later (for if constexpr).
    - For CUDA code, the library requires CUDA Toolkit 11.0 or later.
    - All operations are fully inlined for optimal performance when not using library mode.
*/

// The public API surface (the fpmp2_accuracy selector and the CCCL_FPMP_LIB /
// CCCL_FPMP_INLINE / CCCL_FPMP_EXPLICIT_CASTS / CCCL_FPMP_IMPLICIT_CONSTANTS / CCCL_FPMP_OPTIMIZED_* knobs, plus
// their mapping to the internal switches) lives in fpmp_common.h; all
// library-internal machinery (decorator/ABI/declaration macros, the fp128
// plumbing, and the __fpmp_* helpers) lives in fpmp_impl.h.
#include <cuda/__fp/fpmp_common.h>
#include <cuda/__fp/fpmp_impl.h>
// Per-operation implementation families (see fpmp_impl.h). Aggregated here (not
// by the base) to avoid a family->base->family include cycle. Each family is
// self-contained and pulls the siblings it needs (divsqrt/atomic -> muladd).
#include <cuda/__fp/fpmp_impl_atomic.h>
#include <cuda/__fp/fpmp_impl_cmp.h>
#include <cuda/__fp/fpmp_impl_cvt.h>
#include <cuda/__fp/fpmp_impl_divsqrt.h>
#include <cuda/__fp/fpmp_impl_muladd.h>
#include <cuda/std/__cmath/isnan.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_integer.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/make_nbit_int.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
// The public fpmp2_accuracy selector is defined in <cuda/__fp/fpmp_common.h>; the
// internal element-format predicates (__fpmp2_is_fp32_v / __fpmp2_is_fp64_v /
// __fpmp2_is_supported_fp_v) in <cuda/__fp/fpmp_impl.h>. Both are included above, so
// this class and the arithmetic cores agree while every FP header stays self-contained.
//
// The atomics the class befriends are declared in <cuda/__fp/fpmp_impl_atomic.h>,
// also included above, since a friend declaration needs them visible beforehand;
// they are defined at the end of this header.

/*********************************************************************
 * Multi-precision 32-bit floating-point emulation type (double-float)
 *********************************************************************/
//! @brief Multi-precision 32-bit floating-point emulation type (double-float)
//!
//! The `fpmp2` class provides a flexible, efficient, and accurate software-emulated
//! floating-point type supporting extended precision beyond standard IEEE 754 single-precision (float).
//! It is designed for GPU and CPU usage with double-float precision (hi, lo components),
//! with templates to control the underlying accuracy level (via the `fpmp2_accuracy` parameter).
//!
//! ## Template Parameters
//! - `fpmp2_accuracy`: The arithmetic accuracy level. Usually one of:
//!     - `fpmp2_accuracy::low` (favor speed, possibly at minor cost in accuracy),
//!     - `fpmp2_accuracy::def`, `fpmp2_accuracy::mid`, `fpmp2_accuracy::high`
//!
//! ## Features and Operations
//! - **Arithmetic**: Supports standard operators (+, -, *, /), fused multiply-add (fma), square roots (rsqrt, sqrt).
//! - **Renormalization**: Supports renormalization of the result of the arithmetic operations (useful for fast mode).
//! - **Construction**: Can be constructed from float, double, int32_t, uint32_t, int64_t, uint64_t.
//! - **Conversion**: Provides explicit and implicit conversion to standard C++ scalar types.
//! - **Comparison**: Supports all common relational operators (==, !=, <, <=, >, >=)
//! - **GPU & Host Compatibility**: All operations and members are decorated for both device and host use.
//!
//! ## Internal Representation
//! The class internally stores its value in `val`, a structure `fp32m2_t`
//! encoding the high and low float components following the multi-precision scheme.
//!
//! **Example Usage**:
//! @code
//! fp32mp2 a = 1.0f; // fpmp2<float>, the double-float type
//! fp32mp2 b = 2.0f;
//! auto c = a + b; // High-precision addition
//! float f = static_cast<float>(c); // Convert back to float
//! float hi = c.hi(), lo = c.lo(); // The two components that make up the value
//! @endcode
//!
//! ## Motivation
//! This class is intended for scenarios requiring higher precision than float offers,
//! for example in scientific computing, GPU linear algebra, or when porting algorithms requiring
//! quad/double-scalar emulation to platforms where native double/quad is slow or unavailable.
//!
//! ## Thread Safety
//! - Each instance manages its own state and is safe for concurrent use in different threads.
//!
//! ## Limitations
//! - Denormals, NaN, and Inf handling may differ from IEEE 754 strict standards, depending on accuracy level.
//! - Performance depends on template parameters and underlying hardware.

// fpmp2 class template
// _FpType: the component type, float (double-float) or double (double-double).
//     Not defaulted: neither precision is the natural fallback for the other, so
//     the choice is always spelled out -- use the fp32mp2 / fp64mp2 aliases below.
// met: arithmetic accuracy level
//     - fpmp2_accuracy::mid (default): Dekker-based split and error accumulation technique
//     - fpmp2_accuracy::high: Thall-based and other techniques
//     - fpmp2_accuracy::low: fast arithmetic operation without re-normalizations
template <typename _FpType, fpmp2_accuracy _TypeAcc = fpmp2_accuracy::def>
class alignas(2 * alignof(_FpType)) fpmp2
{
public:
  // float selects the double-float representation (fp32mp2) and double the
  // double-double one (fp64mp2); see __fpmp2_is_supported_fp_v for why the set is
  // exactly these two types.
  static_assert(__fpmp2_is_supported_fp_v<_FpType>,
                "cuda::fpmp2 supports only _FpType == float (double-float) "
                "or double (double-double)");

  /*
  // Accessor functions for hi and lo fields.
  // constexpr so the cross-method converting constructor below (and any
  // other context that needs (hi, lo) at compile time) can stay constexpr.
  */
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _FpType hi() const noexcept
  {
    return __mp2_hi_;
  }
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _FpType lo() const noexcept
  {
    return __mp2_lo_;
  }

  /*
  // Accessors for volatile objects, so that reading a limb does not require copying
  // the whole value out first. Not constexpr: a volatile read is never a constant
  // expression.
  */
  [[nodiscard]] _CCCL_HOST_DEVICE_API _FpType hi() const volatile noexcept
  {
    return __mp2_hi_;
  }
  [[nodiscard]] _CCCL_HOST_DEVICE_API _FpType lo() const volatile noexcept
  {
    return __mp2_lo_;
  }

  /*
  // Basic constructors
  */
  // Default constructor
  _CCCL_HIDE_FROM_ABI fpmp2() = default;

  // Constructor from hi and lo floats (direct initialization).
  // constexpr so constant `fpmp2` arrays can live in constexpr
  // context
  _CCCL_HOST_DEVICE_API constexpr fpmp2(_FpType __hi, _FpType __lo) noexcept
      : __mp2_hi_{__hi}
      , __mp2_lo_{__lo}
  {}

  /*
  // Defaulted copy constructor (trivially copyable)
  // Note: NVCC implicitly makes defaulted special members __host__ __device__
  */
  _CCCL_HIDE_FROM_ABI fpmp2(const fpmp2& __other) = default;

  /*
  // Volatile support: the constructor and assignment operators below, plus the
  // volatile hi() / lo() accessors above, cover storage only, i.e. load, store and
  // (hi, lo)-preserving round-trip, which is what the legacy pattern of keeping
  // shared-memory scalars in volatile variables needs.
  //
  // A volatile object cannot be an operand of arithmetic,
  // comparison or the math API: those take const fpmp2&, and a volatile lvalue never
  // binds to it, not even through the converting constructor below, because
  // reference-related types are required to bind directly. Copy into a non-volatile
  // local, compute there, store the result back.
  */

  /*
  // Copy constructor from volatile fpmp2
  // Template so it is NOT a copy constructor per the C++ standard.
  // The volatile overloads are wrapped in dummy templates
  // so that the C++ standard does not consider them copy constructors/assignment
  // operators (a template is never a copy constructor or copy assignment operator),
  // preserving trivial copyability while retaining volatile access support.
  */
  template <typename _Dummy = void>
  _CCCL_HOST_DEVICE_API fpmp2(const volatile fpmp2& __other) noexcept
      : __mp2_hi_{__other.__mp2_hi_}
      , __mp2_lo_{__other.__mp2_lo_}
  {}

  // Defaulted copy assignment operator (trivially copyable)
  _CCCL_HIDE_FROM_ABI constexpr fpmp2& operator=(const fpmp2& __other) = default;

  /*
  // Assignment operator to volatile fpmp2
  // Template so it is NOT a copy assignment operator per the C++ standard
  // Returns void to avoid C++20 -Wvolatile (deprecated volatile return)
  */
  template <typename _Dummy = void>
  _CCCL_HOST_DEVICE_API void operator=(const fpmp2& __other) volatile noexcept
  {
    __mp2_hi_ = __other.__mp2_hi_;
    __mp2_lo_ = __other.__mp2_lo_;
  }

  /*
  // Assignment operator from volatile fpmp2
  // Template so it is NOT a copy assignment operator per the C++ standard
  */
  template <typename _Dummy = void>
  _CCCL_HOST_DEVICE_API fpmp2& operator=(const volatile fpmp2& __other) noexcept
  {
    __mp2_hi_ = __other.__mp2_hi_;
    __mp2_lo_ = __other.__mp2_lo_;
    return *this;
  }

  /*
  // Assignment operator from volatile to volatile fpmp2, e.g. a shared-memory to
  // shared-memory copy
  // Template so it is NOT a copy assignment operator per the C++ standard
  // Returns void to avoid C++20 -Wvolatile (deprecated volatile return)
  */
  template <typename _Dummy = void>
  _CCCL_HOST_DEVICE_API void operator=(const volatile fpmp2& __other) volatile noexcept
  {
    __mp2_hi_ = __other.__mp2_hi_;
    __mp2_lo_ = __other.__mp2_lo_;
  }

  /*
  // Cross-method converting constructor (same FpType, different method tag).
  //
  // Different fpmp2 specializations with the same FpType share an
  // identical (hi, lo) representation; only the method tag (which selects
  // the algorithm used by downstream arithmetic) differs. Without this
  // overload, a direct-init like
  //     fp32mp2_low c(b);   // b is fp32mp2_high
  // would silently route through fpmp2(double), i.e. operator
  // double() + ctor(double), an expensive round trip — particularly bad on
  // GPUs with limited FP64 throughput. With this overload, the same
  // direct-init becomes a plain (hi, lo) copy.
  //
  // Marked `explicit` on purpose: copy-initialization
  //     fp32mp2_low d = b;   // ill-formed
  // and copy-assignment
  //     a = b;                  // ill-formed
  // continue to fail to compile (a single implicit conversion sequence
  // can't chain two user-defined conversions). To opt in, write
  //     fp32mp2_low c(b);              // direct-init
  //     a = fp32mp2_low(b);            // explicit conversion + assign
  //     a = static_cast<fp32mp2_low>(b);
  //
  // SFINAE excludes met2 == met to avoid clashing with the defaulted
  // copy constructor.
  //
  // Leaving `low` renormalizes. The low algorithms skip the closing
  // fast_two_sum, so their results may have overlapping hi and lo, while the
  // mid and high algorithms assume the non-overlap bound |lo| <= ulp(hi)/2 on
  // their inputs. Feeding them an overlapping pair does not fail to compile,
  // it just quietly returns a less accurate answer, so the conversion out of
  // low restores the bound rather than leaving it to the caller to remember.
  // The step is value-preserving: fast_two_sum is exact, so only the
  // representation changes, never the number. It is not applied in the other
  // direction, since a renormalized pair already satisfies the bound and
  // moving into `low` is a deliberate step into the fast regime.
  //
  // The two-component constructor remains the way to retag without touching
  // the value, which is what the cross-precision constructors below use to
  // reinterpret a pair under the destination tag.
  //
  // `constexpr` still applies, but only bites for the pairs of tags that copy:
  // __fpmp2_renormalize is a library call under _CCCL_FPMP_USE_LIB and an
  // intrinsic sequence otherwise, so a specialization that renormalizes is not
  // usable in a constant expression.
  */
  _CCCL_TEMPLATE(fpmp2_accuracy _TypeAcc2)
  _CCCL_REQUIRES((_TypeAcc2 != _TypeAcc))
  _CCCL_HOST_DEVICE_API constexpr explicit fpmp2(const fpmp2<_FpType, _TypeAcc2>& __other) noexcept
      : __mp2_hi_{__other.hi()}
      , __mp2_lo_{__other.lo()}
  {
    if constexpr (_TypeAcc2 == fpmp2_accuracy::low)
    {
      ::cuda::__fpmp2_renormalize(__mp2_hi_, __mp2_lo_, &__mp2_hi_, &__mp2_lo_);
    }
  }

  /*
  // Cross-precision converting constructor + assignment (upconvert): fp32mp2 -> fp64mp2.
  //
  // Enabled only when FpType == double. The conversion is exact and lossless:
  //   - Each float component casts losslessly to double (float values are a
  //     subset of double values), so (d_hi, d_lo) = ((double)hi, (double)lo)
  //     is an exact representation of the original mathematical value.
  //   - The pair is then renormalized with fast_two_sum so the result is a
  //     valid fp64mp2 (i.e. |out.lo| <= ulp_double(out.hi)/2).
  //
  // Why renormalize instead of just collapsing to (d_hi + d_lo, 0.0):
  //   In a renormalized fp32mp2 only |lo| <= ulp_float(hi)/2 = 2^-24*|hi|
  //   is guaranteed, but lo may be far smaller — e.g. (1.0f, 2^-100f) is a
  //   valid pair representing 1 + 2^-100. That value is NOT representable
  //   in a single double (2^-100 falls below the 53-bit precision of 1.0),
  //   but it IS representable as the fp64mp2 pair (1.0, 2^-100) because
  //   fp64mp2's renormalization bound is 2^-53*|hi|. fast_two_sum captures
  //   exactly this residual, so no precision is ever lost.
  //
  // Implicit only while the method tag is preserved: that form mirrors the
  // IEEE-754 float -> double widening (no precision loss). A widening that
  // also switches the method tag is `explicit`, matching the same-precision
  // cross-method constructor above: the tag selects the algorithm used by
  // downstream arithmetic, so changing it stays an opt-in rather than
  // something that rides along with a precision conversion. Note that
  // fpmp2_accuracy::def aliases mid, so fp32mp2 -> fp64mp2 (and
  // fp32mp2 -> fp64mp2_mid) is the implicit form.
  */
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp64_v<_Up>)
  _CCCL_HOST_DEVICE_API fpmp2(const fpmp2<float, _TypeAcc>& __src) noexcept
  {
    const double __d_hi_in = static_cast<double>(__src.hi());
    const double __d_lo_in = static_cast<double>(__src.lo());
    // Renormalized fp32mp2 has |hi| >= |lo|, so fast_two_sum is safe.
    __mp2_hi_ = ::cuda::__fpmp_fast_two_sum(__d_hi_in, __d_lo_in, &__mp2_lo_);
  }

  // Widening across method tags: reinterpret the (hi, lo) pair under the
  // destination tag, then delegate to the widening constructor above.
  _CCCL_TEMPLATE(typename _Up = _FpType, fpmp2_accuracy _TypeAcc2)
  _CCCL_REQUIRES(__fpmp2_is_fp64_v<_Up> _CCCL_AND(_TypeAcc2 != _TypeAcc))
  _CCCL_HOST_DEVICE_API explicit fpmp2(const fpmp2<float, _TypeAcc2>& __src) noexcept
      : fpmp2{fpmp2<float, _TypeAcc>{__src.hi(), __src.lo()}}
  {}

  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp64_v<_Up>)
  _CCCL_HOST_DEVICE_API fpmp2& operator=(const fpmp2<float, _TypeAcc>& __src) noexcept
  {
    const double __d_hi_in = static_cast<double>(__src.hi());
    const double __d_lo_in = static_cast<double>(__src.lo());
    __mp2_hi_              = ::cuda::__fpmp_fast_two_sum(__d_hi_in, __d_lo_in, &__mp2_lo_);
    return *this;
  }

  /*
  // Cross-precision converting constructor + assignment (downconvert): fp64mp2 -> fp32mp2.
  //
  // Enabled only when FpType == float. The conversion is lossy (double's
  // 53 bits do not fit in float's 24), so it is performed via:
  //   1. Split src.hi() into a (float, float) pair: (a_hi, a_lo).
  //   2. Split src.lo() into a (float, float) pair: (b_hi, b_lo).
  //   3. Sum the two fp32mp2 pairs with __fpmp2_add<float> to obtain a
  //      renormalized fp32mp2 result.
  // This typically preserves ~48 bits of effective precision (the fp32mp2
  // limit), losing only ~5 bits relative to the fp64mp2 input.
  //
  // Marked _CCCL_FPMP_EXPLICIT (matches the existing double -> fp32mp2
  // narrowing constructor) so callers must opt in via static_cast or
  // direct-init, mirroring the IEEE-754 double -> float narrowing.
  // Narrowing that also switches the method tag is always `explicit`,
  // independent of the CCCL_FPMP_EXPLICIT_CASTS knob, so that a tag change
  // is opt-in in every direction.
  // The companion assignment operator is provided for symmetry; both
  // perform the same precision-preserving 2-pair add.
  */
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up>)
  _CCCL_HOST_DEVICE_API _CCCL_FPMP_EXPLICIT fpmp2(const fpmp2<double, _TypeAcc>& __src) noexcept
  {
    float __a_hi;
    float __a_lo;
    float __b_hi;
    float __b_lo;
    if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      ::cuda::__fpmp2_high_from_double<float>(__src.hi(), &__a_hi, &__a_lo);
      ::cuda::__fpmp2_high_from_double<float>(__src.lo(), &__b_hi, &__b_lo);
    }
    else
    {
      ::cuda::__fpmp2_from_double<float>(__src.hi(), &__a_hi, &__a_lo);
      ::cuda::__fpmp2_from_double<float>(__src.lo(), &__b_hi, &__b_lo);
    }
    ::cuda::__fpmp2_add<float>(__a_hi, __a_lo, __b_hi, __b_lo, &__mp2_hi_, &__mp2_lo_);
  }

  // Narrowing across method tags: reinterpret the (hi, lo) pair under the
  // source precision with the destination tag, then delegate above.
  _CCCL_TEMPLATE(typename _Up = _FpType, fpmp2_accuracy _TypeAcc2)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up> _CCCL_AND(_TypeAcc2 != _TypeAcc))
  _CCCL_HOST_DEVICE_API explicit fpmp2(const fpmp2<double, _TypeAcc2>& __src) noexcept
      : fpmp2{fpmp2<double, _TypeAcc>{__src.hi(), __src.lo()}}
  {}

  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up>)
  _CCCL_HOST_DEVICE_API fpmp2& operator=(const fpmp2<double, _TypeAcc>& __src) noexcept
  {
    float __a_hi;
    float __a_lo;
    float __b_hi;
    float __b_lo;
    if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      ::cuda::__fpmp2_high_from_double<float>(__src.hi(), &__a_hi, &__a_lo);
      ::cuda::__fpmp2_high_from_double<float>(__src.lo(), &__b_hi, &__b_lo);
    }
    else
    {
      ::cuda::__fpmp2_from_double<float>(__src.hi(), &__a_hi, &__a_lo);
      ::cuda::__fpmp2_from_double<float>(__src.lo(), &__b_hi, &__b_lo);
    }
    ::cuda::__fpmp2_add<float>(__a_hi, __a_lo, __b_hi, __b_lo, &__mp2_hi_, &__mp2_lo_);
    return *this;
  }

  /*
  // Conversion operators
  */
  // ==== Conversions from other types to fpmp2:
  // Implicit conversion from a single FpType (lo == 0).
  // constexpr so float/double constants flow into constexpr coefficient
  // tables without forcing callers to materialise the (hi, lo) pair.
  //
  // Constrained to sources that _FpType alone already represents exactly, which is what
  // makes zeroing lo correct: _FpType itself, float widening into a double pair, and any
  // integer no wider than one significand. Taking _FpType unconstrained would instead let
  // any arithmetic type reach this constructor through a standard conversion (double ->
  // float, long long -> double), which silently zeroes a low limb that was needed and
  // defeats CCCL_FPMP_EXPLICIT_CASTS: marking the accurate narrowing constructors
  // `explicit` only removes them from copy-initialization, leaving this one as the sole
  // candidate. With the constraint, a narrowing source has no implicit path at all and
  // copy-initialization is a compile error, as intended.
  _CCCL_TEMPLATE(typename _Tp)
  _CCCL_REQUIRES(__fpmp2_is_lossless_fp_v<_Tp, _FpType> || __fpmp2_int_fits_limb_v<_Tp, _FpType>)
  _CCCL_HOST_DEVICE_API constexpr fpmp2(_Tp __f) noexcept
      : __mp2_hi_{static_cast<_FpType>(__f)}
      , __mp2_lo_{(_FpType) 0}
  {}

  /*
  // Constructor from double (only for FpType == float)
  // Compile-time evaluation uses plain float casts, run time delegates to
  // __fpmp2_from_double. When FpType is double, use the regular FpType
  // constructor instead.
  //
  // The split is computed by a static helper the constructor delegates to,
  // rather than assigned in the constructor body: through C++17 a constexpr
  // constructor has to initialize every member in its mem-initializer list, so
  // a body that assigns cannot be used in a constant expression there.
  */
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up>)
  _CCCL_HOST_DEVICE_API constexpr _CCCL_FPMP_EXPLICIT fpmp2(double __d) noexcept
      : fpmp2(__split_double(__d))
  {}

#if _CCCL_FPMP_CONSTANT_CASTS == 1
  /*
  // CCCL_FPMP_IMPLICIT_CONSTANTS: implicit conversion from a double constant.
  //
  // A template that only double matches, so that it sits beside the explicit constructor
  // above instead of replacing it. Both are templates and both match a double exactly;
  // the explicit one names double in its parameter and is the more specialized. So
  // direct-initialization and static_cast select it and convert a run-time double as
  // before, while copy-initialization, which ignores explicit constructors, finds only
  // this one. Copy-list-initialization (`fp32mp2 a = {0.1};`) considers both, selects the
  // explicit one and is ill-formed, as without the macro.
  // How a run-time argument is rejected is described at _CCCL_FPMP_CONSTANT_CTOR in
  // fpmp_impl.h.
  //
  // There is no assignment operator for a double on purpose. `x = c` converts c with this
  // constructor and copy-assigns, so assignment accepts what initialization accepts: a
  // constant, and not a run-time double. The copy assignment wins over the assignment
  // from fp64mp2, which is a template.
  */
  _CCCL_TEMPLATE(typename _Tp, typename _Up = _FpType)
  _CCCL_REQUIRES(::cuda::std::is_same_v<_Tp, double> _CCCL_AND __fpmp2_is_fp32_v<_Up>)
  _CCCL_HOST_DEVICE_API _CCCL_FPMP_CONSTANT_CTOR fpmp2(_Tp __d) noexcept
      : fpmp2(__split_double(::cuda::__fpmp2_constant_double(__d)))
  {}
#endif // _CCCL_FPMP_CONSTANT_CASTS == 1

//  __fpmp_fp128  operations, both directions restricted to FpType == double
// declared wherever the 128-bit type can be named (_CCCL_FPMP_FP128_ENABLE), which is a
// property of the host toolchain and so holds in both passes of a CUDA compilation; under
// nvcc they are device-callable only from sm_100 up (_CCCL_FPMP_FP128_DEVICE_OPS)
#if _CCCL_FPMP_FP128_ENABLE == 1
  /*
  // fp128 is the interchange type for quad-precision host code (libquadmath,
  // Fortran real(16)), and the pair that carries meaning is double-double against
  // binary128: 106 significand bits against 113. A double-float holds ~48 bits,
  // fewer than a double, so its interchange type is double -- which is why both
  // directions below are restricted to FpType == double rather than only the
  // constructor. Library mode declares the fp64 entry points alone
  // (__fp64mp2_from_quad / __fp64mp2_to_quad), so an fp32 path would not link
  // there either.
  //
  // A caller who wants the quad image of an fp32mp2 asks for it through double,
  // which is exact for any pair within the double-float contract
  // (|lo| <= 1/2 ulp(hi)): (__fpmp_fp128) (double) x.
  */
  // Constructor from __fpmp_fp128.
  // Compile-time evaluation uses plain casts; at run time the split goes through
  // __fpmp2_from_quad. Delegates to a static helper for the same reason as the
  // double constructor above.
  // Where __fpmp_fp128 is long double itself (aarch64), this constructor is the long
  // double one below, which is host-device: a literal operator has to work in device code.
#  if _CCCL_FPMP_FP128_IS_LONG_DOUBLE == 0
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp64_v<_Up>)
  _CCCL_FPMP_FP128_API constexpr _CCCL_FPMP_EXPLICIT fpmp2(__fpmp_fp128 __d) noexcept
      : fpmp2(__split_quad(__d))
  {}
#  endif // _CCCL_FPMP_FP128_IS_LONG_DOUBLE == 0
  // Explicit conversion to __fpmp_fp128
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp64_v<_Up>)
  [[nodiscard]] _CCCL_FPMP_FP128_API explicit operator __fpmp_fp128() const noexcept
  {
    return ::cuda::__fpmp2_to_quad(__mp2_hi_, __mp2_lo_);
  }

  // fp32mp2 has no fp128 interchange in either direction, deleted rather than
  // merely absent so the diagnostic names the rule. Without these, the constructor
  // would report an ambiguity (quad converts to both float and double equally
  // well) and the conversion would silently succeed through operator double().
  // Callers who want the double image can spell it: (__fpmp_fp128) (double) x.
  // Where __fpmp_fp128 is long double itself, the constructor is not deleted: it is the long
  // double constructor below, which every floating-point literal operator needs.
#  if _CCCL_FPMP_FP128_IS_LONG_DOUBLE == 0
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up>)
  _CCCL_FPMP_FP128_API _CCCL_FPMP_EXPLICIT fpmp2(__fpmp_fp128) = delete;
#  endif // _CCCL_FPMP_FP128_IS_LONG_DOUBLE == 0
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up>)
  _CCCL_FPMP_FP128_API explicit operator __fpmp_fp128() const = delete;

#  if _CCCL_FPMP_HAS_IEC_FLOAT128 == 1
  // IEC _Float128 is a second spelling of binary128 on several GCC hosts: same
  // format as __fpmp_fp128 (__float128 on x86, long double on aarch64 IEEE-128),
  // but a distinct type with no implicit conversion. Provide the same interchange
  // as __fpmp_fp128 when the two types differ; SFINAE'd out when they are already
  // the same.
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp64_v<_Up> _CCCL_AND(!::cuda::std::is_same_v<_Float128, __fpmp_fp128>))
  _CCCL_FPMP_FP128_API constexpr _CCCL_FPMP_EXPLICIT fpmp2(_Float128 __d) noexcept
      : fpmp2(__split_iec_fp128(__d))
  {}
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp64_v<_Up> _CCCL_AND(!::cuda::std::is_same_v<_Float128, __fpmp_fp128>))
  [[nodiscard]] _CCCL_FPMP_FP128_API explicit operator _Float128() const noexcept
  {
    return static_cast<_Float128>(__mp2_hi_) + static_cast<_Float128>(__mp2_lo_);
  }
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up> _CCCL_AND(!::cuda::std::is_same_v<_Float128, __fpmp_fp128>))
  _CCCL_FPMP_FP128_API _CCCL_FPMP_EXPLICIT fpmp2(_Float128) = delete;
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up> _CCCL_AND(!::cuda::std::is_same_v<_Float128, __fpmp_fp128>))
  _CCCL_FPMP_FP128_API explicit operator _Float128() const = delete;
#  endif // _CCCL_FPMP_HAS_IEC_FLOAT128 == 1
#endif // _CCCL_FPMP_FP128_ENABLE == 1

  /*
  // Constructor from long double.
  //
  // A floating-point literal operator can only take long double, so this is the source of
  // every user-defined literal of the pair: `constexpr fp32mp2 operator""_x(long double v)
  // { return fp32mp2(v); }`. Without a constructor of its own a long double reaches the
  // double one, the 128-bit floating-point ones and the deleted 128-bit integer ones by a
  // conversion apiece, and the call is ambiguous.
  //
  // fp32mp2 takes the value through double, its interchange type, so the pair of a long
  // double is the pair of the double it rounds to. fp64mp2 holds the x87 80-bit format
  // exactly (64 significand bits against 106) and gets a zero low limb where long double
  // is a double (Windows, and device code, where the compiler treats long double as
  // double). Where long double is binary128 (aarch64) it is __fpmp_fp128, and this is the
  // constructor from it for both types: fp64mp2 rounds the 113 bits to the pair with the
  // split of __fpmp2_from_quad, fp32mp2 goes through double here as well. The rest of the
  // fp128 interchange is host-only below sm_100; this constructor is not, because nvcc
  // only warns about a host function reached from device code (#20013) and the pair of a
  // literal that it does not fold would be left unset.
  //
  // A source that is not finite or beyond the range of _FpType, which the x87 format and
  // binary128 both reach, gives the infinity or the NaN as the head and a +0 tail, as the
  // double constructor does in a constant expression.
  //
  // Plain casts with no run-time primitive behind them, so that the compiler folds a
  // literal wherever it is written: nvcc reports a long double that survives into device
  // code (#20208) at the place that names it, which for a literal that is not folded is
  // the user's. The same warning is silenced here, where the constructor itself is
  // compiled for the device. Gated by CCCL_FPMP_EXPLICIT_CASTS like the other sources
  // that need both limbs.
  */
  _CCCL_BEGIN_NV_DIAG_SUPPRESS(20208) // long double treated as double
  _CCCL_HOST_DEVICE_API constexpr _CCCL_FPMP_EXPLICIT fpmp2(long double __d) noexcept
      : fpmp2(__split_long_double(__d))
  {}
  _CCCL_END_NV_DIAG_SUPPRESS()

  // Constructor from any standard integer type (int / long / long long + unsigned).
  // __set_from_integer canonicalizes the value to the fixed-width builtin and fills both
  // limbs, so every integer type is handled unambiguously and portably (LP64 and LLP64).
  // bool / character types are excluded by __cccl_is_integer_v and handled below.
  //
  // Split in two by __fpmp2_is_lossless_int_v because the two halves differ in
  // explicitness, which C++17 cannot express on one declaration; collapse this into
  // explicit(!__fpmp2_is_lossless_int_v<_Tp, _FpType>) once C++20 is the baseline.
  // An integer that the pair represents exactly for every value of its type stays
  // implicit, so the ordinary `fp64mp2 acc = 0;` spelling keeps working. A wider one
  // (int64_t into a float pair) can need bits neither limb has, so it is gated by
  // CCCL_FPMP_EXPLICIT_CASTS like the narrowing floating-point conversions.
  //
  // __fpmp2_int_fits_limb_v is excluded from both: those need no low limb at all and are
  // handled by the cheaper single-component constructor above. The three constraints are
  // mutually exclusive, so no source is ambiguous.
  _CCCL_TEMPLATE(class _Tp)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp> _CCCL_AND __fpmp2_is_lossless_int_v<_Tp, _FpType> _CCCL_AND(
    !__fpmp2_int_fits_limb_v<_Tp, _FpType>))
  _CCCL_HOST_DEVICE_API fpmp2(_Tp __i) noexcept
  {
    __set_from_integer(__i);
  }
  _CCCL_TEMPLATE(class _Tp)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp> _CCCL_AND(!__fpmp2_is_lossless_int_v<_Tp, _FpType>))
  _CCCL_HOST_DEVICE_API _CCCL_FPMP_EXPLICIT fpmp2(_Tp __i) noexcept
  {
    __set_from_integer(__i);
  }
  // bool and character types are excluded from __cccl_is_integer_v, but `1.0 + true`
  // and `1.0 + 'a'` are valid for double, so mirror that behavior by delegating to the
  // integer constructor above. The widened type keeps the source's signedness, which
  // matters for char32_t: it is unsigned and as wide as int32_t, so a plain cast to
  // int32_t would turn values above 2^31 - 1 into negative ones. No explicitness split
  // is needed: the widest of these is char32_t at 32 bits, which both pair widths hold
  // exactly, so the delegate is always the implicit overload.
  _CCCL_TEMPLATE(class _Tp)
  _CCCL_REQUIRES(::cuda::std::is_integral_v<_Tp> _CCCL_AND(!::cuda::std::__cccl_is_integer_v<_Tp>))
  _CCCL_HOST_DEVICE_API fpmp2(_Tp __i) noexcept
      : fpmp2(static_cast<::cuda::std::__make_nbit_int_t<(::cuda::std::__num_bits_v<_Tp> <= 32) ? 32 : 64,
                                                         ::cuda::std::is_signed_v<_Tp>>>(__i))
  {}
#if _CCCL_HAS_INT128()
  // 128-bit integers would silently truncate to 64 bits, so they are deleted until
  // real 128-bit support is added (tracking issue: extended-precision fp <-> __int128).
  // Mirror the integer ctor's explicitness so copy-init overload sets are unchanged.
  _CCCL_HOST_DEVICE_API _CCCL_FPMP_EXPLICIT fpmp2(__int128_t)  = delete;
  _CCCL_HOST_DEVICE_API _CCCL_FPMP_EXPLICIT fpmp2(__uint128_t) = delete;
#endif // _CCCL_HAS_INT128()

  /*
  // ==== Conversion from fpmp2 to other types:
  // Conversion to double follows the value: implicit out of fp32mp2, explicit out of
  // fp64mp2. Neither is gated by CCCL_FPMP_EXPLICIT_CASTS.
  //
  // For a double-float the pair sums into a double exactly -- two 24-bit
  // significands that do not overlap fit inside 53 bits -- so the conversion is a
  // widening one, the analog of the implicit IEEE-754 float -> double, and stays
  // implicit for ergonomics. For a double-double it is not: 106 significand bits are
  // being asked to fit in 53, and the low word is simply dropped. That is a narrowing
  // conversion and says so, which is the same reason operator float() is explicit for
  // both.
  //
  // The specifier cannot depend on _FpType directly before C++20, hence the
  // constrained templates. They come with a limitation worth knowing: a conversion
  // function template only enters overload resolution when the target type matches
  // its conversion-type-id exactly, so double is the only floating-point sink these
  // reach. Feeding an fpmp2 to a long double or a 128-bit sink needs hi() / lo(), or
  // the fp128 conversion below, which is exact where a widening through double would
  // not be. Once C++20 is the baseline, explicit(!__fpmp2_is_fp32_v<_FpType>) on a
  // single non-template operator expresses the same intent without the limitation.
  //
  // Implicitness here does not put FP64 into fpmp<->fpmp conversions or fpmp
  // arithmetic: cross-method conversions copy (hi, lo) directly, and mixed
  // fpmp/scalar operators promote the scalar up to fpmp. It only takes effect when an
  // fp32mp2 value is fed into a double-typed sink.
  */
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up>)
  _CCCL_HOST_DEVICE_API operator double() const noexcept
  {
    if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      return ::cuda::__fpmp2_high_to_double<_FpType>(__mp2_hi_, __mp2_lo_);
    }
    else
    {
      return ::cuda::__fpmp2_to_double(__mp2_hi_, __mp2_lo_);
    }
  }
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp32_v<_Up>)
  _CCCL_HOST_DEVICE_API operator double() const volatile noexcept
  {
    if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      return ::cuda::__fpmp2_high_to_double<_FpType>(__mp2_hi_, __mp2_lo_);
    }
    else
    {
      return ::cuda::__fpmp2_to_double(__mp2_hi_, __mp2_lo_);
    }
  }
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp64_v<_Up>)
  _CCCL_HOST_DEVICE_API explicit operator double() const noexcept
  {
    if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      return ::cuda::__fpmp2_high_to_double<_FpType>(__mp2_hi_, __mp2_lo_);
    }
    else
    {
      return ::cuda::__fpmp2_to_double(__mp2_hi_, __mp2_lo_);
    }
  }
  _CCCL_TEMPLATE(typename _Up = _FpType)
  _CCCL_REQUIRES(__fpmp2_is_fp64_v<_Up>)
  _CCCL_HOST_DEVICE_API explicit operator double() const volatile noexcept
  {
    if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      return ::cuda::__fpmp2_high_to_double<_FpType>(__mp2_hi_, __mp2_lo_);
    }
    else
    {
      return ::cuda::__fpmp2_to_double(__mp2_hi_, __mp2_lo_);
    }
  }

  // Explicit conversions to other types
  // Conversion to float
  _CCCL_HOST_DEVICE_API explicit operator float() const noexcept
  {
    return ::cuda::__fpmp2_to_float(__mp2_hi_, __mp2_lo_);
  }
  _CCCL_HOST_DEVICE_API explicit operator float() const volatile noexcept
  {
    return ::cuda::__fpmp2_to_float(__mp2_hi_, __mp2_lo_);
  }

  // Conversion to any standard integer type (int / long / long long + unsigned).
  // The target width comes from __num_bits_v and the signedness-correct fixed-width
  // type from __make_nbit_int_t, selecting the matching overloaded __to_integer helper
  // below; excludes bool / character types. Provided for both const and const volatile
  // objects.
  _CCCL_TEMPLATE(class _Tp)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp>)
  _CCCL_HOST_DEVICE_API explicit operator _Tp() const noexcept
  {
    using _Up =
      ::cuda::std::__make_nbit_int_t<(::cuda::std::__num_bits_v<_Tp> <= 32) ? 32 : 64, ::cuda::std::is_signed_v<_Tp>>;
    return static_cast<_Tp>(__to_integer(_Up{}, __mp2_hi_, __mp2_lo_));
  }
  _CCCL_TEMPLATE(class _Tp)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Tp>)
  _CCCL_HOST_DEVICE_API explicit operator _Tp() const volatile noexcept
  {
    using _Up =
      ::cuda::std::__make_nbit_int_t<(::cuda::std::__num_bits_v<_Tp> <= 32) ? 32 : 64, ::cuda::std::is_signed_v<_Tp>>;
    return static_cast<_Tp>(__to_integer(_Up{}, __mp2_hi_, __mp2_lo_));
  }
#if _CCCL_HAS_INT128()
  // See the deleted 128-bit constructors above: avoid silent 64-bit truncation.
  _CCCL_HOST_DEVICE_API explicit operator __int128_t() const           = delete;
  _CCCL_HOST_DEVICE_API explicit operator __uint128_t() const          = delete;
  _CCCL_HOST_DEVICE_API explicit operator __int128_t() const volatile  = delete;
  _CCCL_HOST_DEVICE_API explicit operator __uint128_t() const volatile = delete;
#endif // _CCCL_HAS_INT128()

  // (renormalize) is a plain free function at namespace scope, with the other
  // standard-named ones further down this header.

  /*
  // Arithmetic operations:
  */
  // The arithmetic and comparison operators, add/sub/mul/div and the compound forms only dispatch to
  // kernels that are force-inlined already, and are force-inlined too: GCC otherwise calls some of
  // them out of line inside the fp32mp2 math functions, which made those functions several times
  // slower on aarch64. _CCCL_FORCEINLINE, unlike _CCCL_TRIVIAL_HOST_DEVICE_API, keeps them visible
  // to a debugger.
  // (+)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend fpmp2
  operator+(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    fpmp2 __res;
    if constexpr (_TypeAcc == fpmp2_accuracy::low)
    {
      ::cuda::__fpmp2_low_add(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    else if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      ::cuda::__fpmp2_high_add(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    else
    {
      ::cuda::__fpmp2_add(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    return __res;
  }

  // (-)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend fpmp2
  operator-(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    fpmp2 __res;
    if constexpr (_TypeAcc == fpmp2_accuracy::low)
    {
      ::cuda::__fpmp2_low_sub(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    else if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      ::cuda::__fpmp2_high_sub(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    else
    {
      ::cuda::__fpmp2_sub(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    return __res;
  }

  // (*)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend fpmp2
  operator*(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    fpmp2 __res;
    if constexpr (_TypeAcc == fpmp2_accuracy::low)
    {
      ::cuda::__fpmp2_low_mul(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    else if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      ::cuda::__fpmp2_high_mul(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    else
    {
      ::cuda::__fpmp2_mul(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    return __res;
  }

  // (/)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend fpmp2
  operator/(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    fpmp2 __res;
    if constexpr (_TypeAcc == fpmp2_accuracy::low)
    {
      ::cuda::__fpmp2_low_div(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    else if constexpr (_TypeAcc == fpmp2_accuracy::high)
    {
      ::cuda::__fpmp2_high_div(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    else
    {
      ::cuda::__fpmp2_div(
        __x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    }
    return __res;
  }

  // Compound assignment with a scalar that one limb holds exactly. Constrained for the
  // same reason as the single-component constructor: a bare _FpType parameter would win
  // overload resolution against operator+=(const fpmp2&) for any narrowing arithmetic
  // source, since a standard conversion beats a user-defined one, and would then
  // accumulate a value that had already lost its low limb.
  _CCCL_TEMPLATE(typename _Tp)
  _CCCL_REQUIRES(__fpmp2_is_limb_v<_Tp, _FpType>)
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator+=(const _Tp __c) noexcept
  {
    ::cuda::__fpmp2_add_limb<_TypeAcc>(__mp2_hi_, __mp2_lo_, static_cast<_FpType>(__c), &__mp2_hi_, &__mp2_lo_);
    return *this;
  }
  _CCCL_TEMPLATE(typename _Tp)
  _CCCL_REQUIRES(__fpmp2_is_limb_v<_Tp, _FpType>)
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator-=(const _Tp __c) noexcept
  {
    ::cuda::__fpmp2_add_limb<_TypeAcc>(__mp2_hi_, __mp2_lo_, -static_cast<_FpType>(__c), &__mp2_hi_, &__mp2_lo_);
    return *this;
  }
  _CCCL_TEMPLATE(typename _Tp)
  _CCCL_REQUIRES(__fpmp2_is_limb_v<_Tp, _FpType>)
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator*=(const _Tp __c) noexcept
  {
    ::cuda::__fpmp2_mul_limb<_TypeAcc>(__mp2_hi_, __mp2_lo_, static_cast<_FpType>(__c), &__mp2_hi_, &__mp2_lo_);
    return *this;
  }
  _CCCL_TEMPLATE(typename _Tp)
  _CCCL_REQUIRES(__fpmp2_is_limb_v<_Tp, _FpType>)
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator/=(const _Tp __c) noexcept
  {
    ::cuda::__fpmp2_div_limb<_TypeAcc>(__mp2_hi_, __mp2_lo_, static_cast<_FpType>(__c), &__mp2_hi_, &__mp2_lo_);
    return *this;
  }

  // Compound assignment with a wide scalar: the binary operator followed by an assignment, so
  // that `x += c` compiles exactly where `x + c` does and gives its value. A constant that fits
  // one limb reaches the single-limb kernels through the mixed operators; any other value is
  // converted to a pair with both limbs there, as the cast converts it. A long double is
  // converted there too, so it is accepted here as well.
  _CCCL_TEMPLATE(typename _Tp)
  _CCCL_REQUIRES(__fpmp2_is_wide_scalar_v<_Tp, _FpType> || ::cuda::std::is_same_v<_Tp, long double>)
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator+=(const _Tp __c) noexcept
  {
    *this = *this + __c;
    return *this;
  }
  _CCCL_TEMPLATE(typename _Tp)
  _CCCL_REQUIRES(__fpmp2_is_wide_scalar_v<_Tp, _FpType> || ::cuda::std::is_same_v<_Tp, long double>)
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator-=(const _Tp __c) noexcept
  {
    *this = *this - __c;
    return *this;
  }
  _CCCL_TEMPLATE(typename _Tp)
  _CCCL_REQUIRES(__fpmp2_is_wide_scalar_v<_Tp, _FpType> || ::cuda::std::is_same_v<_Tp, long double>)
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator*=(const _Tp __c) noexcept
  {
    *this = *this * __c;
    return *this;
  }
  _CCCL_TEMPLATE(typename _Tp)
  _CCCL_REQUIRES(__fpmp2_is_wide_scalar_v<_Tp, _FpType> || ::cuda::std::is_same_v<_Tp, long double>)
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator/=(const _Tp __c) noexcept
  {
    *this = *this / __c;
    return *this;
  }

  // (neg)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2 operator-() const noexcept
  {
    fpmp2 __res;
    ::cuda::__fpmp2_neg(__mp2_hi_, __mp2_lo_, &__res.__mp2_hi_, &__res.__mp2_lo_);
    return __res;
  }

  /*
  // Comparison operators:
  */
  // equality (==)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool
  operator==(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    return ::cuda::__fpmp2_cmp_eq(__x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_);
  }
  // inequality (!=)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool
  operator!=(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    return ::cuda::__fpmp2_cmp_ne(__x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_);
  }
  // less than (<)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool
  operator<(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    return ::cuda::__fpmp2_cmp_lt(__x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_);
  }
  // greater than (>)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool
  operator>(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    return ::cuda::__fpmp2_cmp_gt(__x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_);
  }
  // less than or equal to (<=)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool
  operator<=(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    return ::cuda::__fpmp2_cmp_le(__x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_);
  }
  // greater than or equal to (>=)
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool
  operator>=(const fpmp2& __x, const fpmp2& __y) noexcept
  {
    return ::cuda::__fpmp2_cmp_ge(__x.__mp2_hi_, __x.__mp2_lo_, __y.__mp2_hi_, __y.__mp2_lo_);
  }

  // Prefix increment/decrement
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator++() noexcept
  {
    *this += _FpType{1};
    return *this;
  }
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator--() noexcept
  {
    *this -= _FpType{1};
    return *this;
  }
  // Postfix increment/decrement
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2 operator++(int) noexcept
  {
    fpmp2 __temp(*this);
    *this += _FpType{1};
    return __temp;
  }
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2 operator--(int) noexcept
  {
    fpmp2 __temp(*this);
    *this -= _FpType{1};
    return __temp;
  }
  // Compound assignment operators (multi-precision operand)
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator+=(const fpmp2& __other) noexcept
  {
    *this = *this + __other;
    return *this;
  }
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator-=(const fpmp2& __other) noexcept
  {
    *this = *this - __other;
    return *this;
  }
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator*=(const fpmp2& __other) noexcept
  {
    *this = *this * __other;
    return *this;
  }
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2& operator/=(const fpmp2& __other) noexcept
  {
    *this = *this / __other;
    return *this;
  }

  // Mixed arithmetic: a scalar that one limb holds exactly takes the single-limb kernels, by
  // its type (__fpmp2_is_limb_v) or, for a wide scalar the compiler knows the value of, by
  // that value (__fpmp2_value_fits_limb); a scalar dividend or any other scalar is converted
  // to the pair. The value test sits behind _CCCL_IS_CONSTANT_P so that it never executes: a
  // run-time scalar is converted with no test.
  // === mul ===
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend fpmp2 operator*(const _T1& __x, const _T2& __y) noexcept
  {
    if constexpr (__fpmp2_is_limb_v<_T2, _FpType>)
    {
      fpmp2 __res;
      ::cuda::__fpmp2_mul_limb<_TypeAcc>(
        __x.__mp2_hi_, __x.__mp2_lo_, static_cast<_FpType>(__y), &__res.__mp2_hi_, &__res.__mp2_lo_);
      return __res;
    }
    else if constexpr (__fpmp2_is_limb_v<_T1, _FpType>)
    {
      return __y * __x;
    }
    else
    {
      if constexpr (__fpmp2_is_wide_scalar_v<_T2, _FpType>)
      {
        if (_CCCL_IS_CONSTANT_P(__y) && ::cuda::__fpmp2_value_fits_limb<_FpType>(__y))
        {
          return __x * static_cast<_FpType>(__y);
        }
      }
      else if constexpr (__fpmp2_is_wide_scalar_v<_T1, _FpType>)
      {
        if (_CCCL_IS_CONSTANT_P(__x) && ::cuda::__fpmp2_value_fits_limb<_FpType>(__x))
        {
          return __y * static_cast<_FpType>(__x);
        }
      }
      return fpmp2(__x) * fpmp2(__y);
    }
  }
  // === div ===
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend fpmp2 operator/(const _T1& __x, const _T2& __y) noexcept
  {
    if constexpr (__fpmp2_is_limb_v<_T2, _FpType>)
    {
      fpmp2 __res;
      ::cuda::__fpmp2_div_limb<_TypeAcc>(
        __x.__mp2_hi_, __x.__mp2_lo_, static_cast<_FpType>(__y), &__res.__mp2_hi_, &__res.__mp2_lo_);
      return __res;
    }
    else
    {
      if constexpr (__fpmp2_is_wide_scalar_v<_T2, _FpType>)
      {
        if (_CCCL_IS_CONSTANT_P(__y) && ::cuda::__fpmp2_value_fits_limb<_FpType>(__y))
        {
          return __x / static_cast<_FpType>(__y);
        }
      }
      return fpmp2(__x) / fpmp2(__y);
    }
  }
  // === add ===
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend fpmp2 operator+(const _T1& __x, const _T2& __y) noexcept
  {
    if constexpr (__fpmp2_is_limb_v<_T2, _FpType>)
    {
      fpmp2 __res;
      ::cuda::__fpmp2_add_limb<_TypeAcc>(
        __x.__mp2_hi_, __x.__mp2_lo_, static_cast<_FpType>(__y), &__res.__mp2_hi_, &__res.__mp2_lo_);
      return __res;
    }
    else if constexpr (__fpmp2_is_limb_v<_T1, _FpType>)
    {
      return __y + __x;
    }
    else
    {
      if constexpr (__fpmp2_is_wide_scalar_v<_T2, _FpType>)
      {
        if (_CCCL_IS_CONSTANT_P(__y) && ::cuda::__fpmp2_value_fits_limb<_FpType>(__y))
        {
          return __x + static_cast<_FpType>(__y);
        }
      }
      else if constexpr (__fpmp2_is_wide_scalar_v<_T1, _FpType>)
      {
        if (_CCCL_IS_CONSTANT_P(__x) && ::cuda::__fpmp2_value_fits_limb<_FpType>(__x))
        {
          return __y + static_cast<_FpType>(__x);
        }
      }
      return fpmp2(__x) + fpmp2(__y);
    }
  }
  // === sub ===
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend fpmp2 operator-(const _T1& __x, const _T2& __y) noexcept
  {
    if constexpr (__fpmp2_is_limb_v<_T2, _FpType>)
    {
      fpmp2 __res;
      ::cuda::__fpmp2_add_limb<_TypeAcc>(
        __x.__mp2_hi_, __x.__mp2_lo_, -static_cast<_FpType>(__y), &__res.__mp2_hi_, &__res.__mp2_lo_);
      return __res;
    }
    else if constexpr (__fpmp2_is_limb_v<_T1, _FpType>)
    {
      fpmp2 __res;
      ::cuda::__fpmp2_add_limb<_TypeAcc>(
        -__y.__mp2_hi_, -__y.__mp2_lo_, static_cast<_FpType>(__x), &__res.__mp2_hi_, &__res.__mp2_lo_);
      return __res;
    }
    else
    {
      if constexpr (__fpmp2_is_wide_scalar_v<_T2, _FpType>)
      {
        if (_CCCL_IS_CONSTANT_P(__y) && ::cuda::__fpmp2_value_fits_limb<_FpType>(__y))
        {
          return __x - static_cast<_FpType>(__y);
        }
      }
      else if constexpr (__fpmp2_is_wide_scalar_v<_T1, _FpType>)
      {
        if (_CCCL_IS_CONSTANT_P(__x) && ::cuda::__fpmp2_value_fits_limb<_FpType>(__x))
        {
          return static_cast<_FpType>(__x) - __y;
        }
      }
      return fpmp2(__x) - fpmp2(__y);
    }
  }
  // equality (==)
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool operator==(const _T1& __x, const _T2& __y) noexcept
  {
    return fpmp2(__x) == fpmp2(__y);
  }
  // inequality (!=)
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool operator!=(const _T1& __x, const _T2& __y) noexcept
  {
    return fpmp2(__x) != fpmp2(__y);
  }
  // less than (<)
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool operator<(const _T1& __x, const _T2& __y) noexcept
  {
    return fpmp2(__x) < fpmp2(__y);
  }
  // greater than (>)
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool operator>(const _T1& __x, const _T2& __y) noexcept
  {
    return fpmp2(__x) > fpmp2(__y);
  }
  // less than or equal to (<=)
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool operator<=(const _T1& __x, const _T2& __y) noexcept
  {
    return fpmp2(__x) <= fpmp2(__y);
  }
  // greater than or equal to (>=)
  _CCCL_TEMPLATE(typename _T1, typename _T2)
  _CCCL_REQUIRES(((::cuda::std::is_same_v<_T1, fpmp2> || ::cuda::std::is_same_v<_T2, fpmp2>)
                  && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE friend bool operator>=(const _T1& __x, const _T2& __y) noexcept
  {
    return fpmp2(__x) >= fpmp2(__y);
  }

private:
#if _CCCL_CUDA_COMPILATION()
  // See the note on the forward declarations above: the atomics pass the addresses
  // of __mp2_hi_ and __mp2_lo_ to the flat (hi*, lo*) interface.
  template <typename _Up, fpmp2_accuracy _Acc>
  friend _CCCL_DEVICE_API fpmp2<_Up, _Acc> atomicAdd(fpmp2<_Up, _Acc>*, const fpmp2<_Up, _Acc>&) noexcept;
  template <typename _Up, fpmp2_accuracy _Acc>
  friend _CCCL_DEVICE_API fpmp2<_Up, _Acc> atomicSub(fpmp2<_Up, _Acc>*, const fpmp2<_Up, _Acc>&) noexcept;
#endif // _CCCL_CUDA_COMPILATION()

  // Wider-than-FpType splits, used by the delegating constructors above. Plain casts
  // during constant evaluation, the arithmetic primitive at run time. Where the
  // compiler cannot tell the two apart (no __builtin_is_constant_evaluated, so
  // pre-GCC-9 hosts and tile mode) _CCCL_IF_CONSTEVAL_DEFAULT selects the cast and
  // discards the run-time branch, which GCC 7 needs in order to accept the split as
  // constexpr at all: it rejects the function as soon as the body mentions a
  // non-constexpr call, reachable or not.
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr fpmp2 __split_double(double __d) noexcept
  {
    _CCCL_IF_CONSTEVAL_DEFAULT
    {
      // A double that does not round to a finite float gives the infinity or the NaN as the
      // head and a +0 tail. Neither a cast of a finite double beyond the float range nor the
      // difference of two infinities is a constant expression for every compiler, and the
      // difference would make the tail an infinity or a NaN. The NaN is taken first: an
      // ordered comparison with a NaN is not a constant expression for every compiler either.
      if (::cuda::std::isnan(__d))
      {
        return fpmp2{(_FpType) __d, _FpType{0}};
      }
      constexpr double __overflow = 0x1.ffffffp+127; // the least double that rounds to +inf
      if (__d >= __overflow)
      {
        return fpmp2{::cuda::std::numeric_limits<_FpType>::infinity(), _FpType{0}};
      }
      if (__d <= -__overflow)
      {
        return fpmp2{-::cuda::std::numeric_limits<_FpType>::infinity(), _FpType{0}};
      }
      const _FpType __hi = (_FpType) __d;
      return fpmp2{__hi, (_FpType) (__d - (double) __hi)};
    }
    else
    {
      _FpType __hi{};
      _FpType __lo{};
      if constexpr (_TypeAcc == fpmp2_accuracy::high)
      {
        ::cuda::__fpmp2_high_from_double<_FpType>(__d, &__hi, &__lo);
      }
      else
      {
        ::cuda::__fpmp2_from_double(__d, &__hi, &__lo);
      }
      return fpmp2{__hi, __lo};
    }
  }

  // Plain casts in both evaluations, see the long double constructor. fp32mp2 rounds the
  // source to double first.
  //
  // The x87 format reaches 10^4932, so a source beyond the range of _FpType is an ordinary
  // input here. It gives the infinity as the head and a +0 tail, where the difference of
  // the split would be an infinity of the other sign. The test comes before the cast,
  // because the cast of a finite value that rounds to an infinity is not a constant
  // expression for NVRTC. A source rounds to an infinity when its magnitude reaches
  // max + ulp(max) / 2. The test is a difference, which is exact up to 2 * max and cannot
  // overflow where long double is no wider than _FpType. A NaN is kept out of the test and
  // out of the tail by an equality test alone: arithmetic on a NaN is not a constant
  // expression for Clang, and neither is an ordered comparison of one for GCC 7.
  _CCCL_BEGIN_NV_DIAG_SUPPRESS(20208) // long double treated as double
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr fpmp2 __split_long_double(long double __d) noexcept
  {
    const long double __src = __fpmp2_is_fp32_v<_FpType> ? static_cast<long double>(static_cast<double>(__d)) : __d;
    constexpr _FpType __max_limb = (::cuda::std::numeric_limits<_FpType>::max)();
    // ulp(max) / 2. max is 2^emax * (2 - eps), so the quotient is 2^emax exactly.
    constexpr _FpType __max_half_ulp = __max_limb / (2 - ::cuda::std::numeric_limits<_FpType>::epsilon())
                                     * (::cuda::std::numeric_limits<_FpType>::epsilon() / 2);
    if (__src == __src
        && (__src < 0 ? -__src : __src) - static_cast<long double>(__max_limb)
             >= static_cast<long double>(__max_half_ulp))
    {
      return fpmp2{__src < 0 ? -::cuda::std::numeric_limits<_FpType>::infinity()
                             : ::cuda::std::numeric_limits<_FpType>::infinity(),
                   _FpType(0)};
    }
    const _FpType __hi = static_cast<_FpType>(__src);
    return fpmp2{__hi, __src != __src ? _FpType(0) : static_cast<_FpType>(__src - static_cast<long double>(__hi))};
  }
  _CCCL_END_NV_DIAG_SUPPRESS()

#if _CCCL_FPMP_FP128_ENABLE == 1
#  if _CCCL_FPMP_FP128_IS_LONG_DOUBLE == 0 // otherwise __split_long_double is the split
  [[nodiscard]] _CCCL_FPMP_FP128_API static constexpr fpmp2 __split_quad(__fpmp_fp128 __d) noexcept
  {
    _CCCL_IF_CONSTEVAL_DEFAULT
    {
      return fpmp2{(_FpType) __d, (_FpType) (__d - (__fpmp_fp128) (_FpType) __d)};
    }
    else
    {
      _FpType __hi{};
      _FpType __lo{};
      ::cuda::__fpmp2_from_quad(__d, &__hi, &__lo);
      return fpmp2{__hi, __lo};
    }
  }
#  endif // _CCCL_FPMP_FP128_IS_LONG_DOUBLE == 0

#  if _CCCL_FPMP_HAS_IEC_FLOAT128 == 1
  // Dekker split in _Float128. Cannot reuse __split_quad: GCC does not convert
  // _Float128 to __fpmp_fp128 when those are distinct types.
  [[nodiscard]] _CCCL_FPMP_FP128_API static constexpr fpmp2 __split_iec_fp128(_Float128 __d) noexcept
  {
    return fpmp2{(_FpType) __d, (_FpType) (__d - (_Float128) (_FpType) __d)};
  }
#  endif // _CCCL_FPMP_HAS_IEC_FLOAT128 == 1
#endif // _CCCL_FPMP_FP128_ENABLE == 1

  // Signedness-overloaded integer setters: the width-canonical value produced by the
  // integer constructor selects the matching signed/unsigned fixed-width builtin, so
  // the constructor body needs no signedness branch.
  _CCCL_HOST_DEVICE_API void __set_from_int32(int32_t __i) noexcept
  {
    ::cuda::__fpmp2_from_int(__i, &__mp2_hi_, &__mp2_lo_);
  }
  _CCCL_HOST_DEVICE_API void __set_from_int32(uint32_t __i) noexcept
  {
    ::cuda::__fpmp2_from_uint(__i, &__mp2_hi_, &__mp2_lo_);
  }
  _CCCL_HOST_DEVICE_API void __set_from_int64(int64_t __i) noexcept
  {
    ::cuda::__fpmp2_from_ll(__i, &__mp2_hi_, &__mp2_lo_);
  }
  _CCCL_HOST_DEVICE_API void __set_from_int64(uint64_t __i) noexcept
  {
    ::cuda::__fpmp2_from_ull(__i, &__mp2_hi_, &__mp2_lo_);
  }

  // Shared body of the two integer constructors, which differ only in explicitness.
  template <class _Tp>
  _CCCL_HOST_DEVICE_API void __set_from_integer(_Tp __i) noexcept
  {
    if constexpr (::cuda::std::__num_bits_v<_Tp> <= 32)
    {
      __set_from_int32(static_cast<::cuda::std::__make_nbit_int_t<32, ::cuda::std::is_signed_v<_Tp>>>(__i));
    }
    else
    {
      __set_from_int64(static_cast<::cuda::std::__make_nbit_int_t<64, ::cuda::std::is_signed_v<_Tp>>>(__i));
    }
  }

  // Signedness-overloaded integer getters (mirror of the setters): the width-canonical
  // type from the conversion operator selects the matching signed/unsigned builtin, so
  // the operator body needs no signedness branch. Static + (hi, lo) by value so a single
  // overload set serves both the const and const volatile conversion operators.
  _CCCL_HOST_DEVICE_API static int32_t __to_integer(int32_t, _FpType __hi, _FpType __lo) noexcept
  {
    return ::cuda::__fpmp2_to_int(__hi, __lo);
  }
  _CCCL_HOST_DEVICE_API static uint32_t __to_integer(uint32_t, _FpType __hi, _FpType __lo) noexcept
  {
    return ::cuda::__fpmp2_to_uint(__hi, __lo);
  }
  _CCCL_HOST_DEVICE_API static int64_t __to_integer(int64_t, _FpType __hi, _FpType __lo) noexcept
  {
    return ::cuda::__fpmp2_to_ll(__hi, __lo);
  }
  _CCCL_HOST_DEVICE_API static uint64_t __to_integer(uint64_t, _FpType __hi, _FpType __lo) noexcept
  {
    return ::cuda::__fpmp2_to_ull(__hi, __lo);
  }

  /*
  // Internal storage - two floats (hi, lo) representing double-float precision
  */
  _FpType __mp2_hi_;
  _FpType __mp2_lo_;
}; // class fpmp2

/*********************************************************************
 * Accuracy-explicit arithmetic free functions
 *
 * Allow overriding the arithmetic method for a single operation
 * without changing the type, e.g.:
 *   using ffloat = fp32mp2_low;
 *   ffloat x = sub<fpmp2_accuracy::high>(a, b);  // accurate sub, result stays ffloat
 *
 * This avoids instantiating a second fpmp2 specialization and
 * the associated register pressure on GPU.
 *
 * Two forms are provided per operation:
 *   - Strict form: both/all operands are fpmp2<FpType, met>. Used
 *     when types are already matched.
 *   - Mixed form (one template, symmetric): accepts any combination where
 *     at least one operand is fpmp2 and at least one is a built-in
 *     arithmetic type. A scalar that one limb holds exactly, other than a
 *     dividend, takes the single-limb kernels; any other arithmetic side is
 *     converted to the fpmp2 side via its (implicit/explicit) constructor,
 *     then dispatched to the strict form. Examples:
 *       ffloat x = sub<fpmp2_accuracy::high>(a, 1.0f);  // ffloat - float
 *       ffloat y = sub<fpmp2_accuracy::high>(1.0f, a);  // float  - ffloat
 *
 * The predicate "at least one is fpmp2 AND at least one is
 * arithmetic" is the same disjoint-categories trick used by the operator
 * overloads above, so one symmetric template suffices to cover both
 * argument orders without ambiguity against the strict form.
 *
 * add_scaled(x, y, k), x + k * y for an exact k * y, has no operator to
 * override. It comes with the level spelled out and without, at the
 * level of the operands, as fma and mad do. scale_exact(x, k), k * x for
 * an exact k * x, sits with them although it takes no level: its result
 * is exact, so there is none to choose.
 *********************************************************************/

// Trait: detect any specialization of fpmp2<FpType, met>.
// __fpmp_-prefixed to avoid polluting the global namespace.

template <typename _Tp>
inline constexpr bool __fpmp_is_fpmp2_v = false;
template <typename _FpType, fpmp2_accuracy _TypeAcc>
inline constexpr bool __fpmp_is_fpmp2_v<fpmp2<_FpType, _TypeAcc>> = true;

template <typename _Tp>
struct __fpmp2_element
{};
template <typename _FpType, fpmp2_accuracy _TypeAcc>
struct __fpmp2_element<fpmp2<_FpType, _TypeAcc>>
{
  using type = _FpType;
};

// The accuracy-selecting functions below with a scalar that one limb holds exactly.
template <fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
__fpmp2_add_scalar(const fpmp2<_FpType, _TypeAcc>& __x, const _FpType __c) noexcept
{
  _FpType __rhi, __rlo;
  ::cuda::__fpmp2_add_limb<_Acc>(__x.hi(), __x.lo(), __c, &__rhi, &__rlo);
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}
template <fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
__fpmp2_mul_scalar(const fpmp2<_FpType, _TypeAcc>& __x, const _FpType __c) noexcept
{
  _FpType __rhi, __rlo;
  ::cuda::__fpmp2_mul_limb<_Acc>(__x.hi(), __x.lo(), __c, &__rhi, &__rlo);
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}
template <fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
__fpmp2_div_scalar(const fpmp2<_FpType, _TypeAcc>& __x, const _FpType __c) noexcept
{
  _FpType __rhi, __rlo;
  ::cuda::__fpmp2_div_limb<_Acc>(__x.hi(), __x.lo(), __c, &__rhi, &__rlo);
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

/*********************************************************************
 * Standard-named free functions (renormalize / sqrt / rsqrt / fma /
 * mad). These are plain non-friend free functions: they read the
 * operands through the public hi()/lo() accessors and build the result
 * with the public (hi, lo) constructor, so they need no friendship.
 * (The arithmetic/comparison operators remain friends.)
 *
 * The ones that share a name with a math function on double - sqrt,
 * rsqrt, fma, mad - are meant to be called unqualified, so that code
 * being ported keeps its call sites when double is swapped for fpmp2:
 * ADL finds them, and they beat the <cmath> overloads because taking
 * the operand as-is is an exact match while reaching ::sqrt(double)
 * costs a user-defined conversion.
 *
 * They are at namespace scope rather than being hidden friends so that
 * the qualified spelling works too, which is what renormalize needs:
 * having no counterpart on double, it only ever appears in code written
 * against this header, where cuda::renormalize(x) is the
 * clearer form. The accuracy-selecting add/sub/mul/div/fma below have no
 * choice in the matter - a call that spells out its template argument,
 * add<fpmp2_accuracy::high>(a, b), needs the name found by ordinary
 * lookup to parse as a template-id before C++20 - and being SDK-specific
 * too, they are written qualified for the same reason.
 *********************************************************************/

template <typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
renormalize(const fpmp2<_FpType, _TypeAcc>& __x) noexcept
{
  _FpType __rhi, __rlo;
  ::cuda::__fpmp2_renormalize(__x.hi(), __x.lo(), &__rhi, &__rlo);
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

template <typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline fpmp2<_FpType, _TypeAcc> sqrt(const fpmp2<_FpType, _TypeAcc>& __x) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_TypeAcc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_sqrt_scaled(__x.hi(), __x.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_sqrt(__x.hi(), __x.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

template <typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline fpmp2<_FpType, _TypeAcc> rsqrt(const fpmp2<_FpType, _TypeAcc>& __x) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_TypeAcc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_rsqrt_scaled(__x.hi(), __x.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_rsqrt(__x.hi(), __x.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

template <typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
fma(const fpmp2<_FpType, _TypeAcc>& __x,
    const fpmp2<_FpType, _TypeAcc>& __y,
    const fpmp2<_FpType, _TypeAcc>& __z) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_TypeAcc == fpmp2_accuracy::low)
  {
    ::cuda::__fpmp2_low_fma(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  else if constexpr (_TypeAcc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_fma(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_fma(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

_CCCL_TEMPLATE(typename _T1, typename _T2, typename _T3)
_CCCL_REQUIRES(
  ((__fpmp_is_fpmp2_v<_T1> || __fpmp_is_fpmp2_v<_T2> || __fpmp_is_fpmp2_v<_T3>)
   && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2> || ::cuda::std::is_arithmetic_v<_T3>) ))
[[nodiscard]] _CCCL_HOST_DEVICE_API inline auto fma(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  using mp2 =
    ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T1>, _T1, ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T2>, _T2, _T3>>;
  return fma(mp2(__x), mp2(__y), mp2(__z));
}

template <typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
mad(const fpmp2<_FpType, _TypeAcc>& __x,
    const fpmp2<_FpType, _TypeAcc>& __y,
    const fpmp2<_FpType, _TypeAcc>& __z) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_TypeAcc == fpmp2_accuracy::low)
  {
    ::cuda::__fpmp2_low_mad(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  else if constexpr (_TypeAcc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_mad(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_mad(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

_CCCL_TEMPLATE(typename _T1, typename _T2, typename _T3)
_CCCL_REQUIRES(
  ((__fpmp_is_fpmp2_v<_T1> || __fpmp_is_fpmp2_v<_T2> || __fpmp_is_fpmp2_v<_T3>)
   && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2> || ::cuda::std::is_arithmetic_v<_T3>) ))
[[nodiscard]] _CCCL_HOST_DEVICE_API inline auto mad(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  using mp2 =
    ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T1>, _T1, ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T2>, _T2, _T3>>;
  return mad(mp2(__x), mp2(__y), mp2(__z));
}

template <fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
add(const fpmp2<_FpType, _TypeAcc>& __x, const fpmp2<_FpType, _TypeAcc>& __y) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_Acc == fpmp2_accuracy::low)
  {
    ::cuda::__fpmp2_low_add(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  else if constexpr (_Acc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_add(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_add(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

_CCCL_TEMPLATE(fpmp2_accuracy _Acc, typename _T1, typename _T2)
_CCCL_REQUIRES(((__fpmp_is_fpmp2_v<_T1> || __fpmp_is_fpmp2_v<_T2>)
                && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE auto add(const _T1& __x, const _T2& __y) noexcept
{
  using mp2               = ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T1>, _T1, _T2>;
  using _Fp _CCCL_NODEBUG = typename __fpmp2_element<mp2>::type;
  if constexpr (__fpmp2_is_limb_v<_T2, _Fp>)
  {
    return ::cuda::__fpmp2_add_scalar<_Acc>(__x, static_cast<_Fp>(__y));
  }
  else if constexpr (__fpmp2_is_limb_v<_T1, _Fp>)
  {
    return ::cuda::__fpmp2_add_scalar<_Acc>(__y, static_cast<_Fp>(__x));
  }
  else
  {
    if constexpr (__fpmp2_is_wide_scalar_v<_T2, _Fp>)
    {
      if (_CCCL_IS_CONSTANT_P(__y) && ::cuda::__fpmp2_value_fits_limb<_Fp>(__y))
      {
        return ::cuda::__fpmp2_add_scalar<_Acc>(__x, static_cast<_Fp>(__y));
      }
    }
    else if constexpr (__fpmp2_is_wide_scalar_v<_T1, _Fp>)
    {
      if (_CCCL_IS_CONSTANT_P(__x) && ::cuda::__fpmp2_value_fits_limb<_Fp>(__x))
      {
        return ::cuda::__fpmp2_add_scalar<_Acc>(__y, static_cast<_Fp>(__x));
      }
    }
    return add<_Acc>(mp2(__x), mp2(__y));
  }
}

template <fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
sub(const fpmp2<_FpType, _TypeAcc>& __x, const fpmp2<_FpType, _TypeAcc>& __y) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_Acc == fpmp2_accuracy::low)
  {
    ::cuda::__fpmp2_low_sub(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  else if constexpr (_Acc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_sub(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_sub(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

_CCCL_TEMPLATE(fpmp2_accuracy _Acc, typename _T1, typename _T2)
_CCCL_REQUIRES(((__fpmp_is_fpmp2_v<_T1> || __fpmp_is_fpmp2_v<_T2>)
                && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE auto sub(const _T1& __x, const _T2& __y) noexcept
{
  using mp2               = ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T1>, _T1, _T2>;
  using _Fp _CCCL_NODEBUG = typename __fpmp2_element<mp2>::type;
  if constexpr (__fpmp2_is_limb_v<_T2, _Fp>)
  {
    return ::cuda::__fpmp2_add_scalar<_Acc>(__x, -static_cast<_Fp>(__y));
  }
  else if constexpr (__fpmp2_is_limb_v<_T1, _Fp>)
  {
    return ::cuda::__fpmp2_add_scalar<_Acc>(-__y, static_cast<_Fp>(__x));
  }
  else
  {
    if constexpr (__fpmp2_is_wide_scalar_v<_T2, _Fp>)
    {
      if (_CCCL_IS_CONSTANT_P(__y) && ::cuda::__fpmp2_value_fits_limb<_Fp>(__y))
      {
        return ::cuda::__fpmp2_add_scalar<_Acc>(__x, -static_cast<_Fp>(__y));
      }
    }
    else if constexpr (__fpmp2_is_wide_scalar_v<_T1, _Fp>)
    {
      if (_CCCL_IS_CONSTANT_P(__x) && ::cuda::__fpmp2_value_fits_limb<_Fp>(__x))
      {
        return ::cuda::__fpmp2_add_scalar<_Acc>(-__y, static_cast<_Fp>(__x));
      }
    }
    return sub<_Acc>(mp2(__x), mp2(__y));
  }
}

//! @brief Adds a pair and a multiple of another, <tt>x + m * y</tt>, at the cost of <tt>x + y</tt>.
//!
//! The addition of the level @c _Acc with the multiplier folded into its operations, so that the product is never
//! formed. The result is that of adding @c __x and the pair <tt>(m * y.hi(), m * y.lo())</tt> at that level, bit
//! for bit: with a multiplier of 1 it is <tt>x + y</tt>, with -1 it is <tt>x - y</tt>, and with 0 it is @c __x for
//! a finite @c __y, renormalized unless the level is low. A multiplier known only at run time can stand for a
//! branch. A multiplier that is not a power of two can meet the precondition as well, but the scaled pair of a
//! normalized @c __y can then have limbs that overlap by less than a bit, a state the error bounds of the addition,
//! which are stated for normalized operands, do not cover. The very top of the range is excepted from "bit for bit":
//! an intermediate overflows here where <tt>m * y.hi()</tt> is the largest finite number in magnitude, and in the
//! addition where <tt>x.hi()</tt> is, so for such operands one of the two is not finite where the other is.
//!
//! @tparam _Acc The accuracy level of the addition, whatever the level of the operands
//! @param __x The pair added to
//! @param __y The pair multiplied, of the type of @c __x
//! @param __m The multiplier, a scalar that one limb of the pair holds exactly by its type
//! @return <tt>x + m * y</tt>, a pair of the type of @c __x
//! @pre <tt>m * y.hi()</tt> and <tt>m * y.lo()</tt> are exact, as they are for a multiplier of 0, +-1 or any other
//! power of two. Checked by @c _CCCL_ASSERT, for finite operands; the check is the rounding error of each product
//! and misses one that underflows to zero.
_CCCL_TEMPLATE(fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc, typename _Mp)
_CCCL_REQUIRES(__fpmp2_is_limb_v<_Mp, _FpType>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
add_scaled(const fpmp2<_FpType, _TypeAcc>& __x, const fpmp2<_FpType, _TypeAcc>& __y, const _Mp __m) noexcept
{
  const _FpType __scale = static_cast<_FpType>(__m);
  _CCCL_ASSERT(::cuda::__fpmp_two_sum_scaled_precondition(__x.hi(), __y.hi(), __scale)
                 && ::cuda::__fpmp_two_sum_scaled_precondition(__x.lo(), __y.lo(), __scale),
               "cuda::add_scaled: m * y must be exact, as it is for m = 0, +-1 or another power of two");
  _FpType __rhi;
  _FpType __rlo;
  ::cuda::__fpmp2_add_scaled<_Acc>(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __scale, &__rhi, &__rlo);
  return fpmp2<_FpType, _TypeAcc>{__rhi, __rlo};
}

//! @brief Adds a pair and a multiple of another, <tt>x + m * y</tt>, at the accuracy level of the pair type.
//!
//! As the form that names the level, with the level of the operands: that of @c operator+ on them.
//!
//! @param __x The pair added to
//! @param __y The pair multiplied, of the type of @c __x
//! @param __m The multiplier, a scalar that one limb of the pair holds exactly by its type
//! @return <tt>x + m * y</tt>, a pair of the type of @c __x
//! @pre <tt>m * y.hi()</tt> and <tt>m * y.lo()</tt> are exact, as they are for a multiplier of 0, +-1 or any other
//! power of two. Checked by @c _CCCL_ASSERT, for finite operands; the check is the rounding error of each product
//! and misses one that underflows to zero.
_CCCL_TEMPLATE(typename _FpType, fpmp2_accuracy _TypeAcc, typename _Mp)
_CCCL_REQUIRES(__fpmp2_is_limb_v<_Mp, _FpType>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
add_scaled(const fpmp2<_FpType, _TypeAcc>& __x, const fpmp2<_FpType, _TypeAcc>& __y, const _Mp __m) noexcept
{
  return ::cuda::add_scaled<_TypeAcc>(__x, __y, __m);
}

template <fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
mul(const fpmp2<_FpType, _TypeAcc>& __x, const fpmp2<_FpType, _TypeAcc>& __y) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_Acc == fpmp2_accuracy::low)
  {
    ::cuda::__fpmp2_low_mul(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  else if constexpr (_Acc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_mul(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_mul(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

_CCCL_TEMPLATE(fpmp2_accuracy _Acc, typename _T1, typename _T2)
_CCCL_REQUIRES(((__fpmp_is_fpmp2_v<_T1> || __fpmp_is_fpmp2_v<_T2>)
                && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE auto mul(const _T1& __x, const _T2& __y) noexcept
{
  using mp2               = ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T1>, _T1, _T2>;
  using _Fp _CCCL_NODEBUG = typename __fpmp2_element<mp2>::type;
  if constexpr (__fpmp2_is_limb_v<_T2, _Fp>)
  {
    return ::cuda::__fpmp2_mul_scalar<_Acc>(__x, static_cast<_Fp>(__y));
  }
  else if constexpr (__fpmp2_is_limb_v<_T1, _Fp>)
  {
    return ::cuda::__fpmp2_mul_scalar<_Acc>(__y, static_cast<_Fp>(__x));
  }
  else
  {
    if constexpr (__fpmp2_is_wide_scalar_v<_T2, _Fp>)
    {
      if (_CCCL_IS_CONSTANT_P(__y) && ::cuda::__fpmp2_value_fits_limb<_Fp>(__y))
      {
        return ::cuda::__fpmp2_mul_scalar<_Acc>(__x, static_cast<_Fp>(__y));
      }
    }
    else if constexpr (__fpmp2_is_wide_scalar_v<_T1, _Fp>)
    {
      if (_CCCL_IS_CONSTANT_P(__x) && ::cuda::__fpmp2_value_fits_limb<_Fp>(__x))
      {
        return ::cuda::__fpmp2_mul_scalar<_Acc>(__y, static_cast<_Fp>(__x));
      }
    }
    return mul<_Acc>(mp2(__x), mp2(__y));
  }
}

//! @brief Multiplies a pair by a scalar whose products with its limbs are exact, <tt>m * x</tt>, in two operations.
//!
//! The pair <tt>(m * x.hi(), m * x.lo())</tt>, where <tt>x * m</tt> takes three operations at low accuracy and six
//! otherwise. The result is exact, so there is no accuracy level to name, and nothing is renormalized. With a
//! multiplier of 0, +-1 or another power of two the limbs keep the relation they have, so a normalized pair stays
//! normalized, and a pair whose @c hi() is <tt>hi() + lo()</tt> rounded, the state every operation at mid and high
//! accuracy returns, gets the bits of <tt>x * m</tt> at every level. Any other pair is left as it is, where
//! <tt>x * m</tt> renormalizes it unless the level is low: a pair with overlapping limbs, and a normalized one on the
//! tie, whose @c lo() is exactly half a unit in the last place of @c hi() and whose <tt>hi() + lo()</tt> rounds to
//! the neighbor of @c hi(), as @c fast_two_fma can return. A multiplier that is not a power of two can meet the
//! precondition as well and scales the value as exactly, but can leave the limbs of a normalized pair overlapping by
//! less than a bit: in @c float, <tt>(1, 1.5 * 2^-25)</tt> times 1.5 is <tt>(1.5, 1.125 * 2^-24)</tt>. Call
//! @c renormalize on such a result where a normalized pair is needed; <tt>x * m</tt> returns one at mid and high
//! accuracy only. With a multiplier of 0 the result is zero for a finite @c __x, and with -1 it is <tt>-x</tt>: a
//! multiplier known only at run time can stand for a branch. It is the companion of @c add_scaled, for a term that
//! is not added at once.
//!
//! @param __x The pair multiplied
//! @param __m The multiplier, a scalar that one limb of the pair holds exactly by its type
//! @return <tt>m * x</tt>, a pair of the type of @c __x
//! @pre <tt>m * x.hi()</tt> and <tt>m * x.lo()</tt> are exact, as they are for a multiplier of 0, +-1 or any other
//! power of two. Checked by @c _CCCL_ASSERT, for finite operands; the check is the rounding error of each product
//! and misses one that underflows to zero.
_CCCL_TEMPLATE(typename _FpType, fpmp2_accuracy _TypeAcc, typename _Mp)
_CCCL_REQUIRES(__fpmp2_is_limb_v<_Mp, _FpType>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
scale_exact(const fpmp2<_FpType, _TypeAcc>& __x, const _Mp __m) noexcept
{
  const _FpType __scale = static_cast<_FpType>(__m);
  _CCCL_ASSERT(::cuda::__fpmp_exact_product_precondition(__x.hi(), __scale)
                 && ::cuda::__fpmp_exact_product_precondition(__x.lo(), __scale),
               "cuda::scale_exact: m * x must be exact, as it is for m = 0, +-1 or another power of two");
  _FpType __rhi;
  _FpType __rlo;
  ::cuda::__fpmp2_scale_exact(__x.hi(), __x.lo(), __scale, &__rhi, &__rlo);
  return fpmp2<_FpType, _TypeAcc>{__rhi, __rlo};
}

template <fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
div(const fpmp2<_FpType, _TypeAcc>& __x, const fpmp2<_FpType, _TypeAcc>& __y) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_Acc == fpmp2_accuracy::low)
  {
    ::cuda::__fpmp2_low_div(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  else if constexpr (_Acc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_div(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_div(__x.hi(), __x.lo(), __y.hi(), __y.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

_CCCL_TEMPLATE(fpmp2_accuracy _Acc, typename _T1, typename _T2)
_CCCL_REQUIRES(((__fpmp_is_fpmp2_v<_T1> || __fpmp_is_fpmp2_v<_T2>)
                && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2>) ))
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE auto div(const _T1& __x, const _T2& __y) noexcept
{
  using mp2               = ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T1>, _T1, _T2>;
  using _Fp _CCCL_NODEBUG = typename __fpmp2_element<mp2>::type;
  if constexpr (__fpmp2_is_limb_v<_T2, _Fp>)
  {
    return ::cuda::__fpmp2_div_scalar<_Acc>(__x, static_cast<_Fp>(__y));
  }
  else
  {
    if constexpr (__fpmp2_is_wide_scalar_v<_T2, _Fp>)
    {
      if (_CCCL_IS_CONSTANT_P(__y) && ::cuda::__fpmp2_value_fits_limb<_Fp>(__y))
      {
        return ::cuda::__fpmp2_div_scalar<_Acc>(__x, static_cast<_Fp>(__y));
      }
    }
    return div<_Acc>(mp2(__x), mp2(__y));
  }
}

template <fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
fma(const fpmp2<_FpType, _TypeAcc>& __x,
    const fpmp2<_FpType, _TypeAcc>& __y,
    const fpmp2<_FpType, _TypeAcc>& __z) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_Acc == fpmp2_accuracy::low)
  {
    ::cuda::__fpmp2_low_fma(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  else if constexpr (_Acc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_fma(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_fma(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

_CCCL_TEMPLATE(fpmp2_accuracy _Acc, typename _T1, typename _T2, typename _T3)
_CCCL_REQUIRES(
  ((__fpmp_is_fpmp2_v<_T1> || __fpmp_is_fpmp2_v<_T2> || __fpmp_is_fpmp2_v<_T3>)
   && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2> || ::cuda::std::is_arithmetic_v<_T3>) ))
[[nodiscard]] _CCCL_HOST_DEVICE_API inline auto fma(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  using mp2 =
    ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T1>, _T1, ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T2>, _T2, _T3>>;
  return fma<_Acc>(mp2(__x), mp2(__y), mp2(__z));
}

template <fpmp2_accuracy _Acc, typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
mad(const fpmp2<_FpType, _TypeAcc>& __x,
    const fpmp2<_FpType, _TypeAcc>& __y,
    const fpmp2<_FpType, _TypeAcc>& __z) noexcept
{
  _FpType __rhi, __rlo;
  if constexpr (_Acc == fpmp2_accuracy::low)
  {
    ::cuda::__fpmp2_low_mad(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  else if constexpr (_Acc == fpmp2_accuracy::high)
  {
    ::cuda::__fpmp2_high_mad(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  else
  {
    ::cuda::__fpmp2_mad(__x.hi(), __x.lo(), __y.hi(), __y.lo(), __z.hi(), __z.lo(), &__rhi, &__rlo);
  }
  return fpmp2<_FpType, _TypeAcc>(__rhi, __rlo);
}

_CCCL_TEMPLATE(fpmp2_accuracy _Acc, typename _T1, typename _T2, typename _T3)
_CCCL_REQUIRES(
  ((__fpmp_is_fpmp2_v<_T1> || __fpmp_is_fpmp2_v<_T2> || __fpmp_is_fpmp2_v<_T3>)
   && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2> || ::cuda::std::is_arithmetic_v<_T3>) ))
[[nodiscard]] _CCCL_HOST_DEVICE_API inline auto mad(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  using mp2 =
    ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T1>, _T1, ::cuda::std::conditional_t<__fpmp_is_fpmp2_v<_T2>, _T2, _T3>>;
  return mad<_Acc>(mp2(__x), mp2(__y), mp2(__z));
}

/*********************************************************************
 * Error-free transformations of limbs
 *
 * The primitives the pair arithmetic above is built from, for code that
 * keeps its own (hi, lo) accumulators. Each takes limbs, float or double,
 * and returns a pair: hi() is one hardware operation, rounded once, and
 * lo() is the rounding error of that operation.
 *
 *   function                  hi()             lo() is            operations
 *   two_sum(a, b)             fl(a + b)        exact              6
 *   fast_two_sum(a, b)        fl(a + b)        exact              3
 *   two_prod(a, b)            fl(a * b)        exact              2
 *   two_sum_scaled(a, b, m)   fl(a + m * b)    exact              6
 *   fast_two_fma(x, y, s)     fl(x * y + s)    rounded once       3
 *
 * two_sum and two_prod assume nothing of their operands. The other three
 * save operations by assuming something of theirs, stated with each below,
 * and return a wrong lo() where the assumption does not hold. The
 * assumptions are checked by _CCCL_ASSERT, that is, only in a build that
 * enables the CCCL assertions (CCCL_ENABLE_ASSERTIONS, or a debug build),
 * and for finite operands only. Any other build carries no test.
 *
 * The range of the limb sets three limits. A hi() that overflows comes
 * with a lo() that is not finite either. At the very top of the range an
 * intermediate of two_sum or two_sum_scaled can overflow where hi() does
 * not, which leaves a lo() that is not finite beside a finite hi(): only
 * where a in two_sum, or m * b in two_sum_scaled, is the largest finite
 * number in magnitude. And a product whose error underflows loses the bits
 * below the smallest subnormal number; the check of an exact product is
 * that error, so it misses one that underflows to zero.
 *
 * The functions take no fpmp2 argument, so the accuracy tag of the result
 * cannot be deduced. As for icdf it is a defaulted template parameter:
 * two_sum(a, b) returns an fp32mp2 or an fp64mp2, and
 * two_sum<fpmp2_accuracy::low>(a, b) the low type. The pair is normalized
 * in every case, |lo()| being at most half a unit in the last place of
 * hi(), so it is a valid operand at any level. The lo() of fast_two_fma,
 * being rounded, can be exactly that half where hi() + lo() does not round
 * back to hi(). Taking built-in arguments only, the functions are not found
 * by ADL either, and are written qualified, as the other functions specific
 * to this header are.
 *
 * They are not constexpr: on the device the limb operations are compiler
 * intrinsics, which is what keeps them from being contracted or
 * reassociated.
 *********************************************************************/

//! @brief Adds two limbs and returns the rounded sum together with its rounding error.
//!
//! The 2Sum of Knuth, 6 operations. It assumes nothing of its operands. Only at the very top of the range, where
//! @c __a is the largest finite number in magnitude, can an intermediate overflow although the sum does not, which
//! leaves a @c lo() that is not finite beside a finite @c hi().
//!
//! @tparam _TypeAcc The accuracy level of the pair returned
//! @param __a The first limb, a @c float or a @c double
//! @param __b The second limb, of the type of @c __a
//! @return The pair whose @c hi() is <tt>a + b</tt> rounded and whose @c lo() is the error of that rounding, so that
//! <tt>hi() + lo()</tt> is <tt>a + b</tt> exactly
_CCCL_TEMPLATE(fpmp2_accuracy _TypeAcc = fpmp2_accuracy::def, typename _FpType)
_CCCL_REQUIRES(__fpmp2_is_supported_fp_v<_FpType>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
two_sum(const _FpType __a, const _FpType __b) noexcept
{
  _FpType __rlo;
  const _FpType __rhi = ::cuda::__fpmp_two_sum(__a, __b, &__rlo);
  return fpmp2<_FpType, _TypeAcc>{__rhi, __rlo};
}

//! @brief Adds two limbs as @c two_sum does, in half the operations, for operands in order of exponent.
//!
//! The Fast2Sum of Dekker, 3 operations. Where the precondition does not hold, @c lo() is wrong for most operands,
//! and @c two_sum is the function to call.
//!
//! @tparam _TypeAcc The accuracy level of the pair returned
//! @param __a The first limb, a @c float or a @c double
//! @param __b The second limb, of the type of @c __a
//! @return The pair whose @c hi() is <tt>a + b</tt> rounded and whose @c lo() is the error of that rounding
//! @pre @c __a is zero, or its exponent is not below that of @c __b, which <tt>|a| >= |b|</tt> ensures. A subnormal
//! number has the exponent of the smallest normal one.
_CCCL_TEMPLATE(fpmp2_accuracy _TypeAcc = fpmp2_accuracy::def, typename _FpType)
_CCCL_REQUIRES(__fpmp2_is_supported_fp_v<_FpType>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
fast_two_sum(const _FpType __a, const _FpType __b) noexcept
{
  _CCCL_ASSERT(::cuda::__fpmp_fast_two_sum_precondition(__a, __b),
               "cuda::fast_two_sum: a must be zero or have an exponent not below that of b");
  _FpType __rlo;
  const _FpType __rhi = ::cuda::__fpmp_fast_two_sum(__a, __b, &__rlo);
  return fpmp2<_FpType, _TypeAcc>{__rhi, __rlo};
}

//! @brief Multiplies two limbs and returns the rounded product together with its rounding error.
//!
//! The 2Mult with an fma, 2 operations. It holds for any operands whose product keeps its last bits above the
//! smallest subnormal number.
//!
//! @tparam _TypeAcc The accuracy level of the pair returned
//! @param __a The first limb, a @c float or a @c double
//! @param __b The second limb, of the type of @c __a
//! @return The pair whose @c hi() is <tt>a * b</tt> rounded and whose @c lo() is the error of that rounding, so that
//! <tt>hi() + lo()</tt> is <tt>a * b</tt> exactly
_CCCL_TEMPLATE(fpmp2_accuracy _TypeAcc = fpmp2_accuracy::def, typename _FpType)
_CCCL_REQUIRES(__fpmp2_is_supported_fp_v<_FpType>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
two_prod(const _FpType __a, const _FpType __b) noexcept
{
  _FpType __rlo;
  const _FpType __rhi = ::cuda::__fpmp_two_mult_fma(__a, __b, &__rlo);
  return fpmp2<_FpType, _TypeAcc>{__rhi, __rlo};
}

//! @brief Adds a limb and a multiple of another and returns the rounded sum together with its rounding error.
//!
//! A @c two_sum of @c __a and <tt>m * b</tt> in which the product is never formed: the multiplier goes into the two
//! fmas the transformation is written with, and costs no operation. With a multiplier of 1 the result is that of
//! @c two_sum, and with one of 0 it is <tt>(a, 0)</tt>, for a finite @c __b. As in @c two_sum, an intermediate can
//! overflow although the sum does not, here only where <tt>m * b</tt> is the largest finite number in magnitude.
//!
//! @tparam _TypeAcc The accuracy level of the pair returned
//! @param __a The limb added to, a @c float or a @c double
//! @param __b The limb multiplied, of the type of @c __a
//! @param __m The multiplier, of the type of @c __a
//! @return The pair whose @c hi() is <tt>a + m * b</tt> rounded and whose @c lo() is the error of that rounding
//! @pre <tt>m * b</tt> is exact, as it is for a multiplier of 0, +-1 or any other power of two
_CCCL_TEMPLATE(fpmp2_accuracy _TypeAcc = fpmp2_accuracy::def, typename _FpType)
_CCCL_REQUIRES(__fpmp2_is_supported_fp_v<_FpType>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
two_sum_scaled(const _FpType __a, const _FpType __b, const _FpType __m) noexcept
{
  _CCCL_ASSERT(::cuda::__fpmp_two_sum_scaled_precondition(__a, __b, __m),
               "cuda::two_sum_scaled: m * b must be exact, as it is for m = 0, +-1 or another power of two");
  _FpType __rlo;
  const _FpType __rhi = ::cuda::__fpmp_two_sum_scaled(__a, __b, __m, &__rlo);
  return fpmp2<_FpType, _TypeAcc>{__rhi, __rlo};
}

//! @brief Adds a product of two limbs to a third and returns the rounded sum together with its rounding error,
//! rounded.
//!
//! A @c fast_two_sum of @c __s and the unrounded product, 3 operations where a @c two_prod and a @c fast_two_sum
//! take 5: the step of a sum of products. The error of an fma can need two limbs, so @c lo() is that error rounded to
//! one: <tt>hi() + lo()</tt> is within <tt>u * |lo()|</tt> of <tt>x * y + s</tt>, @c u being the unit roundoff of
//! the limb, and equal to it where the error fits. Rounded, @c lo() can reach exactly half a unit in the last place
//! of @c hi(), which a normalized pair allows; <tt>hi() + lo()</tt> in one limb is then not always @c hi().
//!
//! @tparam _TypeAcc The accuracy level of the pair returned
//! @param __x The first factor, a @c float or a @c double
//! @param __y The second factor, of the type of @c __x
//! @param __s The limb the product is added to, of the type of @c __x
//! @return The pair whose @c hi() is <tt>x * y + s</tt> rounded and whose @c lo() is the error of that rounding,
//! rounded
//! @pre <tt>hi() - s</tt> is exact. It is for a zero @c __s and wherever @c hi() is within a factor of two of
//! @c __s, which <tt>|x * y| <= |s| / 2</tt> ensures: in particular while @c __s and @c hi() stay in one binade, as
//! an accumulator seeded above every partial sum does.
_CCCL_TEMPLATE(fpmp2_accuracy _TypeAcc = fpmp2_accuracy::def, typename _FpType)
_CCCL_REQUIRES(__fpmp2_is_supported_fp_v<_FpType>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE fpmp2<_FpType, _TypeAcc>
fast_two_fma(const _FpType __x, const _FpType __y, const _FpType __s) noexcept
{
  _CCCL_ASSERT(::cuda::__fpmp_fast_two_fma_precondition(__x, __y, __s),
               "cuda::fast_two_fma: fl(x * y + s) - s must be exact, as it is while the sum is within a factor of two "
               "of s");
  _FpType __rlo;
  const _FpType __rhi = ::cuda::__fpmp_fast_two_fma(__x, __y, __s, &__rlo);
  return fpmp2<_FpType, _TypeAcc>{__rhi, __rlo};
}

#if _CCCL_CUDA_COMPILATION()
/*
 * ============================================================================
 * Warp Shuffle Helpers (CUDA-only, header-only)
 * ============================================================================
 * Overloads of CUDA's modern __shfl_sync family for the fpmp2 pair.
 * Each shuffle operates independently on the (hi, lo) components: the same
 * mask, lane/delta, and width are used for both halves so the two parts of
 * a multi-precision value always travel together to the same destination lane.
 *
 * Mirrors CUDA's API exactly:
 *   __shfl_sync     (mask, var, srcLane,  width = warpSize)
 *   __shfl_xor_sync (mask, var, laneMask, width = warpSize)
 *   __shfl_down_sync(mask, var, delta,    width = warpSize)
 *   __shfl_up_sync  (mask, var, delta,    width = warpSize)
 *
 * Declared in cuda next to fpmp2, so ADL on an fpmp2 argument
 * finds them at an unqualified call site, exactly as it finds CUDA's built-in
 * scalar overloads for float/double.  The recursive calls are spelled
 * `::__shfl_sync(mask, var.hi(), ...)` to reach CUDA's global-namespace
 * overload rather than recursing into this template.
 *
 * Defined only for CUDA compilation; the warp shuffle primitives have no host
 * counterpart, so host-only translation units never see them.
 *
 * These are thread-cooperation primitives (not math), so they live in the core
 * header and are available via <cuda/fpmp>.
 * ============================================================================
 */

template <typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
__shfl_sync(unsigned mask, const fpmp2<_FpType, _TypeAcc>& var, int srcLane, int width = warpSize) noexcept
{
  return fpmp2<_FpType, _TypeAcc>(
    ::__shfl_sync(mask, var.hi(), srcLane, width), ::__shfl_sync(mask, var.lo(), srcLane, width));
}

template <typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
__shfl_xor_sync(unsigned mask, const fpmp2<_FpType, _TypeAcc>& var, int laneMask, int width = warpSize) noexcept
{
  return fpmp2<_FpType, _TypeAcc>(
    ::__shfl_xor_sync(mask, var.hi(), laneMask, width), ::__shfl_xor_sync(mask, var.lo(), laneMask, width));
}

template <typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
__shfl_down_sync(unsigned mask, const fpmp2<_FpType, _TypeAcc>& var, unsigned int delta, int width = warpSize) noexcept
{
  return fpmp2<_FpType, _TypeAcc>(
    ::__shfl_down_sync(mask, var.hi(), delta, width), ::__shfl_down_sync(mask, var.lo(), delta, width));
}

template <typename _FpType, fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
__shfl_up_sync(unsigned mask, const fpmp2<_FpType, _TypeAcc>& var, unsigned int delta, int width = warpSize) noexcept
{
  return fpmp2<_FpType, _TypeAcc>(
    ::__shfl_up_sync(mask, var.hi(), delta, width), ::__shfl_up_sync(mask, var.lo(), delta, width));
}

/*
 * ============================================================================
 * Freestanding Atomic Operations for fpmp2
 * ============================================================================
 * CUDA-style freestanding atomic functions that work with the fpmp2 class.
 * They dispatch to the templated impl (inline mode) or the extern-"C" ABI
 * symbols (library mode), so they work in both modes.
 *
 * fp32mp2 works on every supported architecture. fp64mp2 needs a 128-bit
 * compare-exchange, so it requires sm_90+ and PTX ISA 8.4+; calling it elsewhere
 * fails to link on __fpmp2_dd_atomic_requires_SM_90_and_ptx_isa_840.
 * ============================================================================
 */

// atomicAdd: Atomic addition for fpmp2
// Returns the old value before the addition
template <typename _FpType, fpmp2_accuracy _TypeAcc>
_CCCL_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
atomicAdd(fpmp2<_FpType, _TypeAcc>* address, const fpmp2<_FpType, _TypeAcc>& val) noexcept
{
  // The (hi*, lo*) pair comes from the members' own addresses, and the old value is
  // collected into locals and assembled on return. The two components are distinct
  // members rather than an array, so reaching the second one by incrementing a
  // pointer to the first is not valid, however the class happens to be laid out.
  _FpType __old_hi{};
  _FpType __old_lo{};
#  ifdef _CCCL_FPMP_USE_LIB
  // In library mode, call the library function directly
  if constexpr (__fpmp2_is_fp32_v<_FpType>)
  {
    ::cuda::__fp32mp2_atomicAdd(&address->__mp2_hi_, &address->__mp2_lo_, val.hi(), val.lo(), &__old_hi, &__old_lo);
  }
  else if constexpr (__fpmp2_is_fp64_v<_FpType>)
  {
    ::cuda::__fp64mp2_atomicAdd(&address->__mp2_hi_, &address->__mp2_lo_, val.hi(), val.lo(), &__old_hi, &__old_lo);
  }
#  else
  ::cuda::__fpmp2_atomicAdd(&address->__mp2_hi_, &address->__mp2_lo_, val.hi(), val.lo(), &__old_hi, &__old_lo);
#  endif
  return fpmp2<_FpType, _TypeAcc>{__old_hi, __old_lo};
}

// atomicSub: Atomic subtraction for fpmp2
// Returns the old value before the subtraction
template <typename _FpType, fpmp2_accuracy _TypeAcc>
_CCCL_DEVICE_API inline fpmp2<_FpType, _TypeAcc>
atomicSub(fpmp2<_FpType, _TypeAcc>* address, const fpmp2<_FpType, _TypeAcc>& val) noexcept
{
  // Same shape as atomicAdd above.
  _FpType __old_hi{};
  _FpType __old_lo{};
#  ifdef _CCCL_FPMP_USE_LIB
  // In library mode, call the library function directly
  if constexpr (__fpmp2_is_fp32_v<_FpType>)
  {
    ::cuda::__fp32mp2_atomicSub(&address->__mp2_hi_, &address->__mp2_lo_, val.hi(), val.lo(), &__old_hi, &__old_lo);
  }
  else if constexpr (__fpmp2_is_fp64_v<_FpType>)
  {
    ::cuda::__fp64mp2_atomicSub(&address->__mp2_hi_, &address->__mp2_lo_, val.hi(), val.lo(), &__old_hi, &__old_lo);
  }
#  else
  ::cuda::__fpmp2_atomicSub(&address->__mp2_hi_, &address->__mp2_lo_, val.hi(), val.lo(), &__old_hi, &__old_lo);
#  endif
  return fpmp2<_FpType, _TypeAcc>{__old_hi, __old_lo};
}

#endif // _CCCL_CUDA_COMPILATION()

/*********************************************************************
 * Aliases for the most common use cases
 *********************************************************************/
using fp32mp2      = fpmp2<float, fpmp2_accuracy::def>;
using fp32mp2_low  = fpmp2<float, fpmp2_accuracy::low>;
using fp32mp2_mid  = fpmp2<float, fpmp2_accuracy::mid>;
using fp32mp2_high = fpmp2<float, fpmp2_accuracy::high>;

using fp64mp2      = fpmp2<double, fpmp2_accuracy::def>;
using fp64mp2_low  = fpmp2<double, fpmp2_accuracy::low>;
using fp64mp2_mid  = fpmp2<double, fpmp2_accuracy::mid>;
using fp64mp2_high = fpmp2<double, fpmp2_accuracy::high>;
_CCCL_END_NAMESPACE_CUDA

// ============================================================================
// cuda::std overloads for sqrt / fma on the fpmp2 pair.
//
// A qualified cuda::std::sqrt / cuda::std::fma call suppresses ADL, so without
// these overloads it would silently narrow fpmp2 -> double and compute a
// native-double result. These forward to the cuda:: implementations
// (which unqualified / ADL calls already resolve to). The exact-type overloads
// cover pure fpmp2 arguments; the constrained fma overload handles mixed
// fpmp2 + built-in arithmetic operands. (mad has no cuda::std counterpart.)
// ============================================================================
_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _FpType, ::cuda::fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::fpmp2<_FpType, _TypeAcc>
sqrt(const ::cuda::fpmp2<_FpType, _TypeAcc>& __x) noexcept
{
  return ::cuda::sqrt(__x);
}

template <class _FpType, ::cuda::fpmp2_accuracy _TypeAcc>
[[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::fpmp2<_FpType, _TypeAcc>
fma(const ::cuda::fpmp2<_FpType, _TypeAcc>& __x,
    const ::cuda::fpmp2<_FpType, _TypeAcc>& __y,
    const ::cuda::fpmp2<_FpType, _TypeAcc>& __z) noexcept
{
  return ::cuda::fma(__x, __y, __z);
}

_CCCL_TEMPLATE(class _T1, class _T2, class _T3)
_CCCL_REQUIRES(
  ((::cuda::__fpmp_is_fpmp2_v<_T1> || ::cuda::__fpmp_is_fpmp2_v<_T2> || ::cuda::__fpmp_is_fpmp2_v<_T3>)
   && (::cuda::std::is_arithmetic_v<_T1> || ::cuda::std::is_arithmetic_v<_T2> || ::cuda::std::is_arithmetic_v<_T3>) ))
[[nodiscard]] _CCCL_HOST_DEVICE_API auto fma(const _T1& __x, const _T2& __y, const _T3& __z) noexcept
{
  return ::cuda::fma(__x, __y, __z);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___FP_FPMP_H
