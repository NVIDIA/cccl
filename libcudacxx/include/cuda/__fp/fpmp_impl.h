//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FP_FPMP_IMPL_H
#define _CUDA___FP_FPMP_IMPL_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header
/*
    fpmp_impl.h - Core Multi-Precision Arithmetic Operations
    ======================================================================================================
    This header provides the core low-level (C-style) API for fpmp2 arithmetic.
    It implements fundamental operations using error-free transformations and supports multiple accuracy
    levels (low/mid/high; default == mid). The same templates are used for float-based (fp32mp2) and, when enabled,
    double-based (fp64mp2) variants.

    Supported Operations:
    -------------------------------------------------------------------------
    - Type Conversions:
        * __fpmp2_from_double, __fpmp2_from_int, __fpmp2_from_uint
        * __fpmp2_from_ll, __fpmp2_from_ull
        * __fpmp2_to_double, __fpmp2_to_float
        * __fpmp2_to_int, __fpmp2_to_uint, __fpmp2_to_ll, __fpmp2_to_ull
        * __fpmp2_from_double supports CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP (integer-only, no FP64)
        * __fpmp2_to_double supports CCCL_FPMP_OPTIMIZED_FPMP_TO_DOUBLE (integer-only, no FP64)
        * __fpmp2_high_from_double, __fpmp2_high_to_double: the exact versions, used by fpmp2_accuracy::high

    - Basic Arithmetic:
        * Addition: __fpmp2_add, __fpmp2_low_add, __fpmp2_high_add
        * Subtraction: __fpmp2_sub, __fpmp2_low_sub, __fpmp2_high_sub
        * Accumulate: __fpmp2_acc, __fpmp2_low_acc, __fpmp2_high_acc (optimized single-component add)
        * Multiplication: __fpmp2_mul, __fpmp2_low_mul
        * Division: __fpmp2_div, __fpmp2_low_div, __fpmp2_high_div
        * Negation: __fpmp2_neg
        * Renormalization: __fpmp2_renormalize

    - Advanced Operations:
        * Square Root: __fpmp2_sqrt (Newton-Raphson iteration)
        * Reciprocal Square Root: __fpmp2_rsqrt (Karp-Markstein algorithm)
        * Fused Multiply-Add: __fpmp2_fma, __fpmp2_low_fma
        * Multiply-Add with Rounding: __fpmp2_mad

    - Comparison Operations:
        * __fpmp2_cmp_eq, __fpmp2_cmp_ne
        * __fpmp2_cmp_lt, __fpmp2_cmp_gt
        * __fpmp2_cmp_le, __fpmp2_cmp_ge

    - Atomic Operations (CUDA device only):
        * __fpmp2_atomicAdd : Atomic addition with CAS loop
        * __fpmp2_atomicSub : Atomic subtraction with CAS loop

    Implementation Details:
    -------------------------------------------------------------------------
    - Uses Dekker's error-free transformation algorithms (2Sum, 2Mult)
    - Supports three accuracy levels: low, mid (default), and high
    - Template-based for both float (fp32) and double (fp64) precision
    - Provides both inline implementations and library declarations
    - All operations maintain the (hi, lo) representation invariant
    - __fpmp2_from_double uses integer bit manipulation when CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP == 1

    Accuracy Levels:
    -------------------------------------------------------------------------
    - mid (Dekker, default): Balanced accuracy and performance
    - low: Minimizes renormalization steps for speed
    - high (Thall): Maximum precision with additional refinement steps
    - (Optional) FPAN-style normalization for addition in high mode (compile-time selection)

    Reference Papers:
    -------------------------------------------------------------------------
    [1] Dekker, T. (1971). A floating-point technique for extending available precision.
    [2] Karp & Markstein (1997). High Precision Division and Square Root. ACM TOMS.
    [3] Thall, A. Extended-Precision Floating-Point Numbers for GPU Computation.
    [4] Nagai et al. (2008). Fast Quadruple Precision Arithmetic Library. ICCS '08.
    [5] Fukuda et al. (2010). FPAN: A Fast Pairwise Addition Normalization Algorithm. SC '10.
*/

#include <cuda/__fp/fpmp_common.h> // IWYU pragma: keep
#include <cuda/std/__bit/bit_cast.h> // IWYU pragma: keep
#include <cuda/std/__cccl/preprocessor.h> // IWYU pragma: keep
#include <cuda/std/__cmath/fma.h> // IWYU pragma: keep
#include <cuda/std/__cmath/isfinite.h>
#include <cuda/std/__cmath/isnan.h>
#include <cuda/std/__cmath/roots.h> // IWYU pragma: keep
#include <cuda/std/__cmath/rounding_functions.h> // IWYU pragma: keep
#include <cuda/std/__floating_point/decompose.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_integer.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/__type_traits/num_bits.h>
#include <cuda/std/cfloat>
#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
// ===================================================================
// Internal implementation vocabulary and helpers (moved from fpmp_common.h;
// fpmp_common.h now carries only the public API surface).
// ===================================================================
/*
// External configuration macros
*/

// The public knobs CCCL_FPMP_LIB / CCCL_FPMP_INLINE / CCCL_FPMP_EXPLICIT_CASTS / CCCL_FPMP_IMPLICIT_CONSTANTS /
// CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP / CCCL_FPMP_OPTIMIZED_FPMP_TO_DOUBLE are
// defined in the user-facing entry point <cuda/__fp/fpmp.h>, which also maps them
// to the internal switches (_CCCL_FPMP_USE_LIB, _CCCL_FPMP_EXPLICIT, _CCCL_FPMP_CONSTANT_CASTS,
// _CCCL_FPMP_USE_OPT_FROM_DOUBLE, _CCCL_FPMP_USE_OPT_TO_DOUBLE) used below. The
// standalone libcufp build TU includes this header directly and drives the mode
// via _CCCL_FPMP_BUILD_LIB, so it does not need the public knobs.

/*
// Define if double precision based types (double-double) are enabled
*/

/*
// libquadmath availability detection
// -----------------------------------
// libquadmath ships only with GCC's runtime on x86 (32/64-bit) and provides
// <quadmath.h>, the *q math suite (expq, sinq, sqrtq, ...), and the
// __float128 type. It is NOT available on:
//   - Non-x86 architectures (ARM, ARM64, RISC-V, PowerPC, ...)
//   - MSVC (no GCC runtime)
//   - Most Windows toolchains (MinGW configurations vary)
//
// The architecture is necessary but not sufficient, hence the __has_include: <quadmath.h>
// lives in GCC's own include directory, which clang does not search even when GCC is
// installed alongside it, so an x86_64 clang host generally cannot reach the header. Such
// hosts fall back to binary64 for the fp64mp2 math functions; to give them the quad path,
// put the header on the include path and build with -D_CCCL_FPMP_HOST_SUPPORTS_LIBQUADMATH=1
// (-D...=0 forces it off when the detection is wrong the other way).
*/
#ifndef _CCCL_FPMP_HOST_SUPPORTS_LIBQUADMATH
#  if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && !defined(_MSC_VER) \
    && !defined(_WIN32) && __has_include(<quadmath.h>)
#    define _CCCL_FPMP_HOST_SUPPORTS_LIBQUADMATH 1
#  else
#    define _CCCL_FPMP_HOST_SUPPORTS_LIBQUADMATH 0
#  endif
#endif

/*
// Availability of the __float128 type
// ------------------------------------
// fpmp needs the __float128 *type* only: the quad conversions and the reference math take
// and return values, they never write q/Q literals.
//
// This is therefore deliberately broader than _CCCL_HAS_FLOAT128(), which also requires the
// literal suffixes and so reports 0 in cases where the type is perfectly usable:
//   - GCC under __STRICT_ANSI__, i.e. every -std=c++NN build, unless the user passes
//     -fext-numeric-literals and defines CCCL_GCC_HAS_EXTENDED_NUMERIC_LITERALS
//   - nvcc device passes below sm_100, even where the toolchain does provide device fp128
// Both are configurations fpmp supports, so the test below asks the compiler directly
// whether it provides the type. ARM64 stays excluded, as in CCCL: no ARM64 toolchain
// provides __float128 (aarch64 GCC does not even define __SIZEOF_FLOAT128__), and nvc++
// there rejects the name outright - such hosts take the 128-bit long double path below.
// GCC still provides the distinct IEC type _Float128 (including on x86, where
// __fpmp_fp128 is __float128). fpmp2 converts to that spelling separately (see
// fpmp.h) because GCC does not convert _Float128 to __fpmp_fp128 when they differ.
*/
#ifndef _CCCL_FPMP_HAS_FLOAT128_TYPE
#  if _CCCL_HAS_FLOAT128()
#    define _CCCL_FPMP_HAS_FLOAT128_TYPE 1
#  elif (defined(__SIZEOF_FLOAT128__) || defined(__FLOAT128__) || defined(__CUDACC_RTC_FLOAT128__)) \
    && !_CCCL_HOST_ARCH(ARM64)
#    define _CCCL_FPMP_HAS_FLOAT128_TYPE 1
#  else
#    define _CCCL_FPMP_HAS_FLOAT128_TYPE 0
#  endif
#endif

/*
// Detection of systems where 'long double' is 128-bit IEEE 754 quadruple precision
// ---------------------------------------------------------------------------------
// On these platforms, 'long double' has the same binary format as __float128,
// enabling the use of standard <cmath> functions (expl, sinl, sqrtl, logl, etc.)
// instead of libquadmath (*q functions like expq, sinq, sqrtq, logq).
//
// The test is on the format rather than on a list of architectures, and is the same one
// CCCL applies in <cuda/std/__floating_point/format.h> to classify long double as
// __fp_format::__binary128. It is true on aarch64, s390x and PowerPC built with
// -mabi=ieeelongdouble, and false wherever long double is x87 80-bit (x86) or plain
// binary64 (Windows, including ARM64) - no special case needed for either.
//
// Deliberately not gated on _CCCL_HAS_LONG_DOUBLE(): that macro is 0 for the whole of a
// CUDA compilation, host pass included, because long double is not a device type. The
// question here is what the *host* ABI makes long double, which the LDBL_* limits answer
// in either pass, and getting 0 for it under nvcc would leave ARM64 - where long double is
// the only 128-bit type - with no quad type at all.
*/
#ifndef _CCCL_FPMP_HOST_SUPPORTS_LDOUBLE128
#  if LDBL_MIN_EXP == -16381 && LDBL_MAX_EXP == 16384 && LDBL_MANT_DIG == 113
#    define _CCCL_FPMP_HOST_SUPPORTS_LDOUBLE128 1
#  else
#    define _CCCL_FPMP_HOST_SUPPORTS_LDOUBLE128 0
#  endif
#endif

/*
// Automatic detection of FP128 support based on platform capabilities
// --------------------------------------------------------------------
// Two separate questions, deliberately answered by two macros:
//
//   _CCCL_FPMP_FP128_ENABLE     - does fpmp2 declare its fp128 constructor and conversion?
//   _CCCL_FPMP_FP128_DEVICE_OPS - may those members, and the quad math fallback, run on the
//                                 device?
//
// The first one must answer identically in the host pass and in every device pass of a CUDA
// compilation: it decides the *class definition*, and a class whose member set depends on
// the pass is an ODR violation between the two halves of the same .cu file. It is therefore
// derived only from host-toolchain properties - the type detection above, which nvcc reports
// the same way in both passes - and never from __CUDA_ARCH__. That is also what gives host
// code inside a .cu file the fp128 interchange it is entitled to, whatever the target
// architecture.
//
// The second one is the question __CUDA_ARCH__ used to be asked, answered instead from
// __CUDA_ARCH_LIST__, which nvcc exposes in both passes. It is all-or-nothing for the whole
// compilation: a fatbin that also targets an architecture below sm_100 keeps the fp128
// members host-only, because nvcc rejects a __host__ __device__ signature naming __float128
// there. Declaring it anyway and failing at link time - the way the sm_90 atomics do - is
// not available when the signature itself cannot be parsed.
//
// Only nvcc gets this treatment. Clang's NVPTX target has no 128-bit floating-point type at
// all and rejects the name even in a __host__-only declaration, while still defining
// __SIZEOF_FLOAT128__ in the device pass, so the detection above cannot see the difference;
// nvc++ is unverified. Both keep fp128 out of the class in both passes, as they did before.
// NVRTC compiles a single device pass, so it has no symmetry to preserve and usability
// remains its gate.
//
// A toolchain that provides device fp128 on earlier architectures can still opt in with
// -D_CCCL_FPMP_FP128_DEVICE_OPS=1, and either macro can be forced off.
*/
#ifndef _CCCL_FPMP_FP128_ENABLE
#  if _CCCL_CUDA_COMPILER(NVRTC)
#    if (_CCCL_FPMP_HAS_FLOAT128_TYPE == 1) && (_CCCL_PTX_ARCH() >= 1000)
#      define _CCCL_FPMP_FP128_ENABLE 1
#    else
#      define _CCCL_FPMP_FP128_ENABLE 0
#    endif
#  elif _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVCC)
#    define _CCCL_FPMP_FP128_ENABLE 0
#  elif (_CCCL_FPMP_HAS_FLOAT128_TYPE == 1) || (_CCCL_FPMP_HOST_SUPPORTS_LDOUBLE128 == 1)
#    define _CCCL_FPMP_FP128_ENABLE 1
#  else
#    define _CCCL_FPMP_FP128_ENABLE 0
#  endif
#endif

#ifndef _CCCL_FPMP_FP128_DEVICE_OPS
#  if (_CCCL_FPMP_FP128_ENABLE == 0) || !_CCCL_CUDA_COMPILATION()
#    define _CCCL_FPMP_FP128_DEVICE_OPS 0
#  elif _CCCL_CUDA_COMPILER(NVRTC)
#    define _CCCL_FPMP_FP128_DEVICE_OPS 1
#  elif defined(__CUDA_ARCH_LIST__)
// Folds the list into one conjunction: 800,1000 becomes 1 &&(800 >= 1000) &&(1000 >= 1000).
#    define _CCCL_FPMP_FP128_ARCH_IS_SM100(_Arch) &&((_Arch) >= 1000)
#    if 1 _CCCL_PP_FOR_EACH(_CCCL_FPMP_FP128_ARCH_IS_SM100, __CUDA_ARCH_LIST__)
#      define _CCCL_FPMP_FP128_DEVICE_OPS 1
#    else
#      define _CCCL_FPMP_FP128_DEVICE_OPS 0
#    endif
#    undef _CCCL_FPMP_FP128_ARCH_IS_SM100
#  else
#    define _CCCL_FPMP_FP128_DEVICE_OPS 0
#  endif
#endif

// The third fp128 knob, _CCCL_FPMP_FP128_MATH_FALLBACK, selects the bodies of the fp64mp2
// math functions rather than anything in the class, so it lives with them in
// <cuda/__fp/fpmp_math_impl.h> and is derived from the two macros above.

/*
// Internal 128-bit floating-point type definition
// ------------------------------------------------
// __fpmp_fp128 is the library's internal quad-precision type, mapped to whichever 128-bit
// IEEE 754 type the platform provides:
//
//   - __float128 wherever the compiler offers it (see _CCCL_FPMP_HAS_FLOAT128_TYPE)
//   - long double on aarch64, s390x and PowerPC with IEEE long double
//
// Forcing _CCCL_FPMP_FP128_ENABLE=1 on a platform with neither is a hard error rather than
// a type that silently degrades to void, and the static_assert additionally rejects a
// 128-bit type that turns out not to be 128 bits wide.
//
// Only defined when _CCCL_FPMP_FP128_ENABLE == 1.
*/
#if (_CCCL_FPMP_FP128_ENABLE == 1)
#  if (_CCCL_FPMP_HAS_FLOAT128_TYPE == 1)
using __fpmp_fp128 = __float128;
#  elif (_CCCL_FPMP_HOST_SUPPORTS_LDOUBLE128 == 1)
using __fpmp_fp128 = long double;
#  else
#    error "_CCCL_FPMP_FP128_ENABLE=1 but this platform provides no 128-bit floating-point type"
#  endif
static_assert(sizeof(__fpmp_fp128) == 16, "__fpmp_fp128 must be a 128-bit floating-point type");
#endif

// Whether __fpmp_fp128 is long double itself (aarch64, s390x, PowerPC with IEEE long double).
// fpmp2 has its own constructor from long double, a template, and the fp128 one gives way to
// it there: as the non-template of the two it would take every long double.
#if (_CCCL_FPMP_FP128_ENABLE == 1) && (_CCCL_FPMP_HAS_FLOAT128_TYPE != 1)
#  define _CCCL_FPMP_FP128_IS_LONG_DOUBLE 1
#else
#  define _CCCL_FPMP_FP128_IS_LONG_DOUBLE 0
#endif

// IEC 60559 _Float128. GCC often treats this as a distinct binary128 type from
// __fpmp_fp128 (__float128 on x86, long double on aarch64 IEEE-128) with no
// implicit conversion. Declared when the compiler offers the type so fpmp2 can
// convert to it without going through __fpmp_fp128; when the two types are
// already the same, the extra members are SFINAE'd out.
//
// __FLT128_MANT_DIG__ alone does not answer the question: it describes the
// format, and both GCC and Clang predefine it on x86 without accepting the
// _Float128 *token* in C++. GCC 13 is the first release to spell the C23
// interchange types in C++ (P1467). Godbolt gcc 16.2 x86: sizeof(_Float128)==16
// and is_same with both long double and __float128 is false, so the extra
// members are not redundant on that host. Clang still does not implement
// P1467R9 (https://clang.llvm.org/cxx_status.html); llvm/llvm-project#78503
// only covers float16_t / bfloat16_t, and #80195 remains open for C23
// _Float128. Godbolt x86-64 clang 23.1 (-std=c++17 and c++23) rejects the
// token. armv8-a clang accepts it as an alias of long double (is_same true,
// __STDCPP_FLOAT128_T__ unset): from 12 with -std=c++17, from 17 with
// -std=c++23 (16 with c++23 does not). Extra members would SFINAE out there,
// so this gate stays GCC. __STDCPP_FLOAT128_T__ is the portable on-ramp if a
// later Clang/libstdc++/libc++ provides a distinct type. Requiring GCC also
// rules out NVRTC, NVHPC and MSVC. nvcc with a GCC 13 host parses _Float128
// in both passes, which is what the aarch64 quad reductions need.
#ifndef _CCCL_FPMP_HAS_IEC_FLOAT128
#  if defined(__FLT128_MANT_DIG__) && (_CCCL_COMPILER(GCC, >=, 13) || defined(__STDCPP_FLOAT128_T__))
#    define _CCCL_FPMP_HAS_IEC_FLOAT128 1
#  else
#    define _CCCL_FPMP_HAS_IEC_FLOAT128 0
#  endif
#endif

/*
// Internal macro definitions
*/

/*
// Custom ABI for builtins in static library
*/
#if ((defined __CUDA_LIBDEVICE__) || (defined _CCCL_FPMP_BUILD_LIB) || (defined _CCCL_FPMP_USE_LIB)) \
  && (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13))
#  ifndef _CCCL_FPMP_ABI_PRESERVE_N_DATA
#    define _CCCL_FPMP_ABI_PRESERVE_N_DATA -1
#  endif
#  ifndef _CCCL_FPMP_ABI_PRESERVE_N_CONTROL
#    define _CCCL_FPMP_ABI_PRESERVE_N_CONTROL -1
#  endif
#  if (_CCCL_FPMP_ABI_PRESERVE_N_DATA != -1) && (_CCCL_FPMP_ABI_PRESERVE_N_CONTROL != -1)
#    define _CCCL_FPMP_ABI_STR1(x) #x
#    define _CCCL_FPMP_ABI_STR(x)  _CCCL_FPMP_ABI_STR1(x)
#    define _CCCL_FPMP_ABI_PRAGMA_TEXT \
      nv_abi preserve_n_data(_CCCL_FPMP_ABI_PRESERVE_N_DATA) preserve_n_control(_CCCL_FPMP_ABI_PRESERVE_N_CONTROL)
#    define _CCCL_FPMP_ABI _Pragma(_CCCL_FPMP_ABI_STR(_CCCL_FPMP_ABI_PRAGMA_TEXT))
#  else
#    define _CCCL_FPMP_ABI
#  endif
#else
#  define _CCCL_FPMP_ABI
#endif

/*
// Builtin declaration macros.
//
// Public and internal functions are decorated at each call site with CCCL
// visibility macros directly (_CCCL_HOST_DEVICE_API inline, _CCCL_DEVICE_API inline,
// _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE, _CCCL_DEVICE_API _CCCL_FORCEINLINE); these expand
// correctly for both CUDA and host-only compilation. The only decorators that still
// need dedicated macros are the extern-"C" ABI symbols used when building or linking
// the standalone libcufp library.
*/
#if (defined _CCCL_FPMP_BUILD_LIB) || (defined _CCCL_FPMP_USE_LIB)
#  define _CCCL_FPMP_BUILTIN_DECL        _CCCL_FPMP_ABI extern "C" _CCCL_HOST_DEVICE
#  define _CCCL_FPMP_BUILTIN_DEVICE_DECL _CCCL_FPMP_ABI extern "C" _CCCL_DEVICE
#else
#  define _CCCL_FPMP_BUILTIN_DECL        _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE
#  define _CCCL_FPMP_BUILTIN_DEVICE_DECL _CCCL_DEVICE_API _CCCL_FORCEINLINE
#endif

/*
// Core per-type implementation linkage.
//
// The generic per-type kernels (e.g. __fpmp2_add<float>) share their mangled name
// with the consumer-side forwarder templates emitted in _CCCL_FPMP_USE_LIB mode
// (which just call the extern-"C" __fp32mp2_* ABI symbols). When the standalone
// libcufp library is built (_CCCL_FPMP_BUILD_LIB) and later linked into consumer
// code with device LTO (-dlto), those two same-named weak_odr definitions -- the
// real implementation in the library and the forwarder in the consumer -- are
// ODR-merged by nvlink. The merge fuses __fp32mp2_add <-> __fpmp2_add<float> into
// mutual recursion that the optimizer then eliminates, producing empty kernels
// (0 correct bits, unstable timing) for every op routed through the library.
//
// Giving the core templates INTERNAL linkage in library-build mode removes them
// from ODR merging, so the extern-"C" wrapper keeps its own real body. In every
// other mode (pure inline consumer, or the consumer side of a library build) the
// decoration is unchanged, preserving CCCL styling and inline-mode codegen (adding
// static in inline mode caps registers and hurts performance).
*/
#ifdef _CCCL_FPMP_BUILD_LIB
#  define _CCCL_FPMP_CORE_API        static _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE
#  define _CCCL_FPMP_CORE_DEVICE_API static _CCCL_DEVICE_API _CCCL_FORCEINLINE
#else
#  define _CCCL_FPMP_CORE_API        _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE
#  define _CCCL_FPMP_CORE_DEVICE_API _CCCL_DEVICE_API _CCCL_FORCEINLINE
#endif

/*
// Execution space of the fp128 interchange entry points.
//
// The fp128 members and the conversions behind them are declared wherever the 128-bit type
// can be named (_CCCL_FPMP_FP128_ENABLE), which under nvcc includes every device pass, but
// they carry __device__ only where fp128 arithmetic is device-callable
// (_CCCL_FPMP_FP128_DEVICE_OPS). Below that, they are host functions that the device pass
// parses and discards, so both passes see the same class and device code that reaches for
// quad precision is diagnosed at the call site.
*/
#if (_CCCL_FPMP_FP128_DEVICE_OPS == 1) || !_CCCL_CUDA_COMPILATION()
#  define _CCCL_FPMP_FP128_API          _CCCL_HOST_DEVICE_API
#  define _CCCL_FPMP_FP128_CORE_API     _CCCL_FPMP_CORE_API
#  define _CCCL_FPMP_FP128_BUILTIN_DECL _CCCL_FPMP_BUILTIN_DECL
#else
#  define _CCCL_FPMP_FP128_API _CCCL_HOST_API
#  ifdef _CCCL_FPMP_BUILD_LIB
#    define _CCCL_FPMP_FP128_CORE_API static _CCCL_TRIVIAL_HOST_API
#  else
#    define _CCCL_FPMP_FP128_CORE_API _CCCL_TRIVIAL_HOST_API
#  endif
#  if (defined _CCCL_FPMP_BUILD_LIB) || (defined _CCCL_FPMP_USE_LIB)
#    define _CCCL_FPMP_FP128_BUILTIN_DECL _CCCL_FPMP_ABI extern "C" _CCCL_HOST
#  else
#    define _CCCL_FPMP_FP128_BUILTIN_DECL _CCCL_TRIVIAL_HOST_API
#  endif
#endif

/*********************************************************************
 * Internal utilities
 *********************************************************************/
// NOTE: the public fpmp2_accuracy enum lives in <cuda/__fp/fpmp_common.h>
// (the public API header), which is included at the top of this file.

/*
// Which IEEE-754 format an fpmp2 element type is: binary32 (double-float) or binary64
// (double-double), asked in one place instead of restated at every dispatch site.
//
// Exact type identity, not a format comparison against ::cuda::std::__fp_format_of_v:
// the math layer specializes on exactly float / double (__fpmp2_sin<double> and its
// siblings) with the fp32 implementation as the primary template, so any other type
// sharing a format is silently routed into the fp32 kernels. That excludes long double,
// which is binary64 wherever LDBL_MANT_DIG == 53 (MSVC, some AArch64 ABIs), and
// std::float32_t / std::float64_t, which are distinct types from float / double.
*/
template <typename _Tp>
inline constexpr bool __fpmp2_is_fp32_v = ::cuda::std::is_same_v<_Tp, float>;

template <typename _Tp>
inline constexpr bool __fpmp2_is_fp64_v = ::cuda::std::is_same_v<_Tp, double>;

// Element types accepted by fpmp2: exactly the two formats above.
template <typename _Tp>
inline constexpr bool __fpmp2_is_supported_fp_v = __fpmp2_is_fp32_v<_Tp> || __fpmp2_is_fp64_v<_Tp>;

// The unsigned integer that holds the bits of a limb, and the signed one of that width.
// They are defined here because fpmp_math.h uses them in library mode too. The kernel headers
// that also use them are not included in library mode.
template <typename _FpType>
using __fpmp_limb_bits_t = ::cuda::std::conditional_t<__fpmp2_is_fp32_v<_FpType>, uint32_t, uint64_t>;
template <typename _FpType>
using __fpmp_limb_key_t = ::cuda::std::conditional_t<__fpmp2_is_fp32_v<_FpType>, int32_t, int64_t>;

/*
// Floating-point sources that reach the single-limb constructor of an fpmp2 with element
// type _Fp without losing anything: _Fp itself, and float widening into a double-based
// pair. double into a float pair is not in the set, because it generally needs the low
// limb to be represented. Such a source must not be reachable through an implicit
// conversion sequence, or the compiler can pick the single-limb constructor and drop the
// low part with no diagnostic; it is routed to the _CCCL_FPMP_EXPLICIT constructor
// instead, which populates both limbs.
*/
template <typename _Tp, typename _Fp>
inline constexpr bool __fpmp2_is_lossless_fp_v =
  ::cuda::std::is_same_v<_Tp, _Fp> || (__fpmp2_is_fp32_v<_Tp> && __fpmp2_is_fp64_v<_Fp>);

#if _CCCL_FPMP_CONSTANT_CASTS == 1
/*
// CCCL_FPMP_IMPLICIT_CONSTANTS (see fpmp_common.h): the implicit double -> fp32mp2
// constructors accept constants only. Where consteval exists they are consteval, except
// under nvcc before 13.5, NVRTC before 13.3 and with MSVC. nvcc 12.9 to 13.4 evaluate a
// consteval constructor inside an unevaluated operand. is_convertible_v<double, fp32mp2>
// then fails to compile where the trait is not a compiler builtin, which is under a host
// GCC before 14, and so does a decltype of a call that converts a double, under any host.
// Under nvcc 13.5, MSVC 14.44 rejects the constructor in fp32mp2 x = 0.1; as not
// a constant expression. Elsewhere they are force-inlined constexpr constructors that pass
// their argument through __fpmp2_constant_double, which calls a function declared with the
// error attribute unless __builtin_constant_p holds. For a constant, optimization removes
// the call with its branch, so the check runs only in optimized GCC or Clang host code.
// _CCCL_FPMP_HAS_CONSTEVAL_CTOR() tells the tests which of the two they get.
*/
#  if _CCCL_STD_VER >= 2020 && __cpp_consteval >= 201811L && !_CCCL_CUDA_COMPILER(NVCC, <, 13, 5) \
    && !_CCCL_CUDA_COMPILER(NVRTC, <, 13, 3) && !_CCCL_COMPILER(MSVC)
#    define _CCCL_FPMP_CONSTANT_CTOR        consteval
#    define _CCCL_FPMP_HAS_CONSTEVAL_CTOR() 1
#  else // ^^^ consteval ^^^ / vvv no consteval vvv
#    define _CCCL_FPMP_CONSTANT_CTOR        _CCCL_FORCEINLINE constexpr
#    define _CCCL_FPMP_HAS_CONSTEVAL_CTOR() 0
#    if defined(__OPTIMIZE__) && _CCCL_HOST_COMPILATION() && (_CCCL_COMPILER(GCC) || _CCCL_COMPILER(CLANG)) \
      && _CCCL_HAS_ATTRIBUTE(__error__) && defined(_CCCL_BUILTIN_CONSTANT_P)
#      define _CCCL_FPMP_DIAGNOSE_RUN_TIME_DOUBLE
_CCCL_HOST_DEVICE_API void __fpmp2_implicit_conversion_of_run_time_double() noexcept
  __attribute__((__error__("implicit conversion of a run-time double to fp32mp2: write the cast, fp32mp2(d)")));
#    endif // diagnosable
#  endif // ^^^ no consteval ^^^

// Returns __d. Without consteval, reports a __d the compiler does not know where it can.
// Constant evaluation is skipped: there the value is known by definition, and
// __builtin_constant_p is not required to say so about a function parameter. A compiler
// that cannot tell constant evaluation apart skips the check altogether.
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE constexpr double __fpmp2_constant_double(double __d) noexcept
{
#  ifdef _CCCL_FPMP_DIAGNOSE_RUN_TIME_DOUBLE
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    if (!_CCCL_BUILTIN_CONSTANT_P(__d))
    {
      ::cuda::__fpmp2_implicit_conversion_of_run_time_double();
    }
  }
#  endif // _CCCL_FPMP_DIAGNOSE_RUN_TIME_DOUBLE
  return __d;
}
#endif // _CCCL_FPMP_CONSTANT_CASTS == 1

// Significand bits of one limb, counting the implicit leading bit.
template <typename _Fp>
inline constexpr int __fpmp2_mantissa_bits_v = __fpmp2_is_fp32_v<_Fp> ? 24 : 53;

/*
// Value bits of an integer type, i.e. excluding the sign, or -1 if _Tp is not one of the
// standard integer types. The specialization exists because __num_bits_v answers with a
// static_assert rather than by SFINAE, so naming it for a class type is a hard error; the
// constraints below combine this with other predicates in a single constant expression,
// which instantiates every operand regardless of short-circuiting. Dispatching on
// __cccl_is_integer_v keeps __num_bits_v out of the non-integer case entirely.
*/
template <typename _Tp, bool = ::cuda::std::__cccl_is_integer_v<_Tp>>
inline constexpr int __fpmp2_int_value_bits_v = -1;

template <typename _Tp>
inline constexpr int __fpmp2_int_value_bits_v<_Tp, true> =
  static_cast<int>(::cuda::std::__num_bits_v<_Tp>) - static_cast<int>(::cuda::std::is_signed_v<_Tp>);

/*
// Integer sources that one limb already represents exactly for every value of the type:
// int32_t and narrower into a double limb, int16_t and narrower into a float limb. The
// low limb is provably zero, so these take the single-component constructor, which just
// converts and zeroes lo. Routing them through the two-limb integer constructor instead
// would be equally correct but would emit a residual computation that always yields zero
// (4 extra PTX instructions for `fp64mp2 acc = 0;`).
//
// Restricted to __cccl_is_integer_v (via __fpmp2_int_value_bits_v, which reports -1 for
// everything else) so that bool and the character types stay out of the single-component
// constructor's constraint: they have their own delegating constructor, and letting both
// apply would make `fpmp2 x = 'a'` ambiguous. They reach this path anyway, one hop later,
// once that delegate has widened them to a fixed-width integer.
*/
template <typename _Tp, typename _Fp>
inline constexpr bool __fpmp2_int_fits_limb_v =
  __fpmp2_int_value_bits_v<_Tp> >= 0 && __fpmp2_int_value_bits_v<_Tp> <= __fpmp2_mantissa_bits_v<_Fp>;

// Scalars that one limb of an fpmp2 with element type _Fp holds exactly for every value of
// the type. Arithmetic with such a scalar takes the single-limb kernels, whose low operand
// limb is known to be zero, instead of promoting the scalar to a pair.
template <typename _Tp, typename _Fp>
inline constexpr bool __fpmp2_is_limb_v = __fpmp2_is_lossless_fp_v<_Tp, _Fp> || __fpmp2_int_fits_limb_v<_Tp, _Fp>;

/*
// Integer sources that the fpmp2 pair represents exactly for every value of the type.
// The two limbs cover twice the significand of one, so the pair holds any integer up to
// 2 * __fpmp2_mantissa_bits_v bits: 48 for a float pair (int32_t and narrower) and 106
// for a double pair (every standard integer type, up to uint64_t). Unlike the narrowing
// floating-point case, these lose nothing, so they are allowed implicitly: the ones that
// need both limbs go to the accurate integer constructor, the rest to the cheap one.
// Wider integers (int64_t into a float pair, __int128) are excluded and stay explicit.
*/
template <typename _Tp, typename _Fp>
inline constexpr bool __fpmp2_is_lossless_int_v =
  __fpmp2_int_value_bits_v<_Tp> >= 0 && __fpmp2_int_value_bits_v<_Tp> <= 2 * __fpmp2_mantissa_bits_v<_Fp>;

// Scalar types wider than one limb whose values often fit it, such as the constants in
// `y * 2.0` and `y + 2`: double next to a float limb, and integers wider than one
// significand. Disjoint from __fpmp2_is_limb_v. 128-bit integers stay out: the pair
// deletes its conversion from them.
template <typename _Tp, typename _Fp>
inline constexpr bool __fpmp2_is_wide_scalar_v =
  (::cuda::std::is_same_v<_Tp, double> && __fpmp2_is_fp32_v<_Fp>)
  || (__fpmp2_int_value_bits_v<_Tp> > __fpmp2_mantissa_bits_v<_Fp> && __fpmp2_int_value_bits_v<_Tp> <= 64);

// Whether one limb holds the wide scalar __c exactly: an integer of magnitude at most 2^24
// (2^53 for a double limb), or a double that is zero or a normal float. Callers ask only
// about a __c the compiler knows (_CCCL_IS_CONSTANT_P), so the test is never executed and
// a run-time scalar keeps the conversion to a pair.
template <typename _Fp, typename _Tp>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool __fpmp2_value_fits_limb(const _Tp __c) noexcept
{
  if constexpr (::cuda::std::is_same_v<_Tp, double>)
  {
    const uint64_t __bits = ::cuda::std::bit_cast<uint64_t>(__c);
    // The low 52 - 23 = 29 significand bits are zero, and biased exponents 897 to 1150 are the
    // normal float range, 2^-126 to 2^127.
    const uint32_t __exp = static_cast<uint32_t>(__bits >> 52) & 0x7FFU;
    return (static_cast<uint32_t>(__bits) & 0x1FFFFFFFU) == 0 && (__exp - 897U <= 253U || (__bits << 1) == 0);
  }
  else
  {
    constexpr _Tp __max = _Tp{1} << __fpmp2_mantissa_bits_v<_Fp>;
    if constexpr (::cuda::std::is_signed_v<_Tp>)
    {
      return __c >= -__max && __c <= __max;
    }
    else
    {
      return __c <= __max;
    }
  }
}

/*
// Internal basic arith operations
// dispatched to the appropriate built-in for host and device
// if not available, use the appropriate fallback
// the fallback is the appropriate arithmetic operation
//
// The CUDA intrinsics are called as ::__dadd_rn etc. because these wrappers live in
// cuda, where <cuda/fpemu> declares same-named overloads for its own
// types: unqualified lookup would stop there and never reach the global scope.
*/
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_internal_fabs(float __x) noexcept
{
  return ::fabsf(__x);
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool __fpmp_internal_isnan(float __x) noexcept
{
  return ::cuda::std::isnan(__x);
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_add_rn(float __x, float __y) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__fadd_rn(__x, __y);), (return __x + __y;))
}
// The host has no round-toward-zero add, so round to nearest and step one ULP toward
// zero when the exact residual shows the sum was rounded away from zero.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_add_rz(float __x, float __y) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__fadd_rz(__x, __y);), ({
                      float __sum = __x + __y;
                      if (__sum == 0.0f)
                      {
                        return __sum;
                      }
                      float __error = ::fmaf(-1.0f, __sum, __x) + __y;
                      if (__error == 0.0f)
                      {
                        return __sum;
                      }
                      if ((__sum > 0.0f && __error < 0.0f) || (__sum < 0.0f && __error > 0.0f))
                      {
                        // Rounded away from zero: decrementing the mantissa moves the magnitude
                        // toward zero for both signs.
                        uint32_t __bits = ::cuda::std::bit_cast<uint32_t>(__sum);
                        __bits--;
                        __sum = ::cuda::std::bit_cast<float>(__bits);
                      }
                      return __sum;
                    }))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_sub_rn(float __x, float __y) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__fsub_rn(__x, __y);), (return __x - __y;))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_mul_rn(float __x, float __y) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__fmul_rn(__x, __y);), (return __x * __y;))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_fma_rn(float __x, float __y, float __z) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__fmaf_ieee_rn(__x, __y, __z);), (return ::fmaf(__x, __y, __z);))
}
// On device the approximate SFU reciprocal / reciprocal square root are emitted as
// inline asm rather than through __frcp_rn / __frsqrt_rn: they are the fastest option
// and only ever feed Newton refinement, at the cost of accuracy in subtle domains
// close to denormals or large numbers. The host divides instead.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_rcp_rn(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                    ({
                      float __r;
                      asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(__r) : "f"(__x));
                      return __r;
                    }),
                    (return 1.0f / __x;))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_rsqrt_rn(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                    ({
                      float __r;
                      asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(__r) : "f"(__x));
                      return __r;
                    }),
                    (return 1.0f / ::sqrtf(__x);))
}
// The seeds of the fpmp2 division and of the short square root kernels. The kernels correct
// them with a residual, so they need about half the bits of a limb: for binary32 these are the
// approximate instructions above.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_div_seed(float __x) noexcept
{
  return ::cuda::__fpmp_rcp_rn(__x);
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_low_div_seed(float __x) noexcept
{
  return ::cuda::__fpmp_rcp_rn(__x);
}
// The seed of the default division of a by x. The dividend matters to the binary64 seed alone.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_div_seed(float __x, float) noexcept
{
  return ::cuda::__fpmp_rcp_rn(__x);
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_rsqrt_seed(float __x) noexcept
{
  return ::cuda::__fpmp_rsqrt_rn(__x);
}
// The seed of __fpmp2_high_sqrt: returns y ~ sqrt(a) and stores h ~ 1 / (2 sqrt(a)).
// y is within an ulp of the root, which keeps the residual a - y^2 an exact single-limb
// number; h only needs a few bits more than half of a limb. The host takes the correctly
// rounded square root, the device a single-limb Newton step on its approximate reciprocal
// square root. For a zero the device kernel returns NaN, which __fpmp2_high_sqrt_scaled
// replaces. The host keeps the zero out of its division, which would raise the divide-by-zero
// exception there.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_sqrt_seed(const float __a, float* __h) noexcept
{
  float __y;
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      const float __r = ::cuda::__fpmp_rsqrt_rn(__a);
      const float __z = ::cuda::__fpmp_mul_rn(__a, __r);
      *__h            = ::cuda::__fpmp_mul_rn(0.5f, __r);
      __y             = ::cuda::__fpmp_fma_rn(*__h, ::cuda::__fpmp_fma_rn(-__z, __z, __a), __z);
    }),
    ({
      __y  = ::sqrtf(__a);
      *__h = (__a == 0.0f) ? 0.0f : 0.5f / __y;
    }))
  return __y;
}
// Whether x, the high limb of the operand of a square root, is below the range of the high
// kernels: under 2^-96 in magnitude, zero included. A NaN counts as well, and stays one.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool __fpmp_sqrt_is_tiny(float __x) noexcept
{
  return !(::cuda::__fpmp_internal_fabs(__x) >= 0x1p-96f);
}
// Fast single-precision base-2 exp / log mapped to the FP32 SFU approximation units
// (ex2.approx / lg2.approx) on device and to the libm single-precision routines on the
// host. Neither is correctly rounded; both only serve as the initial estimate for
// higher-precision Newton/Halley refinement.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_fast_exp2(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                    ({
                      float __r;
                      asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(__r) : "f"(__x));
                      return __r;
                    }),
                    (return ::exp2f(__x);))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE float __fpmp_fast_log2(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                    ({
                      float __r;
                      asm("lg2.approx.ftz.f32 %0,%1;" : "=f"(__r) : "f"(__x));
                      return __r;
                    }),
                    (return ::log2f(__x);))
}
/* Truncating conversions to an integer. The device intrinsics saturate: a value beyond the range
 * of the integer type converts to the nearest limit of the type. A NaN converts to 0 from float
 * to a 32-bit type and to the bit pattern of the sign bit otherwise (2^31 from double to a 32-bit
 * type, 2^63 to a 64-bit type, signed and unsigned alike). The C++ cast is undefined for all of
 * those, so the host branch spells the same results out and host and device agree on every
 * input. */
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int32_t __fpmp_fp2int_rz(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__float2int_rz(__x);), ({
                      if (__x >= 0x1p31f)
                      {
                        return 0x7FFFFFFF;
                      }
                      if (__x >= -0x1p31f)
                      {
                        return static_cast<int32_t>(__x);
                      }
                      return (__x < 0.0f) ? (-0x7FFFFFFF - 1) : 0;
                    }))
}
/* Round to nearest, ties to even, as the device intrinsic does: the host uses rint, not round
 * (ties away from zero), so a half-integer rounds the same way on both sides. */
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int32_t __fpmp_fp2int_rn(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__float2int_rn(__x);), (return static_cast<int32_t>(::rintf(__x));))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE uint32_t __fpmp_fp2uint_rz(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__float2uint_rz(__x);), ({
                      if (__x >= 0x1p32f)
                      {
                        return 0xFFFFFFFFu;
                      }
                      if (__x > -1.0f)
                      {
                        return static_cast<uint32_t>(__x);
                      }
                      return 0u;
                    }))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int64_t __fpmp_fp2ll_rz(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__float2ll_rz(__x);), ({
                      if (__x >= 0x1p63f)
                      {
                        return 0x7FFFFFFFFFFFFFFFLL;
                      }
                      if (__x >= -0x1p63f)
                      {
                        return static_cast<int64_t>(__x);
                      }
                      return (-0x7FFFFFFFFFFFFFFFLL - 1);
                    }))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE uint64_t __fpmp_fp2ull_rz(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__float2ull_rz(__x);), ({
                      if (__x >= 0x1p64f)
                      {
                        return 0xFFFFFFFFFFFFFFFFull;
                      }
                      if (__x > -1.0f)
                      {
                        return static_cast<uint64_t>(__x);
                      }
                      return (__x < 0.0f) ? 0ull : 0x8000000000000000ull;
                    }))
}
// Conversions rounding toward minus infinity (floor), saturating like the truncating ones.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int32_t __fpmp_fp2int_rd(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__float2int_rd(__x);), (return ::cuda::__fpmp_fp2int_rz(::floorf(__x));))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int64_t __fpmp_fp2ll_rd(float __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__float2ll_rd(__x);), (return ::cuda::__fpmp_fp2ll_rz(::floorf(__x));))
}

// The host cast is already the round-to-nearest conversion the name promises, so it needs
// no rounding call on top of it.
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType __fpmp_int2fp_rn(int32_t __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE, (return static_cast<_FpType>(::__int2float_rn(__x));), (return static_cast<_FpType>(__x);))
}

/*
// Round-toward-zero (truncation) versions for the integer constructors.
// The device has rz conversion intrinsics. The host rounds to nearest, then checks
// whether that went away from zero -- comparing against double, which holds int32_t
// exactly -- and if so steps one representable value back toward zero via nextafter.
// The templates serve both float and double.
*/
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType __fpmp_int2fp_rz(int32_t __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return static_cast<_FpType>(::__int2float_rz(__x));), ({
                      _FpType __f    = static_cast<_FpType>(__x);
                      double __exact = static_cast<double>(__x);
                      if ((__x > 0 && __f > __exact) || (__x < 0 && __f < __exact))
                      {
                        if constexpr (__fpmp2_is_fp32_v<_FpType>)
                        {
                          __f = ::nextafterf(__f, 0.0f);
                        }
                        else
                        {
                          __f = ::nextafter(__f, 0.0);
                        }
                      }
                      return __f;
                    }))
}
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType __fpmp_uint2fp_rz(uint32_t __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return static_cast<_FpType>(::__uint2float_rz(__x));), ({
                      _FpType __f    = static_cast<_FpType>(__x);
                      double __exact = static_cast<double>(__x);
                      if (__f > __exact)
                      {
                        if constexpr (__fpmp2_is_fp32_v<_FpType>)
                        {
                          __f = ::nextafterf(__f, 0.0f);
                        }
                        else
                        {
                          __f = ::nextafter(__f, 0.0);
                        }
                      }
                      return __f;
                    }))
}
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType __fpmp_ll2fp_rz(int64_t __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return static_cast<_FpType>(::__ll2float_rz(__x));), ({
                      _FpType __f    = static_cast<_FpType>(__x);
                      double __exact = static_cast<double>(__x);
                      if ((__x > 0 && __f > __exact) || (__x < 0 && __f < __exact))
                      {
                        if constexpr (__fpmp2_is_fp32_v<_FpType>)
                        {
                          __f = ::nextafterf(__f, 0.0f);
                        }
                        else
                        {
                          __f = ::nextafter(__f, 0.0);
                        }
                      }
                      return __f;
                    }))
}
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType __fpmp_ull2fp_rz(uint64_t __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return static_cast<_FpType>(::__ull2float_rz(__x));), ({
                      _FpType __f    = static_cast<_FpType>(__x);
                      double __exact = static_cast<double>(__x);
                      if (__f > __exact)
                      {
                        if constexpr (__fpmp2_is_fp32_v<_FpType>)
                        {
                          __f = ::nextafterf(__f, 0.0f);
                        }
                        else
                        {
                          __f = ::nextafter(__f, 0.0);
                        }
                      }
                      return __f;
                    }))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_internal_fabs(double __x) noexcept
{
  return ::fabs(__x);
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool __fpmp_internal_isnan(double __x) noexcept
{
  return ::cuda::std::isnan(__x);
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_add_rn(double __x, double __y) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__dadd_rn(__x, __y);), (return __x + __y;))
}
// As in the fp32 case, the host emulates round-toward-zero from the round-to-nearest
// sum plus the exact residual.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_add_rz(double __x, double __y) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__dadd_rz(__x, __y);), ({
                      double __sum = __x + __y;
                      if (__sum == 0.0)
                      {
                        return __sum;
                      }
                      double __error = ::cuda::std::fma(-1.0, __sum, __x) + __y;
                      if (__error == 0.0)
                      {
                        return __sum;
                      }
                      if ((__sum > 0.0 && __error < 0.0) || (__sum < 0.0 && __error > 0.0))
                      {
                        // Rounded away from zero: decrementing the mantissa moves the magnitude
                        // toward zero for both signs.
                        uint64_t __bits = ::cuda::std::bit_cast<uint64_t>(__sum);
                        __bits--;
                        __sum = ::cuda::std::bit_cast<double>(__bits);
                      }
                      return __sum;
                    }))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_sub_rn(double __x, double __y) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__dsub_rn(__x, __y);), (return __x - __y;))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_mul_rn(double __x, double __y) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__dmul_rn(__x, __y);), (return __x * __y;))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_fma_rn(double __x, double __y, double __z) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__fma_rn(__x, __y, __z);), (return ::cuda::std::fma(__x, __y, __z);))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_rcp_rn(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__drcp_rn(__x);), (return 1.0 / __x;))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_rsqrt_rn(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::rsqrt(__x);), (return 1.0 / ::cuda::std::sqrt(__x);))
}
// Whether x is +0 or -0. The binary64 overload tests the bits: on a device that rations FP64,
// a binary64 comparison costs as much as an operation of the kernel that asks.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool __fpmp_is_zero(float __x) noexcept
{
  return __x == 0.0f;
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool __fpmp_is_zero(double __x) noexcept
{
  return (::cuda::std::bit_cast<uint64_t>(__x) << 1) == 0;
}
// The binary64 seeds of the division kernels. On the device the correctly rounded reciprocal
// costs about as much as the rest of a division, and the kernels do not need it: the default
// division corrects its quotient with a residual, for which a relative error of 2^-27 is
// enough. rcp.approx.ftz.f64 is good to 2^-20 and one Newton step takes it to 2^-39. The low
// division takes one residual step only and needs the seed within about an ulp, which the
// cubic step r (1 + d + d^2), d = 1 - x r, gives in one operation more.
//
// The approximate instruction flushes a subnormal operand and a subnormal result to zero.
// Where x or its reciprocal is not a normal number (biased exponent 0 or above 2044), and in
// the binade below (biased exponent 2044), the seed is the correctly rounded reciprocal, as it
// is on the host. Near the top of that binade the reciprocal is within a relative 2^-20 of the
// smallest normal number, where the approximate one can be subnormal and is flushed to zero.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool __fpmp_rcp_is_edge(double __x) noexcept
{
  const uint32_t __e = static_cast<uint32_t>(::cuda::std::bit_cast<uint64_t>(__x) >> 32) & 0x7FF00000U;
  return __e - 0x00100000U > 0x7FA00000U;
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_div_seed(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                    ({
                      if (::cuda::__fpmp_rcp_is_edge(__x))
                      {
                        return ::__drcp_rn(__x);
                      }
                      double __r;
                      asm("rcp.approx.ftz.f64 %0,%1;" : "=d"(__r) : "d"(__x));
                      return ::cuda::__fpmp_fma_rn(__r, ::cuda::__fpmp_fma_rn(-__x, __r, 1.0), __r);
                    }),
                    (return 1.0 / __x;))
}
// The seed of the default division of a by x, for the unscaled operands. That division makes
// up for the 2^-39 of the seed with the residual a - x q of its first quotient, which is about
// 2^-39 |a|. Below 2^-983 or so the residual falls into the subnormal range, where it is
// rounded to a multiple of 2^-1074, and under a subnormal dividend nothing of it is left: the
// quotient would keep the error of the seed. A dividend below 2^-915 takes the correctly
// rounded reciprocal instead; from 2^-915 on no residual of the kernel reaches below 2^-1074.
// The low division needs no such step, as its seed is within about an ulp, and the high
// division scales a small dividend up first. The two tests share one branch, so that the
// kernel holds the correctly rounded reciprocal once.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_div_seed(double __x, [[maybe_unused]] double __a) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      const uint32_t __e = static_cast<uint32_t>(::cuda::std::bit_cast<uint64_t>(__a) >> 32) & 0x7FF00000U;
      if (__e < (108U << 20) || ::cuda::__fpmp_rcp_is_edge(__x))
      {
        return ::__drcp_rn(__x);
      }
      double __r;
      asm("rcp.approx.ftz.f64 %0,%1;" : "=d"(__r) : "d"(__x));
      return ::cuda::__fpmp_fma_rn(__r, ::cuda::__fpmp_fma_rn(-__x, __r, 1.0), __r);
    }),
    (return 1.0 / __x;))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_low_div_seed(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                    ({
                      if (::cuda::__fpmp_rcp_is_edge(__x))
                      {
                        return ::__drcp_rn(__x);
                      }
                      double __r;
                      asm("rcp.approx.ftz.f64 %0,%1;" : "=d"(__r) : "d"(__x));
                      const double __d = ::cuda::__fpmp_fma_rn(-__x, __r, 1.0);
                      return ::cuda::__fpmp_fma_rn(__r, ::cuda::__fpmp_fma_rn(__d, __d, __d), __r);
                    }),
                    (return 1.0 / __x;))
}
// The binary64 seed of the short square root kernels: on the device the gross reciprocal
// square root, good to 2^-20, which the kernels refine themselves; a subnormal operand is
// flushed to zero. The host divides.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_rsqrt_seed(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                    ({
                      double __r;
                      asm("rsqrt.approx.ftz.f64 %0,%1;" : "=d"(__r) : "d"(__x));
                      return __r;
                    }),
                    (return 1.0 / ::cuda::std::sqrt(__x);))
}
// The double-precision seed of __fpmp2_high_sqrt: as the single-precision one, but the device
// takes y = a r for its reciprocal square root r as it is, without a Newton step.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE double __fpmp_sqrt_seed(const double __a, double* __h) noexcept
{
  double __y;
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    ({
      const double __r = ::cuda::__fpmp_rsqrt_rn(__a);
      *__h             = ::cuda::__fpmp_mul_rn(0.5, __r);
      __y              = ::cuda::__fpmp_mul_rn(__a, __r);
    }),
    ({
      __y  = ::cuda::std::sqrt(__a);
      *__h = (__a == 0.0) ? 0.0 : 0.5 / __y;
    }))
  return __y;
}
// The same for binary64, under 2^-960 in magnitude, except that a NaN does not count. It tests
// the exponent bits: see __fpmp_is_zero.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool __fpmp_sqrt_is_tiny(double __x) noexcept
{
  return (static_cast<uint32_t>(::cuda::std::bit_cast<uint64_t>(__x) >> 32) & 0x7FFFFFFFu) < (63u << 20);
}
// Saturating on the host as on the device: see the float overloads.
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int32_t __fpmp_fp2int_rz(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__double2int_rz(__x);), ({
                      if (__x >= 0x1p31)
                      {
                        return 0x7FFFFFFF;
                      }
                      if (__x >= -0x1p31)
                      {
                        return static_cast<int32_t>(__x);
                      }
                      return (-0x7FFFFFFF - 1);
                    }))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int32_t __fpmp_fp2int_rn(double __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE, (return ::__double2int_rn(__x);), (return static_cast<int32_t>(::cuda::std::rint(__x));))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE uint32_t __fpmp_fp2uint_rz(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__double2uint_rz(__x);), ({
                      if (__x >= 0x1p32)
                      {
                        return 0xFFFFFFFFu;
                      }
                      if (__x > -1.0)
                      {
                        return static_cast<uint32_t>(__x);
                      }
                      return (__x < 0.0) ? 0u : 0x80000000u;
                    }))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int64_t __fpmp_fp2ll_rz(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__double2ll_rz(__x);), ({
                      if (__x >= 0x1p63)
                      {
                        return 0x7FFFFFFFFFFFFFFFLL;
                      }
                      if (__x >= -0x1p63)
                      {
                        return static_cast<int64_t>(__x);
                      }
                      return (-0x7FFFFFFFFFFFFFFFLL - 1);
                    }))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE uint64_t __fpmp_fp2ull_rz(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__double2ull_rz(__x);), ({
                      if (__x >= 0x1p64)
                      {
                        return 0xFFFFFFFFFFFFFFFFull;
                      }
                      if (__x > -1.0)
                      {
                        return static_cast<uint64_t>(__x);
                      }
                      return (__x < 0.0) ? 0ull : 0x8000000000000000ull;
                    }))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int32_t __fpmp_fp2int_rd(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__double2int_rd(__x);), (return ::cuda::__fpmp_fp2int_rz(::floor(__x));))
}
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int64_t __fpmp_fp2ll_rd(double __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__double2ll_rd(__x);), (return ::cuda::__fpmp_fp2ll_rz(::floor(__x));))
}
// int32_t and uint32_t always fit exactly in double (52-bit mantissa vs 32-bit values)
template <>
_CCCL_HOST_DEVICE_API inline double __fpmp_int2fp_rn<double>(int32_t __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__int2double_rn(__x);), (return static_cast<double>(__x);))
}
template <>
_CCCL_HOST_DEVICE_API inline double __fpmp_int2fp_rz<double>(int32_t __x) noexcept
{
  return static_cast<double>(__x);
}
template <>
_CCCL_HOST_DEVICE_API inline double __fpmp_uint2fp_rz<double>(uint32_t __x) noexcept
{
  return static_cast<double>(__x);
}
// int64_t and uint64_t may not fit exactly in double: the device has round-toward-zero
// conversion intrinsics, while the host detects a round away from zero by comparing
// against long double and steps one value back.
template <>
_CCCL_HOST_DEVICE_API inline double __fpmp_ll2fp_rz<double>(int64_t __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__ll2double_rz(__x);), ({
                      double __d          = static_cast<double>(__x);
                      long double __exact = static_cast<long double>(__x);
                      if ((__x > 0 && static_cast<long double>(__d) > __exact)
                          || (__x < 0 && static_cast<long double>(__d) < __exact))
                      {
                        __d = ::nextafter(__d, 0.0);
                      }
                      return __d;
                    }))
}
template <>
_CCCL_HOST_DEVICE_API inline double __fpmp_ull2fp_rz<double>(uint64_t __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_DEVICE, (return ::__ull2double_rz(__x);), ({
                      double __d          = static_cast<double>(__x);
                      long double __exact = static_cast<long double>(__x);
                      if (static_cast<long double>(__d) > __exact)
                      {
                        __d = ::nextafter(__d, 0.0);
                      }
                      return __d;
                    }))
}

/*
// Scalar rounding helpers (host + device)
// Intentionally __fpmp_-prefixed: they back the dedicated fp32mp2 rounding
// implementations rather than being part of the public surface.
*/
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType __fpmp_internal_trunc(const _FpType __x) noexcept
{
  if constexpr (__fpmp2_is_fp32_v<_FpType>)
  {
    const _FpType __abs_x = ::cuda::__fpmp_internal_fabs(__x);
    if (__abs_x >= _FpType(0x1.0p23f))
    {
      return __x;
    }
    /* The builtin: one FRND on the device, and it keeps the sign of a zero result on both
     * targets, where the int round trip returned +0 for every |x| < 1. */
    return ::cuda::std::trunc(__x);
  }
  else
  {
    return static_cast<_FpType>(::trunc(static_cast<double>(__x)));
  }
}

template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType __fpmp_internal_floor(const _FpType __x) noexcept
{
  if constexpr (__fpmp2_is_fp32_v<_FpType>)
  {
    const _FpType __abs_x = ::cuda::__fpmp_internal_fabs(__x);
    if (__abs_x >= _FpType(0x1.0p23f))
    {
      return __x;
    }
    return ::cuda::std::floor(__x); /* one FRND on the device; keeps the sign of a zero */
  }
  else
  {
    return static_cast<_FpType>(::floor(static_cast<double>(__x)));
  }
}

template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType __fpmp_internal_ceil(const _FpType __x) noexcept
{
  if constexpr (__fpmp2_is_fp32_v<_FpType>)
  {
    const _FpType __abs_x = ::cuda::__fpmp_internal_fabs(__x);
    if (__abs_x >= _FpType(0x1.0p23f))
    {
      return __x;
    }
    return ::cuda::std::ceil(__x); /* one FRND on the device; keeps the sign of a zero */
  }
  else
  {
    return static_cast<_FpType>(::ceil(static_cast<double>(__x)));
  }
}

/*
// Internal operations for 2-precision arithmetic
*/
// x * y rounded once, as an fma with a zero addend: GCC fuses a plain product whose only
// uses are adds into those adds, which __fmul_rn and __dmul_rn on the device never allow.
// An exactly zero product comes out as +0; the addend cannot be -0, since clang folds
// fma(x, y, -0) back into a plain multiply.
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType __fpmp_mul_rn_nocontract(const _FpType __x, const _FpType __y) noexcept
{
  return ::cuda::__fpmp_fma_rn(__x, __y, _FpType{0});
}

// Multiply 2 floats exactly, assuming no over/underflow.
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType
__fpmp_two_mult_fma(const _FpType __x, const _FpType __y, _FpType* const __res_lo) noexcept
{
  _FpType __res_hi = ::cuda::__fpmp_mul_rn(__x, __y);
  *__res_lo        = ::cuda::__fpmp_fma_rn(__x, __y, -__res_hi);
  return __res_hi;
}

// Add 2 floats, returning the answer exactly in 'hi' and 'lo' parts.
// Assumes the exponent of 'x' is >= exponent of 'y'.
// (Usually we just check if |x| >= |y|).
// If this is not known use the function below.
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType
__fpmp_fast_two_sum(const _FpType __x, const _FpType __y, _FpType* const __res_lo) noexcept
{
  _FpType __res_hi = ::cuda::__fpmp_add_rn(__x, __y);
  _FpType __diff   = ::cuda::__fpmp_sub_rn(__res_hi, __x);
  *__res_lo        = ::cuda::__fpmp_sub_rn(__y, __diff);
  return __res_hi;
}

// Add 2 floats, returning the answer exactly in 'hi' and 'lo' parts.
// This makes no assumptions on the magnitudes of |x| and |y|.
// At the very top of the range an intermediate can overflow where the sum does not: 'a_prime',
// which is within half an ulp of 'x', and only for an 'x' that is the largest finite number
// in magnitude. 'lo' is then not finite beside a finite 'hi'.
template <typename _FpType>
_CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType
__fpmp_two_sum(const _FpType __x, const _FpType __y, _FpType* const __res_lo) noexcept
{
  _FpType __res_hi  = ::cuda::__fpmp_add_rn(__x, __y);
  _FpType __a_prime = ::cuda::__fpmp_sub_rn(__res_hi, __y);
  _FpType __b_prime = ::cuda::__fpmp_sub_rn(__res_hi, __a_prime);
  _FpType __delta_a = ::cuda::__fpmp_sub_rn(__x, __a_prime);
  _FpType __delta_b = ::cuda::__fpmp_sub_rn(__y, __b_prime);
  *__res_lo         = ::cuda::__fpmp_add_rn(__delta_a, __delta_b);
  return __res_hi;
}

// Add 'x' and 'm' * 'y', returning the answer exactly in 'hi' and 'lo' parts: the 2Sum above
// with the multiplier folded into its two fmas, so that 'm' * 'y' is never formed.
// Assumes 'm' * 'y' is exact, as it is for a multiplier of 0, +-1 or any other power of two.
// With 'm' == 1 the result is that of the function above, and with 'm' == 0 it is ('x', 0).
// As there, an intermediate can overflow where the sum does not: here 'b_prime', which is
// within half an ulp of 'm' * 'y', and only where that product is the largest finite number
// in magnitude.
template <typename _FpType>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType
__fpmp_two_sum_scaled(const _FpType __x, const _FpType __y, const _FpType __m, _FpType* const __res_lo) noexcept
{
  const _FpType __res_hi  = ::cuda::__fpmp_fma_rn(__y, __m, __x);
  const _FpType __b_prime = ::cuda::__fpmp_sub_rn(__res_hi, __x);
  const _FpType __a_prime = ::cuda::__fpmp_sub_rn(__res_hi, __b_prime);
  const _FpType __delta_a = ::cuda::__fpmp_sub_rn(__x, __a_prime);
  const _FpType __delta_b = ::cuda::__fpmp_fma_rn(__y, __m, -__b_prime);
  *__res_lo               = ::cuda::__fpmp_add_rn(__delta_a, __delta_b);
  return __res_hi;
}

// Add 'x' * 'y' to 's': the fast 2Sum above with the product folded into its two fmas, 3
// operations where the 2Mult and the fast 2Sum it replaces take 5. 'hi' is the sum rounded
// once, and 'lo' its rounding error, rounded once in turn: the error of an fma can need two
// floats, so 'lo' is exact only where it fits one.
// Assumes 'hi' - 's' is exact. It is for 's' == 0 and wherever 'hi' is within a factor of two
// of 's', which a product of at most half the magnitude of 's' ensures.
template <typename _FpType>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _FpType
__fpmp_fast_two_fma(const _FpType __x, const _FpType __y, const _FpType __s, _FpType* const __res_lo) noexcept
{
  const _FpType __res_hi = ::cuda::__fpmp_fma_rn(__x, __y, __s);
  const _FpType __diff   = ::cuda::__fpmp_sub_rn(__res_hi, __s);
  *__res_lo              = ::cuda::__fpmp_fma_rn(__x, __y, -__diff);
  return __res_hi;
}

/*
// The assumptions of the three transformations above that have one, as predicates for the
// assertions of their public counterparts in <cuda/__fp/fpmp.h>. The kernels of this library
// call the transformations where the assumption is known to hold and do not test it.
//
// Operands that are not all finite pass: the result is then not finite either, whichever
// algorithm computes it.
*/
// 'x' is zero, or its exponent is not below that of 'y'. The exponents compare as the biased
// exponent fields do, once a subnormal number is given the exponent of the smallest normal
// one, whose ulp it shares.
template <typename _FpType>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool
__fpmp_fast_two_sum_precondition(const _FpType __x, const _FpType __y) noexcept
{
  if (!::cuda::std::isfinite(__x) || !::cuda::std::isfinite(__y) || __x == _FpType{0})
  {
    return true;
  }
  const int __y_exp = ::cuda::std::__fp_get_exp_biased(__y);
  return __y_exp <= 1 || ::cuda::std::__fp_get_exp_biased(__x) >= __y_exp;
}

// 'm' * 'y' is exact: their 2Mult leaves no residual. A product that overflows leaves an
// infinite one. One that underflows can lose its last bits unseen.
template <typename _FpType>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool
__fpmp_exact_product_precondition(const _FpType __y, const _FpType __m) noexcept
{
  if (!::cuda::std::isfinite(__y) || !::cuda::std::isfinite(__m))
  {
    return true;
  }
  _FpType __residual;
  (void) ::cuda::__fpmp_two_mult_fma(__y, __m, &__residual);
  return __residual == _FpType{0};
}

// The same for the product folded into 'x' + 'm' * 'y'.
template <typename _FpType>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool
__fpmp_two_sum_scaled_precondition(const _FpType __x, const _FpType __y, const _FpType __m) noexcept
{
  return !::cuda::std::isfinite(__x) || ::cuda::__fpmp_exact_product_precondition(__y, __m);
}

// 'hi' - 's' is exact, 'hi' being 'x' * 'y' + 's' rounded: the 2Sum of 'hi' and -'s' leaves
// no residual. This is the whole of the assumption, not a sufficient part of it: 'lo' is the
// error of the fma plus that residual, rounded.
template <typename _FpType>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE bool
__fpmp_fast_two_fma_precondition(const _FpType __x, const _FpType __y, const _FpType __s) noexcept
{
  const _FpType __res_hi = ::cuda::__fpmp_fma_rn(__x, __y, __s);
  if (!::cuda::std::isfinite(__s) || !::cuda::std::isfinite(__res_hi))
  {
    return true;
  }
  _FpType __residual;
  (void) ::cuda::__fpmp_two_sum(__res_hi, -__s, &__residual);
  return __residual == _FpType{0};
}

// double -> (hi, lo) conversions (plain versions)
// only for the C++ class below to be optimized in compile-time
_CCCL_HOST_DEVICE_API constexpr void __fpmp_from_double(const double __x, float* __res_hi, float* __res_lo) noexcept
{
  *__res_hi = (float) __x;
  *__res_lo = (float) (__x - (double) (float) __x);
}
_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

// ---------------------------------------------------------------------------
// This header is the shared base for the per-operation implementation families
// (fpmp_impl_{cvt,muladd,divsqrt,cmp,atomic}.h): the internal macros, the fp128
// vocabulary type, and the __fpmp_* primitives above. It deliberately does NOT
// include the family headers -- that would create a self-referential cycle
// (family -> base -> family) that breaks standalone (internal_headers)
// compilation. Instead each family includes this base plus the specific sibling
// families it depends on, and the aggregator <cuda/__fp/fpmp.h> pulls in the full
// family set. (Mirrors the fpemu layout, where fpemu.h aggregates the
// fpemu_impl_*.h families.)
//
// NOTE: the freestanding fpmp2 atomics (atomicAdd/atomicSub) and warp-shuffle
// helpers live in <cuda/__fp/fpmp.h>, after the fpmp2 class definition, since
// they are public class-dependent free functions rather than internal impl.
// ---------------------------------------------------------------------------

#endif // _CUDA___FP_FPMP_IMPL_H
