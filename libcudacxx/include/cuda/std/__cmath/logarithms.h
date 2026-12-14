// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_LOGARITHMS_H
#define _CUDA_STD___CMATH_LOGARITHMS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__bit/bit_cast.h>
#include <cuda/std/__bit/integral.h>
#include <cuda/std/__cmath/abs.h> // IWYU pragma: keep
#include <cuda/std/__cmath/fpclassify.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/fp.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__host_stdlib/math.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_extended_arithmetic.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// log

#if _CCCL_CHECK_BUILTIN(builtin_log) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_LOGF(...) __builtin_logf(__VA_ARGS__)
#  define _CCCL_BUILTIN_LOG(...)  __builtin_log(__VA_ARGS__)
#  define _CCCL_BUILTIN_LOGL(...) __builtin_logl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_log)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "logf"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_LOGF
#  undef _CCCL_BUILTIN_LOG
#  undef _CCCL_BUILTIN_LOGL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float log(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOGF
  return _CCCL_BUILTIN_LOGF(__x);
#else // ^^^ _CCCL_BUILTIN_LOGF ^^^ / vvv !_CCCL_BUILTIN_LOGF vvv
  return ::logf(__x);
#endif // !_CCCL_BUILTIN_LOGF
}

[[nodiscard]] _CCCL_API inline float logf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOGF
  return _CCCL_BUILTIN_LOGF(__x);
#else // ^^^ _CCCL_BUILTIN_LOGF ^^^ / vvv !_CCCL_BUILTIN_LOGF vvv
  return ::logf(__x);
#endif // !_CCCL_BUILTIN_LOGF
}

[[nodiscard]] _CCCL_API inline double log(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG
  return _CCCL_BUILTIN_LOG(__x);
#else // ^^^ _CCCL_BUILTIN_LOG ^^^ / vvv !_CCCL_BUILTIN_LOG vvv
  return ::log(__x);
#endif // !_CCCL_BUILTIN_LOG
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double log(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LOGL
  return _CCCL_BUILTIN_LOGL(__x);
#  else // ^^^ _CCCL_BUILTIN_LOGL ^^^ / vvv !_CCCL_BUILTIN_LOGL vvv
  return ::logl(__x);
#  endif // !_CCCL_BUILTIN_LOGL
}

[[nodiscard]] _CCCL_API inline long double logl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LOGL
  return _CCCL_BUILTIN_LOGL(__x);
#  else // ^^^ _CCCL_BUILTIN_LOGL ^^^ / vvv !_CCCL_BUILTIN_LOGL vvv
  return ::logl(__x);
#  endif // !_CCCL_BUILTIN_LOGL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

// The functions of <cuda_fp16.h> and <cuda_bf16.h> are called unqualified, which defers their lookup until the user
// has included those headers. See <cuda/std/__floating_point/nvfp16.h>.
#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __half>)
[[nodiscard]] _CCCL_API _Tp log(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_53, (return hlog(__x);), ({ // NOLINT(cccl-avoid-adl)
                      float __vf      = ::cuda::std::__nvfp16_to_float(__x);
                      __vf            = ::cuda::std::logf(__vf);
                      auto __ret_repr = ::cuda::std::__fp_get_storage(__float2half_rn(__fp_adl_arg<float, _Tp>{__vf}));

                      ::cuda::std::uint16_t __repr = ::cuda::std::__fp_get_storage(__x);
                      if (__repr == 7544)
                      {
                        __ret_repr -= 1;
                      }

                      return ::cuda::std::__fp_from_storage<_Tp>(__ret_repr);
                    }))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_bfloat16>)
[[nodiscard]] _CCCL_API _Tp log(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hlog(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::logf(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double log(_Integer __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG
  return _CCCL_BUILTIN_LOG((double) __x);
#else // ^^^ _CCCL_BUILTIN_LOG ^^^ / vvv !_CCCL_BUILTIN_LOG vvv
  return ::log((double) __x);
#endif // !_CCCL_BUILTIN_LOG
}

// log10

#if _CCCL_CHECK_BUILTIN(builtin_log10) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_LOG10F(...) __builtin_log10f(__VA_ARGS__)
#  define _CCCL_BUILTIN_LOG10(...)  __builtin_log10(__VA_ARGS__)
#  define _CCCL_BUILTIN_LOG10L(...) __builtin_log10l(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_log10)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "log10f"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_LOG10F
#  undef _CCCL_BUILTIN_LOG10
#  undef _CCCL_BUILTIN_LOG10L
#endif //  _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float log10(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG10F
  return _CCCL_BUILTIN_LOG10F(__x);
#else // ^^^ _CCCL_BUILTIN_LOG10F ^^^ / vvv !_CCCL_BUILTIN_LOG10F vvv
  return ::log10f(__x);
#endif // !_CCCL_BUILTIN_LOG10F
}

[[nodiscard]] _CCCL_API inline float log10f(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG10F
  return _CCCL_BUILTIN_LOG10F(__x);
#else // ^^^ _CCCL_BUILTIN_LOG10F ^^^ / vvv !_CCCL_BUILTIN_LOG10F vvv
  return ::log10f(__x);
#endif // !_CCCL_BUILTIN_LOG10F
}

[[nodiscard]] _CCCL_API inline double log10(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG10
  return _CCCL_BUILTIN_LOG10(__x);
#else // ^^^ _CCCL_BUILTIN_LOG10 ^^^ / vvv !_CCCL_BUILTIN_LOG10 vvv
  return ::log10(__x);
#endif // !_CCCL_BUILTIN_LOG10
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double log10(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LOG10L
  return _CCCL_BUILTIN_LOG10L(__x);
#  else // ^^^ _CCCL_BUILTIN_LOG10L ^^^ / vvv !_CCCL_BUILTIN_LOG10L vvv
  return ::log10l(__x);
#  endif // !_CCCL_BUILTIN_LOG10L
}

[[nodiscard]] _CCCL_API inline long double log10l(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LOG10L
  return _CCCL_BUILTIN_LOG10L(__x);
#  else // ^^^ _CCCL_BUILTIN_LOG10L ^^^ / vvv !_CCCL_BUILTIN_LOG10L vvv
  return ::log10l(__x);
#  endif // !_CCCL_BUILTIN_LOG10L
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __half>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp log10(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_PROVIDES_SM_53,
    (return hlog10(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::log10f(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_bfloat16>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp log10(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hlog10(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::log10f(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double log10(_Integer __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG10
  return _CCCL_BUILTIN_LOG10((double) __x);
#else // ^^^ _CCCL_BUILTIN_LOG10 ^^^ / vvv !_CCCL_BUILTIN_LOG10 vvv
  return ::log10((double) __x);
#endif // !_CCCL_BUILTIN_LOG10
}

// ilogb

//! @brief Whether the format is IEEE-like (implicit leading bit, all-ones exponent for infinity and NaN), so that
//! classification can use the exponent and mantissa fields directly.
template <class _Tp>
inline constexpr bool __fp_is_ieee_like_v =
  __fp_has_implicit_bit_v<__fp_format_of_v<_Tp>> && __fp_has_inf_v<__fp_format_of_v<_Tp>>
  && __fp_has_nan_v<__fp_format_of_v<_Tp>>;

//! @brief floor(log2(|x|)) of a finite, nonzero x. A subnormal has a zero exponent field, so its exponent is the
//! minimum exponent corrected by the position of the leading mantissa bit.
template <class _Tp>
[[nodiscard]] _CCCL_API inline constexpr int __ilogb_finite_nonzero(_Tp __x) noexcept
{
  constexpr auto __fmt       = __fp_format_of_v<_Tp>;
  constexpr int __frac_nbits = __fp_mant_nbits_v<__fmt> - (__fp_has_implicit_bit_v<__fmt> ? 0 : 1);
  const int __biased         = ::cuda::std::__fp_get_exp_biased(__x);
  const auto __mant = static_cast<__fp_storage_t<__fmt>>(::cuda::std::__fp_get_storage(__x) & __fp_mant_mask_v<__fmt>);
  // select instead of a branch: the subnormal value is cheap to compute and a branch splits the warp
  const int __sub = static_cast<int>(::cuda::std::bit_width(__mant)) - __frac_nbits - __fp_exp_bias_v<__fmt>;
  return (__biased != 0) ? __biased - __fp_exp_bias_v<__fmt> : __sub;
}

template <class _Tp>
[[nodiscard]] _CCCL_API inline constexpr int __ilogb_impl(_Tp __x) noexcept
{
#if _CCCL_HAS_CONSTEXPR_BIT_CAST()
  // without a constexpr bit_cast, reading the storage first would make ilogb(0) and ilogb(inf) non-constexpr
  if constexpr (__fp_is_ieee_like_v<_Tp>)
  {
    // classify with the integer fields: cheaper than fpclassify and the subnormal case needs them anyway. The classes
    // are selected instead of returned early, because a branch splits the warp
    constexpr auto __fmt   = __fp_format_of_v<_Tp>;
    const auto __bits      = ::cuda::std::__fp_get_storage(__x);
    const bool __mant_zero = (__bits & __fp_mant_mask_v<__fmt>) == 0;
    const bool __special   = ::cuda::std::__fp_get_exp_biased(__x) == (1 << __fp_exp_nbits_v<__fmt>) -1;
    const bool __zero      = static_cast<__fp_storage_t<__fmt>>(__bits & ~__fp_sign_mask_v<__fmt>) == 0;
    const int __result     = __zero ? FP_ILOGB0 : ::cuda::std::__ilogb_finite_nonzero(__x);
    return __special ? (__mant_zero ? (numeric_limits<int>::max)() : FP_ILOGBNAN) : __result;
  }
  else
#endif // _CCCL_HAS_CONSTEXPR_BIT_CAST()
  {
    const auto __fp = ::cuda::std::fpclassify(__x);
    // FP_ILOGB0 and FP_ILOGBNAN may have the same value, but the cases are semantically distinct.
    // NOLINTBEGIN(bugprone-branch-clone)
    if (__fp == FP_ZERO)
    {
      return FP_ILOGB0;
    }
    if (__fp == FP_NAN)
    {
      return FP_ILOGBNAN;
    }
    // NOLINTEND(bugprone-branch-clone)
    if (__fp == FP_INFINITE)
    {
      return (numeric_limits<int>::max)();
    }
    return ::cuda::std::__ilogb_finite_nonzero(__x);
  }
}

_CCCL_TEMPLATE(typename _Tp)
_CCCL_REQUIRES(__is_extended_arithmetic_v<_Tp>)
[[nodiscard]] _CCCL_API inline constexpr int ilogb(_Tp __x) noexcept
{
  if constexpr (is_integral_v<_Tp>)
  {
    return ::cuda::std::__ilogb_impl(static_cast<double>(__x));
  }
  else
  {
    return ::cuda::std::__ilogb_impl(__x);
  }
}

[[nodiscard]] _CCCL_API inline constexpr int ilogbf(float __x) noexcept
{
  return ::cuda::std::__ilogb_impl(__x);
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline constexpr int ilogbl(long double __x) noexcept
{
  return ::cuda::std::__ilogb_impl(__x);
}
#endif // _CCCL_HAS_LONG_DOUBLE()

// log1p

#if _CCCL_CHECK_BUILTIN(builtin_log1p) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_LOG1PF(...) __builtin_log1pf(__VA_ARGS__)
#  define _CCCL_BUILTIN_LOG1P(...)  __builtin_log1p(__VA_ARGS__)
#  define _CCCL_BUILTIN_LOG1PL(...) __builtin_log1pl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_log1p)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "log1p"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_LOG1PF
#  undef _CCCL_BUILTIN_LOG1P
#  undef _CCCL_BUILTIN_LOG1PL
#endif //  _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float log1p(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG1PF
  return _CCCL_BUILTIN_LOG1PF(__x);
#else // ^^^ _CCCL_BUILTIN_LOG1PF ^^^ / vvv !_CCCL_BUILTIN_LOG1PF vvv
  return ::log1pf(__x);
#endif // !_CCCL_BUILTIN_LOG1PF
}

[[nodiscard]] _CCCL_API inline float log1pf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG1PF
  return _CCCL_BUILTIN_LOG1PF(__x);
#else // ^^^ _CCCL_BUILTIN_LOG1PF ^^^ / vvv !_CCCL_BUILTIN_LOG1PF vvv
  return ::log1pf(__x);
#endif // !_CCCL_BUILTIN_LOG1PF
}

[[nodiscard]] _CCCL_API inline double log1p(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG1P
  return _CCCL_BUILTIN_LOG1P(__x);
#else // ^^^ _CCCL_BUILTIN_LOG1P ^^^ / vvv !_CCCL_BUILTIN_LOG1P vvv
  return ::log1p(__x);
#endif // !_CCCL_BUILTIN_LOG1P
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double log1p(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LOG1PL
  return _CCCL_BUILTIN_LOG1PL(__x);
#  else // ^^^ _CCCL_BUILTIN_LOG1PL ^^^ / vvv !_CCCL_BUILTIN_LOG1PL vvv
  return ::log1pl(__x);
#  endif // !_CCCL_BUILTIN_LOG1PL
}

[[nodiscard]] _CCCL_API inline long double log1pl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LOG1PL
  return _CCCL_BUILTIN_LOG1PL(__x);
#  else // ^^^ _CCCL_BUILTIN_LOG1PL ^^^ / vvv !_CCCL_BUILTIN_LOG1PL vvv
  return ::log1pl(__x);
#  endif // !_CCCL_BUILTIN_LOG1PL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp log1p(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::log1pf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double log1p(_Integer __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG1P
  return _CCCL_BUILTIN_LOG1P((double) __x);
#else // ^^^ _CCCL_BUILTIN_LOG1P ^^^ / vvv !_CCCL_BUILTIN_LOG1P vvv
  return ::log1p((double) __x);
#endif // !_CCCL_BUILTIN_LOG1P
}

// log2

#if _CCCL_CHECK_BUILTIN(builtin_log2) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_LOG2F(...) __builtin_log2f(__VA_ARGS__)
#  define _CCCL_BUILTIN_LOG2(...)  __builtin_log2(__VA_ARGS__)
#  define _CCCL_BUILTIN_LOG2L(...) __builtin_log2l(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_log1)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "log2f"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_LOG2F
#  undef _CCCL_BUILTIN_LOG2
#  undef _CCCL_BUILTIN_LOG2L
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float log2(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG2F
  return _CCCL_BUILTIN_LOG2F(__x);
#else // ^^^ _CCCL_BUILTIN_LOG2F ^^^ / vvv !_CCCL_BUILTIN_LOG2F vvv
  return ::log2f(__x);
#endif // !_CCCL_BUILTIN_LOG2F
}

[[nodiscard]] _CCCL_API inline float log2f(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG2F
  return _CCCL_BUILTIN_LOG2F(__x);
#else // ^^^ _CCCL_BUILTIN_LOG2F ^^^ / vvv !_CCCL_BUILTIN_LOG2F vvv
  return ::log2f(__x);
#endif // !_CCCL_BUILTIN_LOG2F
}

[[nodiscard]] _CCCL_API inline double log2(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG2
  return _CCCL_BUILTIN_LOG2(__x);
#else // ^^^ _CCCL_BUILTIN_LOG2 ^^^ / vvv !_CCCL_BUILTIN_LOG2 vvv
  return ::log2(__x);
#endif // !_CCCL_BUILTIN_LOG2
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double log2(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LOG2L
  return _CCCL_BUILTIN_LOG2L(__x);
#  else // ^^^ _CCCL_BUILTIN_LOG2L ^^^ / vvv !_CCCL_BUILTIN_LOG2L vvv
  return ::log2l(__x);
#  endif // !_CCCL_BUILTIN_LOG2L
}

[[nodiscard]] _CCCL_API inline long double log2l(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LOG2L
  return _CCCL_BUILTIN_LOG2L(__x);
#  else // ^^^ _CCCL_BUILTIN_LOG2L ^^^ / vvv !_CCCL_BUILTIN_LOG2L vvv
  return ::log2l(__x);
#  endif // !_CCCL_BUILTIN_LOG2L
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __half>)
[[nodiscard]] _CCCL_API _Tp log2(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_PROVIDES_SM_53,
    (return hlog2(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::log2f(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_bfloat16>)
[[nodiscard]] _CCCL_API _Tp log2(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hlog2(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::log2f(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double log2(_Integer __x) noexcept
{
#ifdef _CCCL_BUILTIN_LOG2
  return _CCCL_BUILTIN_LOG2((double) __x);
#else // ^^^ _CCCL_BUILTIN_LOG2 ^^^ / vvv !_CCCL_BUILTIN_LOG2 vvv
  return ::log2((double) __x);
#endif // !_CCCL_BUILTIN_LOG2
}

// logb

template <class _Tp>
[[nodiscard]] _CCCL_API inline constexpr _Tp __logb_impl(_Tp __x) noexcept
{
#if _CCCL_HAS_CONSTEXPR_BIT_CAST()
  if constexpr (__fp_is_ieee_like_v<_Tp>)
  {
    // classify with the integer fields and select the result, see __ilogb_impl
    constexpr auto __fmt   = __fp_format_of_v<_Tp>;
    const auto __bits      = ::cuda::std::__fp_get_storage(__x);
    const bool __mant_zero = (__bits & __fp_mant_mask_v<__fmt>) == 0;
    const bool __special   = ::cuda::std::__fp_get_exp_biased(__x) == (1 << __fp_exp_nbits_v<__fmt>) -1;
    const bool __zero      = static_cast<__fp_storage_t<__fmt>>(__bits & ~__fp_sign_mask_v<__fmt>) == 0;
    const _Tp __result     = __zero ? ::cuda::std::__fp_neg<_Tp>(::cuda::std::__fp_inf<_Tp>())
                                    : static_cast<_Tp>(::cuda::std::__ilogb_finite_nonzero(__x));
    return __special ? (__mant_zero ? ::cuda::std::__fp_inf<_Tp>() : ::cuda::std::__fp_nan<_Tp>()) : __result;
  }
  else
#endif // _CCCL_HAS_CONSTEXPR_BIT_CAST()
  {
    const auto __fp = ::cuda::std::fpclassify(__x);
    if (__fp == FP_ZERO)
    {
      return ::cuda::std::__fp_neg<_Tp>(::cuda::std::__fp_inf<_Tp>());
    }
    if (__fp == FP_NAN)
    {
      return ::cuda::std::__fp_nan<_Tp>();
    }
    if (__fp == FP_INFINITE)
    {
      return ::cuda::std::__fp_inf<_Tp>();
    }

#if _CCCL_HAS_CONSTEXPR_BIT_CAST()
    return static_cast<_Tp>(::cuda::std::__ilogb_finite_nonzero(__x));
#else // ^^^ _CCCL_HAS_CONSTEXPR_BIT_CAST() ^^^ / vvv !_CCCL_HAS_CONSTEXPR_BIT_CAST() vvv
    // We need to go through the slow emulation for old GCC
    if constexpr (__fp_is_native_type_v<_Tp>)
    {
      // scaling by the radix is exact, also for subnormals
      __x       = ::cuda::std::fabs(__x);
      int __exp = 0;
      while (__x >= _Tp(numeric_limits<_Tp>::radix))
      {
        __x /= numeric_limits<_Tp>::radix;
        __exp += 1;
      }
      while (__x < _Tp(1))
      {
        __x *= numeric_limits<_Tp>::radix;
        __exp -= 1;
      }
      return static_cast<_Tp>(__exp);
    }
    else
    {
      return static_cast<_Tp>(::cuda::std::__ilogb_finite_nonzero(__x));
    }
#endif // !_CCCL_HAS_CONSTEXPR_BIT_CAST()
  }
}

[[nodiscard]] _CCCL_API inline constexpr float logbf(float __x) noexcept
{
  return ::cuda::std::__logb_impl(__x);
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline constexpr long double logbl(long double __x) noexcept
{
  return ::cuda::std::__logb_impl(__x);
}
#endif // _CCCL_HAS_LONG_DOUBLE()

template <class _Tp, enable_if_t<__is_extended_arithmetic_v<_Tp>, int> = 0>
[[nodiscard]] _CCCL_API inline constexpr conditional_t<is_integral_v<_Tp>, double, _Tp> logb(_Tp __x) noexcept
{
  if constexpr (is_integral_v<_Tp>)
  {
    return ::cuda::std::__logb_impl(static_cast<double>(__x));
  }
  else
  {
    return ::cuda::std::__logb_impl(__x);
  }
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_LOGARITHMS_H
