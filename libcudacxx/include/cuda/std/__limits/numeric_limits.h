//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___LIMITS_NUMERIC_LIMITS_H
#define _CUDA_STD___LIMITS_NUMERIC_LIMITS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__bit/bit_cast.h> // IWYU pragma: keep
#include <cuda/std/__type_traits/is_extended_floating_point.h>
#include <cuda/std/__type_traits/is_floating_point.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/cfloat>
#include <cuda/std/climits>

#include <cuda/std/__cccl/prologue.h>

// <windows.h> defines `min` and `max` as function-like macros.
#if _CCCL_OS(WINDOWS) && defined(min)
#  pragma push_macro("min")
#  undef min
#  define _LIBCUDACXX_POP_MACRO_min
#endif // _CCCL_OS(WINDOWS) && defined(min)
#if _CCCL_OS(WINDOWS) && defined(max)
#  pragma push_macro("max")
#  undef max
#  define _LIBCUDACXX_POP_MACRO_max
#endif // _CCCL_OS(WINDOWS) && defined(max)

#if _CCCL_CHECK_BUILTIN(builtin_huge_val) || _CCCL_COMPILER(MSVC) || _CCCL_COMPILER(GCC, <, 10)
#  define _CCCL_BUILTIN_HUGE_VAL() __builtin_huge_val()
#elif _CCCL_CUDA_COMPILER(NVRTC)
#  define _CCCL_BUILTIN_HUGE_VAL() static_cast<double>(__INFINITY__)
#endif // ^^^ has _CCCL_BUILTIN_HUGE_VAL ^^^

#if _CCCL_CHECK_BUILTIN(builtin_huge_vall) || _CCCL_COMPILER(GCC, <, 10)
#  define _CCCL_BUILTIN_HUGE_VALL() __builtin_huge_vall()
#elif _CCCL_COMPILER(MSVC) || _CCCL_CUDA_COMPILER(NVRTC)
#  define _CCCL_BUILTIN_HUGE_VALL() static_cast<long double>(_CCCL_BUILTIN_HUGE_VAL())
#endif // ^^^ has _CCCL_BUILTIN_HUGE_VALL ^^^

#if _CCCL_CHECK_BUILTIN(builtin_nan) || _CCCL_COMPILER(MSVC) || _CCCL_COMPILER(GCC, <, 10)
#  define _CCCL_BUILTIN_NAN() __builtin_nan("")
#elif _CCCL_CUDA_COMPILER(NVRTC)
#  define _CCCL_BUILTIN_NAN() static_cast<double>(__NAN__)
#endif // ^^^ has _CCCL_BUILTIN_NAN ^^^

#if _CCCL_CHECK_BUILTIN(builtin_nanl) || _CCCL_COMPILER(GCC, <, 10)
#  define _CCCL_BUILTIN_NANL() __builtin_nanl("")
#elif _CCCL_COMPILER(MSVC) || _CCCL_CUDA_COMPILER(NVRTC)
#  define _CCCL_BUILTIN_NANL() static_cast<long double>(_CCCL_BUILTIN_NAN())
#endif // ^^^ has _CCCL_BUILTIN_NANL ^^^

_CCCL_BEGIN_NAMESPACE_CUDA_STD

enum float_round_style // NOLINT(cppcoreguidelines-use-enum-class,readability-enum-initial-value)
{
  round_indeterminate       = -1,
  round_toward_zero         = 0,
  round_to_nearest          = 1,
  round_toward_infinity     = 2,
  round_toward_neg_infinity = 3
};

// NOLINTNEXTLINE(readability-enum-initial-value)
enum _CCCL_DEPRECATED_IN_CXX23 float_denorm_style // NOLINT(cppcoreguidelines-use-enum-class)
{
  denorm_indeterminate = -1,
  denorm_absent        = 0,
  denorm_present       = 1
};

enum class __numeric_limits_type
{
  __integral,
  __bool,
  __floating_point,
  __other,
};

template <class _Tp>
[[nodiscard]] _CCCL_API _CCCL_CONSTEVAL __numeric_limits_type __make_numeric_limits_type() noexcept
{
  if constexpr (is_same_v<_Tp, bool>)
  {
    return __numeric_limits_type::__bool;
  }
  else if constexpr (is_integral_v<_Tp>)
  {
    return __numeric_limits_type::__integral;
  }
  else if constexpr (is_floating_point_v<_Tp> || __is_extended_floating_point_v<_Tp>)
  {
    return __numeric_limits_type::__floating_point;
  }
  else
  {
    return __numeric_limits_type::__other;
  }
}

// To avoid including nvfp headers, we add the _Up type defaulted to _Tp which makes the specialization still be a
// template, which won't be instantiated unless the numeric_limits<_Tp> class is instantiated. The specialization should
// look as:
//
// template <class _Tp>
// class __numeric_limits_impl<__nvfp_type, __numeric_limits_type::__floating_point, _Tp>
// { ... };
//
// and _Tp should be used everywhere instead of __nvfp_type.
template <class _Tp, __numeric_limits_type = ::cuda::std::__make_numeric_limits_type<_Tp>(), class _Up = _Tp>
class __numeric_limits_impl
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type min() noexcept
  {
    return type();
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type max() noexcept
  {
    return type();
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type lowest() noexcept
  {
    return type();
  }

  static constexpr int digits       = 0;
  static constexpr int digits10     = 0;
  static constexpr int max_digits10 = 0;
  static constexpr bool is_signed   = false;
  static constexpr bool is_integer  = false;
  static constexpr bool is_exact    = false;
  static constexpr int radix        = 0;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type epsilon() noexcept
  {
    return type();
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type round_error() noexcept
  {
    return type();
  }

  static constexpr int min_exponent   = 0;
  static constexpr int min_exponent10 = 0;
  static constexpr int max_exponent   = 0;
  static constexpr int max_exponent10 = 0;

  static constexpr bool has_infinity                                       = false;
  static constexpr bool has_quiet_NaN                                      = false;
  static constexpr bool has_signaling_NaN                                  = false;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_absent;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type infinity() noexcept
  {
    return type();
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type quiet_NaN() noexcept
  {
    return type();
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type signaling_NaN() noexcept
  {
    return type();
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type denorm_min() noexcept
  {
    return type();
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = false;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_toward_zero;
};

template <class _Tp>
class __numeric_limits_impl<_Tp, __numeric_limits_type::__integral>
{
public:
  using type = _Tp;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = type(-1) < type(0);
  static constexpr int digits       = static_cast<int>((sizeof(type) * CHAR_BIT) - static_cast<int>(is_signed));
  static constexpr int digits10     = digits * 3 / 10;
  static constexpr int max_digits10 = 0;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type min() noexcept
  {
    return static_cast<_Tp>(~max());
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type max() noexcept
  {
    using _Up = make_unsigned_t<_Tp>;
    return static_cast<_Tp>(static_cast<_Up>(~_Up{0}) >> static_cast<int>(is_signed));
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type lowest() noexcept
  {
    return min();
  }

  static constexpr bool is_integer = true;
  static constexpr bool is_exact   = true;
  static constexpr int radix       = 2;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type epsilon() noexcept
  {
    return type(0);
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type round_error() noexcept
  {
    return type(0);
  }

  static constexpr int min_exponent   = 0;
  static constexpr int min_exponent10 = 0;
  static constexpr int max_exponent   = 0;
  static constexpr int max_exponent10 = 0;

  static constexpr bool has_infinity                                       = false;
  static constexpr bool has_quiet_NaN                                      = false;
  static constexpr bool has_signaling_NaN                                  = false;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_absent;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type infinity() noexcept
  {
    return type(0);
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type quiet_NaN() noexcept
  {
    return type(0);
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type signaling_NaN() noexcept
  {
    return type(0);
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type denorm_min() noexcept
  {
    return type(0);
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = !is_signed;

#if (_CCCL_HOST_ARCH(X86_64) && _CCCL_OS(LINUX)) || defined(__pnacl__) || defined(__wasm__)
  static constexpr bool traps = true;
#else
  static constexpr bool traps = false;
#endif
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_toward_zero;
};

template <>
class __numeric_limits_impl<bool, __numeric_limits_type::__bool>
{
public:
  using type = bool;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = false;
  static constexpr int digits       = 1;
  static constexpr int digits10     = 0;
  static constexpr int max_digits10 = 0;

  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type min() noexcept
  {
    return false;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type max() noexcept
  {
    return true;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type lowest() noexcept
  {
    return min();
  }

  static constexpr bool is_integer = true;
  static constexpr bool is_exact   = true;
  static constexpr int radix       = 2;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type epsilon() noexcept
  {
    return false;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type round_error() noexcept
  {
    return false;
  }

  static constexpr int min_exponent   = 0;
  static constexpr int min_exponent10 = 0;
  static constexpr int max_exponent   = 0;
  static constexpr int max_exponent10 = 0;

  static constexpr bool has_infinity                                       = false;
  static constexpr bool has_quiet_NaN                                      = false;
  static constexpr bool has_signaling_NaN                                  = false;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_absent;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type infinity() noexcept
  {
    return false;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type quiet_NaN() noexcept
  {
    return false;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type signaling_NaN() noexcept
  {
    return false;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type denorm_min() noexcept
  {
    return false;
  }

  static constexpr bool is_iec559  = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_toward_zero;
};

template <>
class __numeric_limits_impl<float, __numeric_limits_type::__floating_point>
{
public:
  using type = float;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = FLT_MANT_DIG;
  static constexpr int digits10     = FLT_DIG;
  static constexpr int max_digits10 = 2 + ((digits * 30103l) / 100000l);
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type min() noexcept
  {
    return FLT_MIN;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type max() noexcept
  {
    return FLT_MAX;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type lowest() noexcept
  {
    return -max();
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type epsilon() noexcept
  {
    return FLT_EPSILON;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type round_error() noexcept
  {
    return 0.5F;
  }

  static constexpr int min_exponent   = FLT_MIN_EXP;
  static constexpr int min_exponent10 = FLT_MIN_10_EXP;
  static constexpr int max_exponent   = FLT_MAX_EXP;
  static constexpr int max_exponent10 = FLT_MAX_10_EXP;

  static constexpr bool has_infinity                                       = true;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = true;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;

  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type infinity() noexcept
  {
#ifdef _CCCL_BUILTIN_HUGE_VALF
    return _CCCL_BUILTIN_HUGE_VALF();
#else // ^^^ _CCCL_BUILTIN_HUGE_VALF ^^^ // vvv !_CCCL_BUILTIN_HUGE_VALF vvv
    return ::cuda::std::bit_cast<type>(0x7f800000);
#endif // ^^^ !_CCCL_BUILTIN_HUGE_VALF ^^^
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type quiet_NaN() noexcept
  {
#ifdef _CCCL_BUILTIN_NANF
    return _CCCL_BUILTIN_NANF();
#else // ^^^ _CCCL_BUILTIN_NANF ^^^ // vvv !_CCCL_BUILTIN_NANF vvv
    return ::cuda::std::bit_cast<type>(0x7fc00000);
#endif // ^^^ !_CCCL_BUILTIN_NANF ^^^
  }
#ifdef _CCCL_BUILTIN_NANSF
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type signaling_NaN() noexcept
  {
    return _CCCL_BUILTIN_NANSF();
  }
#else // ^^^ _CCCL_BUILTIN_NANSF ^^^ // vvv !_CCCL_BUILTIN_NANSF vvv
  [[nodiscard]] _CCCL_TRIVIAL_API static _CCCL_CONSTEXPR_BIT_CAST type signaling_NaN() noexcept
  {
    return ::cuda::std::bit_cast<type>(0x7fa00000);
  }
#endif // !_CCCL_BUILTIN_NANSF
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type denorm_min() noexcept
  {
#ifdef FLT_TRUE_MIN
    return FLT_TRUE_MIN;
#else // ^^^ FLT_TRUE_MIN ^^^ // vvv !FLT_TRUE_MIN vvv
    return __FLT_DENORM_MIN__;
#endif // ^^^ !FLT_TRUE_MIN ^^^
  }

  static constexpr bool is_iec559  = true;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};

template <>
class __numeric_limits_impl<double, __numeric_limits_type::__floating_point>
{
public:
  using type = double;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = DBL_MANT_DIG;
  static constexpr int digits10     = DBL_DIG;
  static constexpr int max_digits10 = 2 + ((digits * 30103l) / 100000l);
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type min() noexcept
  {
    return DBL_MIN;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type max() noexcept
  {
    return DBL_MAX;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type lowest() noexcept
  {
    return -max();
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type epsilon() noexcept
  {
    return DBL_EPSILON;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type round_error() noexcept
  {
    return 0.5;
  }

  static constexpr int min_exponent   = DBL_MIN_EXP;
  static constexpr int min_exponent10 = DBL_MIN_10_EXP;
  static constexpr int max_exponent   = DBL_MAX_EXP;
  static constexpr int max_exponent10 = DBL_MAX_10_EXP;

  static constexpr bool has_infinity                                       = true;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = true;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;

  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type infinity() noexcept
  {
#ifdef _CCCL_BUILTIN_HUGE_VAL
    return _CCCL_BUILTIN_HUGE_VAL();
#else // ^^^ _CCCL_BUILTIN_HUGE_VAL ^^^ // vvv !_CCCL_BUILTIN_HUGE_VAL vvv
    return ::cuda::std::bit_cast<type>(0x7ff0000000000000);
#endif // ^^^ !_CCCL_BUILTIN_HUGE_VAL ^^^
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type quiet_NaN() noexcept
  {
#ifdef _CCCL_BUILTIN_NAN
    return _CCCL_BUILTIN_NAN();
#else // ^^^ _CCCL_BUILTIN_NAN ^^^ // vvv !_CCCL_BUILTIN_NAN vvv
    return ::cuda::std::bit_cast<type>(0x7ff8000000000000);
#endif // ^^^ !_CCCL_BUILTIN_NAN ^^^
  }
#ifdef _CCCL_BUILTIN_NANS
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type signaling_NaN() noexcept
  {
    return _CCCL_BUILTIN_NANS();
  }
#else // ^^^ _CCCL_BUILTIN_NANS ^^^ // vvv !_CCCL_BUILTIN_NANS vvv
  [[nodiscard]] _CCCL_TRIVIAL_API static _CCCL_CONSTEXPR_BIT_CAST type signaling_NaN() noexcept
  {
    return ::cuda::std::bit_cast<type>(0x7ff4000000000000);
  }
#endif // !_CCCL_BUILTIN_NANS
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type denorm_min() noexcept
  {
#ifdef DBL_TRUE_MIN
    return DBL_TRUE_MIN;
#else // ^^^ DBL_TRUE_MIN ^^^ // vvv !DBL_TRUE_MIN vvv
    return __DBL_DENORM_MIN__;
#endif // ^^^ !DBL_TRUE_MIN ^^^
  }

  static constexpr bool is_iec559  = true;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
};

template <>
class __numeric_limits_impl<long double, __numeric_limits_type::__floating_point>
{
public:
#if _CCCL_HAS_LONG_DOUBLE()
  using type = long double;

  static constexpr bool is_specialized = true;

  static constexpr bool is_signed   = true;
  static constexpr int digits       = LDBL_MANT_DIG;
  static constexpr int digits10     = LDBL_DIG;
  static constexpr int max_digits10 = 2 + ((digits * 30103l) / 100000l);
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type min() noexcept
  {
    return LDBL_MIN;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type max() noexcept
  {
    return LDBL_MAX;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type lowest() noexcept
  {
    return -max();
  }

  static constexpr bool is_integer = false;
  static constexpr bool is_exact   = false;
  static constexpr int radix       = FLT_RADIX;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type epsilon() noexcept
  {
    return LDBL_EPSILON;
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type round_error() noexcept
  {
    return 0.5L;
  }

  static constexpr int min_exponent   = LDBL_MIN_EXP;
  static constexpr int min_exponent10 = LDBL_MIN_10_EXP;
  static constexpr int max_exponent   = LDBL_MAX_EXP;
  static constexpr int max_exponent10 = LDBL_MAX_10_EXP;

  static constexpr bool has_infinity                                       = true;
  static constexpr bool has_quiet_NaN                                      = true;
  static constexpr bool has_signaling_NaN                                  = true;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr float_denorm_style has_denorm = denorm_present;
  _CCCL_DEPRECATED_IN_CXX23 static constexpr bool has_denorm_loss          = false;
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type infinity() noexcept
  {
    return _CCCL_BUILTIN_HUGE_VALL();
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type quiet_NaN() noexcept
  {
    return _CCCL_BUILTIN_NANL();
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type signaling_NaN() noexcept
  {
    return _CCCL_BUILTIN_NANSL();
  }
  [[nodiscard]] _CCCL_TRIVIAL_API static constexpr type denorm_min() noexcept
  {
#  ifdef LDBL_TRUE_MIN
    return LDBL_TRUE_MIN;
#  else // ^^^ LDBL_TRUE_MIN ^^^ // vvv !LDBL_TRUE_MIN vvv
    return __LDBL_DENORM_MIN__;
#  endif // ^^^ !LDBL_TRUE_MIN ^^^
  }

  static constexpr bool is_iec559  = true;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo  = false;

  static constexpr bool traps                    = false;
  static constexpr bool tinyness_before          = false;
  static constexpr float_round_style round_style = round_to_nearest;
#else // ^^^ _CCCL_HAS_LONG_DOUBLE() ^^^ / vvv !_CCCL_HAS_LONG_DOUBLE() vvv
  // Only is_specialized: the primary template's min() and max() return 0, so their use must keep failing to compile.
  static constexpr bool is_specialized = false;
#endif // ^^^ !_CCCL_HAS_LONG_DOUBLE() ^^^
};

template <class _Tp>
class numeric_limits : public __numeric_limits_impl<_Tp>
{};

template <class _Tp>
class numeric_limits<const _Tp> : public numeric_limits<_Tp>
{};

template <class _Tp>
class numeric_limits<volatile _Tp> : public numeric_limits<_Tp>
{};

template <class _Tp>
class numeric_limits<const volatile _Tp> : public numeric_limits<_Tp>
{};

_CCCL_END_NAMESPACE_CUDA_STD

#ifdef _LIBCUDACXX_POP_MACRO_max
#  pragma pop_macro("max")
#  undef _LIBCUDACXX_POP_MACRO_max
#endif // defined(_LIBCUDACXX_POP_MACRO_max)
#ifdef _LIBCUDACXX_POP_MACRO_min
#  pragma pop_macro("min")
#  undef _LIBCUDACXX_POP_MACRO_min
#endif // defined(_LIBCUDACXX_POP_MACRO_min)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___LIMITS_NUMERIC_LIMITS_H
