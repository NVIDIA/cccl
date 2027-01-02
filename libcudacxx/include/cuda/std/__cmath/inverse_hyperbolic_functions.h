// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_INVERSE_HYPERBOLIC_FUNCTIONS_H
#define _CUDA_STD___CMATH_INVERSE_HYPERBOLIC_FUNCTIONS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/device_fp128_functions.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__host_stdlib/math.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_integral.h>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// The host builtins also require the binary128 functions provided by glibc since 2.26.
#if !_CCCL_HAS_FLOAT128()
#  define _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC() 0
#elif _CCCL_DEVICE_COMPILATION()
#  define _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC() 1
#elif !_CCCL_HOSTED() || !defined(__GLIBC_PREREQ)
#  define _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC() 0
#elif !__GLIBC_PREREQ(2, 26)
#  define _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC() 0
#elif _CCCL_COMPILER(GCC)                                                              \
  || (_CCCL_CHECK_BUILTIN(builtin_acoshf128) && _CCCL_CHECK_BUILTIN(builtin_asinhf128) \
      && _CCCL_CHECK_BUILTIN(builtin_atanhf128))
#  define _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC() 1
#else
#  define _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC() 0
#endif // !_CCCL_HAS_FLOAT128()

// acosh

#if _CCCL_CHECK_BUILTIN(builtin_acosh) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_ACOSHF(...) __builtin_acoshf(__VA_ARGS__)
#  define _CCCL_BUILTIN_ACOSH(...)  __builtin_acosh(__VA_ARGS__)
#  define _CCCL_BUILTIN_ACOSHL(...) __builtin_acoshl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_acosh)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_ACOSHF
#  undef _CCCL_BUILTIN_ACOSH
#  undef _CCCL_BUILTIN_ACOSHL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float acosh(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_ACOSHF
  return _CCCL_BUILTIN_ACOSHF(__x);
#else // ^^^ _CCCL_BUILTIN_ACOSHF ^^^ / vvv !_CCCL_BUILTIN_ACOSHF vvv
  return ::acoshf(__x);
#endif // !_CCCL_BUILTIN_ACOSHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float acoshf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_ACOSHF
  return _CCCL_BUILTIN_ACOSHF(__x);
#else // ^^^ _CCCL_BUILTIN_ACOSHF ^^^ / vvv !_CCCL_BUILTIN_ACOSHF vvv
  return ::acoshf(__x);
#endif // !_CCCL_BUILTIN_ACOSHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double acosh(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_ACOSH
  return _CCCL_BUILTIN_ACOSH(__x);
#else // ^^^ _CCCL_BUILTIN_ACOSH ^^^ / vvv !_CCCL_BUILTIN_ACOSH vvv
  return ::acosh(__x);
#endif // !_CCCL_BUILTIN_ACOSH
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double acosh(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ACOSHL
  return _CCCL_BUILTIN_ACOSHL(__x);
#  else // ^^^ _CCCL_BUILTIN_ACOSHL ^^^ / vvv !_CCCL_BUILTIN_ACOSHL vvv
  return ::acoshl(__x);
#  endif // !_CCCL_BUILTIN_ACOSHL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double acoshl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ACOSHL
  return _CCCL_BUILTIN_ACOSHL(__x);
#  else // ^^^ _CCCL_BUILTIN_ACOSHL ^^^ / vvv !_CCCL_BUILTIN_ACOSHL vvv
  return ::acoshl(__x);
#  endif // !_CCCL_BUILTIN_ACOSHL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC()
//! @brief Returns the inverse hyperbolic cosine of @c __x in binary128 precision.
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 acosh(__float128 __x) noexcept
{
#  if _CCCL_CHECK_BUILTIN(builtin_acoshf128) && !_CCCL_DEVICE_COMPILATION()
  return __builtin_acoshf128(__x);
#  else
  _CCCL_IF_ELSE_NVVM_LATEST_TARGET((return ::__nv_fp128_acosh(__x);), (return ::acoshf128(__x);))
#  endif
}
#endif // _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp acosh(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::acoshf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double acosh(_Integer __x) noexcept
{
  return ::cuda::std::acosh((double) __x);
}

// asinh

#if _CCCL_CHECK_BUILTIN(builtin_asinh) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_ASINHF(...) __builtin_asinhf(__VA_ARGS__)
#  define _CCCL_BUILTIN_ASINH(...)  __builtin_asinh(__VA_ARGS__)
#  define _CCCL_BUILTIN_ASINHL(...) __builtin_asinhl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_asin)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_ASINHF
#  undef _CCCL_BUILTIN_ASINH
#  undef _CCCL_BUILTIN_ASINHL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float asinh(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_ASINHF
  return _CCCL_BUILTIN_ASINHF(__x);
#else // ^^^ _CCCL_BUILTIN_ASINHF ^^^ / vvv !_CCCL_BUILTIN_ASINHF vvv
  return ::asinhf(__x);
#endif // !_CCCL_BUILTIN_ASINHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float asinhf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_ASINHF
  return _CCCL_BUILTIN_ASINHF(__x);
#else // ^^^ _CCCL_BUILTIN_ASINHF ^^^ / vvv !_CCCL_BUILTIN_ASINHF vvv
  return ::asinhf(__x);
#endif // !_CCCL_BUILTIN_ASINHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double asinh(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_ASINH
  return _CCCL_BUILTIN_ASINH(__x);
#else // ^^^ _CCCL_BUILTIN_ASINH ^^^ / vvv !_CCCL_BUILTIN_ASINH vvv
  return ::asinh(__x);
#endif // !_CCCL_BUILTIN_ASINH
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double asinh(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ASINHL
  return _CCCL_BUILTIN_ASINHL(__x);
#  else // ^^^ _CCCL_BUILTIN_ASINHL ^^^ / vvv !_CCCL_BUILTIN_ASINHL vvv
  return ::asinhl(__x);
#  endif // !_CCCL_BUILTIN_ASINHL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double asinhl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ASINHL
  return _CCCL_BUILTIN_ASINHL(__x);
#  else // ^^^ _CCCL_BUILTIN_ASINHL ^^^ / vvv !_CCCL_BUILTIN_ASINHL vvv
  return ::asinhl(__x);
#  endif // !_CCCL_BUILTIN_ASINHL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC()
//! @brief Returns the inverse hyperbolic sine of @c __x in binary128 precision.
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 asinh(__float128 __x) noexcept
{
#  if _CCCL_CHECK_BUILTIN(builtin_asinhf128) && !_CCCL_DEVICE_COMPILATION()
  return __builtin_asinhf128(__x);
#  else
  _CCCL_IF_ELSE_NVVM_LATEST_TARGET((return ::__nv_fp128_asinh(__x);), (return ::asinhf128(__x);))
#  endif
}
#endif // _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp asinh(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::asinhf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double asinh(_Integer __x) noexcept
{
  return ::cuda::std::asinh((double) __x);
}

// atanh

#if _CCCL_CHECK_BUILTIN(builtin_atanh) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_ATANHF(...) __builtin_atanhf(__VA_ARGS__)
#  define _CCCL_BUILTIN_ATANH(...)  __builtin_atanh(__VA_ARGS__)
#  define _CCCL_BUILTIN_ATANHL(...) __builtin_atanhl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_atanh)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_ATANHF
#  undef _CCCL_BUILTIN_ATANH
#  undef _CCCL_BUILTIN_ATANHL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float atanh(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_ATANHF
  return _CCCL_BUILTIN_ATANHF(__x);
#else // ^^^ _CCCL_BUILTIN_ATANHF ^^^ / vvv !_CCCL_BUILTIN_ATANHF vvv
  return ::atanhf(__x);
#endif // !_CCCL_BUILTIN_ATANHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float atanhf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_ATANHF
  return _CCCL_BUILTIN_ATANHF(__x);
#else // ^^^ _CCCL_BUILTIN_ATANHF ^^^ / vvv !_CCCL_BUILTIN_ATANHF vvv
  return ::atanhf(__x);
#endif // !_CCCL_BUILTIN_ATANHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double atanh(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_ATANH
  return _CCCL_BUILTIN_ATANH(__x);
#else // ^^^ _CCCL_BUILTIN_ATANH ^^^ / vvv !_CCCL_BUILTIN_ATANH vvv
  return ::atanh(__x);
#endif // !_CCCL_BUILTIN_ATANH
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double atanh(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ATANHL
  return _CCCL_BUILTIN_ATANHL(__x);
#  else // ^^^ _CCCL_BUILTIN_ATANHL ^^^ / vvv !_CCCL_BUILTIN_ATANHL vvv
  return ::atanhl(__x);
#  endif // !_CCCL_BUILTIN_ATANHL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double atanhl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ATANHL
  return _CCCL_BUILTIN_ATANHL(__x);
#  else // ^^^ _CCCL_BUILTIN_ATANHL ^^^ / vvv !_CCCL_BUILTIN_ATANHL vvv
  return ::atanhl(__x);
#  endif // !_CCCL_BUILTIN_ATANHL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC()
//! @brief Returns the inverse hyperbolic tangent of @c __x in binary128 precision.
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 atanh(__float128 __x) noexcept
{
#  if _CCCL_CHECK_BUILTIN(builtin_atanhf128) && !_CCCL_DEVICE_COMPILATION()
  return __builtin_atanhf128(__x);
#  else
  _CCCL_IF_ELSE_NVVM_LATEST_TARGET((return ::__nv_fp128_atanh(__x);), (return ::atanhf128(__x);))
#  endif
}
#endif // _LIBCUDACXX_HAS_FLOAT128_INVERSE_HYPERBOLIC()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp atanh(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::atanhf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double atanh(_Integer __x) noexcept
{
  return ::cuda::std::atanh((double) __x);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_INVERSE_HYPERBOLIC_FUNCTIONS_H
