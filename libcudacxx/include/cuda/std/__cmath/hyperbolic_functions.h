// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_HYPERBOLIC_FUNCTIONS_H
#define _CUDA_STD___CMATH_HYPERBOLIC_FUNCTIONS_H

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

// There is no portable fallback, so the __float128 overloads are declared only where an implementation is available
#if !_CCCL_HAS_FLOAT128()
#  define _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC() 0
#elif _CCCL_DEVICE_COMPILATION()
#  define _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC() 1
// On host, the functions come from glibc 2.26 or newer, also when called through the compiler builtins
#elif !_CCCL_HOSTED() || !defined(__GLIBC_PREREQ)
#  define _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC() 0
#elif !__GLIBC_PREREQ(2, 26)
#  define _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC() 0
// GCC has the builtins only since version 13, before that we call glibc directly
#elif _CCCL_COMPILER(GCC)
#  define _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC() 1
#elif !_CCCL_CHECK_BUILTIN(builtin_coshf128)
#  define _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC() 0
#elif !_CCCL_COMPILER(CLANG, >=, 19)
#  define _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC() 1
// With -fno-math-errno Clang 19 and later can lower the builtins to the long double functions, whose ABI differs,
// unless they target x86-64 GNU/Linux
#elif !_CCCL_HOST_ARCH(X86_64) || !defined(__is_target_environment)
#  define _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC() 0
#else
#  define _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC() __is_target_environment(gnu)
#endif // !_CCCL_HAS_FLOAT128()

// cosh

#if _CCCL_CHECK_BUILTIN(builtin_cosh) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_COSHF(...) __builtin_coshf(__VA_ARGS__)
#  define _CCCL_BUILTIN_COSH(...)  __builtin_cosh(__VA_ARGS__)
#  define _CCCL_BUILTIN_COSHL(...) __builtin_coshl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_cosh)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_COSHF
#  undef _CCCL_BUILTIN_COSH
#  undef _CCCL_BUILTIN_COSHL
#endif // _CCCL_CUDA_COMPILER(CLANG)

#if _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_coshf128)
#  define _CCCL_BUILTIN_COSHF128(...) __builtin_coshf128(__VA_ARGS__)
#endif // _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_coshf128)

// nvcc doesn't implement __builtin_coshf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_COSHF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float cosh(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_COSHF
  return _CCCL_BUILTIN_COSHF(__x);
#else // ^^^ _CCCL_BUILTIN_COSHF ^^^ / vvv !_CCCL_BUILTIN_COSHF vvv
  return ::coshf(__x);
#endif // !_CCCL_BUILTIN_COSHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float coshf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_COSHF
  return _CCCL_BUILTIN_COSHF(__x);
#else // ^^^ _CCCL_BUILTIN_COSHF ^^^ / vvv !_CCCL_BUILTIN_COSHF vvv
  return ::coshf(__x);
#endif // !_CCCL_BUILTIN_COSHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double cosh(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_COSH
  return _CCCL_BUILTIN_COSH(__x);
#else // ^^^ _CCCL_BUILTIN_COSH ^^^ / vvv !_CCCL_BUILTIN_COSH vvv
  return ::cosh(__x);
#endif // !_CCCL_BUILTIN_COSH
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double cosh(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_COSHL
  return _CCCL_BUILTIN_COSHL(__x);
#  else // ^^^ _CCCL_BUILTIN_COSHL ^^^ / vvv !_CCCL_BUILTIN_COSHL vvv
  return ::coshl(__x);
#  endif // !_CCCL_BUILTIN_COSHL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double coshl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_COSHL
  return _CCCL_BUILTIN_COSHL(__x);
#  else // ^^^ _CCCL_BUILTIN_COSHL ^^^ / vvv !_CCCL_BUILTIN_COSHL vvv
  return ::coshl(__x);
#  endif // !_CCCL_BUILTIN_COSHL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
//! @brief Returns the hyperbolic cosine of @c __x in binary128 precision.
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 cosh(__float128 __x) noexcept
{
#  ifdef _CCCL_BUILTIN_COSHF128
  return _CCCL_BUILTIN_COSHF128(__x);
#  else // ^^^ _CCCL_BUILTIN_COSHF128 ^^^ / vvv !_CCCL_BUILTIN_COSHF128 vvv
  _CCCL_IF_ELSE_NVVM_LATEST_TARGET((return ::__nv_fp128_cosh(__x);), (return ::coshf128(__x);))
#  endif // ^^^ !_CCCL_BUILTIN_COSHF128 ^^^
}
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp cosh(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::coshf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double cosh(_Integer __x) noexcept
{
  return ::cuda::std::cosh((double) __x);
}

// sinh

#if _CCCL_CHECK_BUILTIN(builtin_sinh) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_SINHF(...) __builtin_sinhf(__VA_ARGS__)
#  define _CCCL_BUILTIN_SINH(...)  __builtin_sinh(__VA_ARGS__)
#  define _CCCL_BUILTIN_SINHL(...) __builtin_sinhl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_sin)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_SINHF
#  undef _CCCL_BUILTIN_SINH
#  undef _CCCL_BUILTIN_SINHL
#endif // _CCCL_CUDA_COMPILER(CLANG)

#if _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_sinhf128)
#  define _CCCL_BUILTIN_SINHF128(...) __builtin_sinhf128(__VA_ARGS__)
#endif // _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_sinhf128)

// nvcc doesn't implement __builtin_sinhf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_SINHF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float sinh(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_SINHF
  return _CCCL_BUILTIN_SINHF(__x);
#else // ^^^ _CCCL_BUILTIN_SINHF ^^^ / vvv !_CCCL_BUILTIN_SINHF vvv
  return ::sinhf(__x);
#endif // !_CCCL_BUILTIN_SINHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float sinhf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_SINHF
  return _CCCL_BUILTIN_SINHF(__x);
#else // ^^^ _CCCL_BUILTIN_SINHF ^^^ / vvv !_CCCL_BUILTIN_SINHF vvv
  return ::sinhf(__x);
#endif // !_CCCL_BUILTIN_SINHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double sinh(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_SINH
  return _CCCL_BUILTIN_SINH(__x);
#else // ^^^ _CCCL_BUILTIN_SINH ^^^ / vvv !_CCCL_BUILTIN_SINH vvv
  return ::sinh(__x);
#endif // !_CCCL_BUILTIN_SINH
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double sinh(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_SINHL
  return _CCCL_BUILTIN_SINHL(__x);
#  else // ^^^ _CCCL_BUILTIN_SINHL ^^^ / vvv !_CCCL_BUILTIN_SINHL vvv
  return ::sinhl(__x);
#  endif // !_CCCL_BUILTIN_SINHL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double sinhl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_SINHL
  return _CCCL_BUILTIN_SINHL(__x);
#  else // ^^^ _CCCL_BUILTIN_SINHL ^^^ / vvv !_CCCL_BUILTIN_SINHL vvv
  return ::sinhl(__x);
#  endif // !_CCCL_BUILTIN_SINHL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
//! @brief Returns the hyperbolic sine of @c __x in binary128 precision.
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 sinh(__float128 __x) noexcept
{
#  ifdef _CCCL_BUILTIN_SINHF128
  return _CCCL_BUILTIN_SINHF128(__x);
#  else // ^^^ _CCCL_BUILTIN_SINHF128 ^^^ / vvv !_CCCL_BUILTIN_SINHF128 vvv
  _CCCL_IF_ELSE_NVVM_LATEST_TARGET((return ::__nv_fp128_sinh(__x);), (return ::sinhf128(__x);))
#  endif // ^^^ !_CCCL_BUILTIN_SINHF128 ^^^
}
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp sinh(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::sinhf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double sinh(_Integer __x) noexcept
{
  return ::cuda::std::sinh((double) __x);
}

// tanh

#if _CCCL_CHECK_BUILTIN(builtin_tanh) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_TANHF(...) __builtin_tanhf(__VA_ARGS__)
#  define _CCCL_BUILTIN_TANH(...)  __builtin_tanh(__VA_ARGS__)
#  define _CCCL_BUILTIN_TANHL(...) __builtin_tanhl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_tan)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_TANHF
#  undef _CCCL_BUILTIN_TANH
#  undef _CCCL_BUILTIN_TANHL
#endif // _CCCL_CUDA_COMPILER(CLANG)

#if _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_tanhf128)
#  define _CCCL_BUILTIN_TANHF128(...) __builtin_tanhf128(__VA_ARGS__)
#endif // _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_tanhf128)

// nvcc doesn't implement __builtin_tanhf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_TANHF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float tanh(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_TANHF
  return _CCCL_BUILTIN_TANHF(__x);
#else // ^^^ _CCCL_BUILTIN_TANHF ^^^ / vvv !_CCCL_BUILTIN_TANHF vvv
  return ::tanhf(__x);
#endif // !_CCCL_BUILTIN_TANHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float tanhf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_TANHF
  return _CCCL_BUILTIN_TANHF(__x);
#else // ^^^ _CCCL_BUILTIN_TANHF ^^^ / vvv !_CCCL_BUILTIN_TANHF vvv
  return ::tanhf(__x);
#endif // !_CCCL_BUILTIN_TANHF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double tanh(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_TANH
  return _CCCL_BUILTIN_TANH(__x);
#else // ^^^ _CCCL_BUILTIN_TANH ^^^ / vvv !_CCCL_BUILTIN_TANH vvv
  return ::tanh(__x);
#endif // !_CCCL_BUILTIN_TANH
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double tanh(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_TANHL
  return _CCCL_BUILTIN_TANHL(__x);
#  else // ^^^ _CCCL_BUILTIN_TANHL ^^^ / vvv !_CCCL_BUILTIN_TANHL vvv
  return ::tanhl(__x);
#  endif // !_CCCL_BUILTIN_TANHL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double tanhl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_TANHL
  return _CCCL_BUILTIN_TANHL(__x);
#  else // ^^^ _CCCL_BUILTIN_TANHL ^^^ / vvv !_CCCL_BUILTIN_TANHL vvv
  return ::tanhl(__x);
#  endif // !_CCCL_BUILTIN_TANHL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()
//! @brief Returns the hyperbolic tangent of @c __x in binary128 precision.
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 tanh(__float128 __x) noexcept
{
#  ifdef _CCCL_BUILTIN_TANHF128
  return _CCCL_BUILTIN_TANHF128(__x);
#  else // ^^^ _CCCL_BUILTIN_TANHF128 ^^^ / vvv !_CCCL_BUILTIN_TANHF128 vvv
  _CCCL_IF_ELSE_NVVM_LATEST_TARGET((return ::__nv_fp128_tanh(__x);), (return ::tanhf128(__x);))
#  endif // ^^^ !_CCCL_BUILTIN_TANHF128 ^^^
}
#endif // _LIBCUDACXX_HAS_FLOAT128_HYPERBOLIC()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp tanh(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::tanhf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double tanh(_Integer __x) noexcept
{
  return ::cuda::std::tanh((double) __x);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_HYPERBOLIC_FUNCTIONS_H
