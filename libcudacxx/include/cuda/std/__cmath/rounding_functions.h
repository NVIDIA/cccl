// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_ROUNDING_FUNCTIONS_H
#define _CUDA_STD___CMATH_ROUNDING_FUNCTIONS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cmath/copysign.h>
#include <cuda/std/__cmath/signbit.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/device_fp128_functions.h>
#include <cuda/std/__floating_point/fp.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__host_stdlib/fenv.h>
#include <cuda/std/__host_stdlib/math.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/promote.h>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if _CCCL_HAS_FLOAT128()
// Portable truncation of __float128, used when neither a host builtin nor a device intrinsic is available
[[nodiscard]] _CCCL_API inline __float128 __trunc_fp128_impl(__float128 __x) noexcept
{
  using __storage_t          = __fp_storage_of_t<__float128>;
  constexpr int __mant_nbits = __fp_mant_nbits_v<__fp_format_of_v<__float128>>;
  const auto __bits          = ::cuda::std::__fp_get_storage(__x);
  const int __exp            = ::cuda::std::__fp_get_exp(__x);

  if (__exp >= __mant_nbits)
  {
    // already integral, infinity or NaN
    return __x;
  }
  if (__exp < 0)
  {
    // |x| < 1 rounds to a zero of the same sign
    return ::cuda::std::__fp_from_storage<__float128>(
      static_cast<__storage_t>(__bits & __fp_sign_mask_of_v<__float128>));
  }
  const __storage_t __frac_mask = static_cast<__storage_t>(__fp_mant_mask_of_v<__float128> >> __exp);
  return ::cuda::std::__fp_from_storage<__float128>(static_cast<__storage_t>(__bits & ~__frac_mask));
}

// rint of __float128 is shared by llrint, lrint, nearbyint and rint, so it is defined ahead of all of them
// clang < 19 lowers the f128 rounding builtins to the long double calls (e.g. rintl), which is wrong for __float128
#  if _CCCL_CHECK_BUILTIN(builtin_rintf128) && !_CCCL_COMPILER(CLANG, <, 19)
#    define _CCCL_BUILTIN_RINTF128(...) __builtin_rintf128(__VA_ARGS__)
#  endif // _CCCL_CHECK_BUILTIN(builtin_rintf128) && !_CCCL_COMPILER(CLANG, <, 19)

// nvcc doesn't implement __builtin_rintf128 on device
#  if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#    undef _CCCL_BUILTIN_RINTF128
#  endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

[[nodiscard]] _CCCL_API inline __float128 __rint_fp128(__float128 __x) noexcept
{
#  ifdef _CCCL_BUILTIN_RINTF128
  return _CCCL_BUILTIN_RINTF128(__x);
#  else // ^^^ _CCCL_BUILTIN_RINTF128 ^^^ / vvv !_CCCL_BUILTIN_RINTF128 vvv
  NV_IF_TARGET(NV_PROVIDES_SM_100, (return ::__nv_fp128_rint(__x);))
  constexpr int __mant_nbits = __fp_mant_nbits_v<__fp_format_of_v<__float128>>;

  if (::cuda::std::__fp_get_exp(__x) >= __mant_nbits)
  {
    // already integral, infinity or NaN
    return __x;
  }
  // The ulp of 2^112 is 1, so adding it rounds |x| to an integer in the current rounding mode (raising FE_INEXACT
  // when needed) and subtracting it again is exact
  constexpr __float128 __two_112 = __float128(1ull << 56) * __float128(1ull << 56);
  const __float128 __r = ::cuda::std::signbit(__x) ? (__x - __two_112) + __two_112 : (__x + __two_112) - __two_112;
  // a zero result keeps the sign of the argument
  return ::cuda::std::copysign(__r, __x);
#  endif // ^^^ !_CCCL_BUILTIN_RINTF128 ^^^
}

template <class _Integer>
[[nodiscard]] _CCCL_API _Integer __lrint_fp128(__float128 __x) noexcept
{
  const __float128 __r = ::cuda::std::__rint_fp128(__x);
  // -min() is a power of two, so the bounds are exact
  constexpr __float128 __bound = -static_cast<__float128>((numeric_limits<_Integer>::min)());
  if (__r >= -__bound && __r < __bound)
  {
    return static_cast<_Integer>(__r);
  }
  // The result is unspecified for NaN and out of range values. Avoid the undefined conversion and return min(), as
  // the x86 conversion instructions do
  return (numeric_limits<_Integer>::min)();
}

// llround and lround are defined before round
[[nodiscard]] _CCCL_API inline __float128 round(__float128 __x) noexcept;

template <class _Integer>
[[nodiscard]] _CCCL_API _Integer __lround_fp128(__float128 __x) noexcept
{
  const __float128 __r = ::cuda::std::round(__x);
  // -min() is a power of two, so the bounds are exact
  constexpr __float128 __bound = -static_cast<__float128>((numeric_limits<_Integer>::min)());
  if (__r >= -__bound && __r < __bound)
  {
    return static_cast<_Integer>(__r);
  }
  // The result is unspecified for NaN and out of range values, and converting them is undefined, so return min() like
  // the x86 conversion instructions do
  return (numeric_limits<_Integer>::min)();
}
#endif // _CCCL_HAS_FLOAT128()

// ceil

#if _CCCL_CHECK_BUILTIN(builtin_ceil) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_CEILF(...) __builtin_ceilf(__VA_ARGS__)
#  define _CCCL_BUILTIN_CEIL(...)  __builtin_ceil(__VA_ARGS__)
#  define _CCCL_BUILTIN_CEILL(...) __builtin_ceill(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_ceil)

#if _CCCL_HAS_FLOAT128()
// Unlike __builtin_fabsf128, older gcc (e.g. gcc-7) lacks the f128 rounding builtins, so rely on __has_builtin only
#  if _CCCL_CHECK_BUILTIN(builtin_ceilf128) && !_CCCL_COMPILER(CLANG, <, 19)
#    define _CCCL_BUILTIN_CEILF128(...) __builtin_ceilf128(__VA_ARGS__)
#  endif // _CCCL_CHECK_BUILTIN(builtin_ceilf128) && !_CCCL_COMPILER(CLANG, <, 19)
#endif // _CCCL_HAS_FLOAT128()

// nvcc doesn't implement __builtin_ceilf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_CEILF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

[[nodiscard]] _CCCL_API inline float ceil(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_CEILF
  return _CCCL_BUILTIN_CEILF(__x);
#else // ^^^ _CCCL_BUILTIN_CEILF ^^^ // vvv !_CCCL_BUILTIN_CEILF vvv
  return ::ceilf(__x);
#endif // !_CCCL_BUILTIN_CEILF
}

[[nodiscard]] _CCCL_API inline float ceilf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_CEILF
  return _CCCL_BUILTIN_CEILF(__x);
#else // ^^^ _CCCL_BUILTIN_CEILF ^^^ // vvv !_CCCL_BUILTIN_CEILF vvv
  return ::ceilf(__x);
#endif // !_CCCL_BUILTIN_CEILF
}

[[nodiscard]] _CCCL_API inline double ceil(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_CEIL
  return _CCCL_BUILTIN_CEIL(__x);
#else // ^^^ _CCCL_BUILTIN_CEIL ^^^ // vvv !_CCCL_BUILTIN_CEIL vvv
  return ::ceil(__x);
#endif // !_CCCL_BUILTIN_CEIL
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double ceil(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_CEILL
  return _CCCL_BUILTIN_CEILL(__x);
#  else // ^^^ _CCCL_BUILTIN_CEILL ^^^ // vvv !_CCCL_BUILTIN_CEILL vvv
  return ::ceill(__x);
#  endif // !_CCCL_BUILTIN_CEILL
}
[[nodiscard]] _CCCL_API inline long double ceill(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_CEILL
  return _CCCL_BUILTIN_CEILL(__x);
#  else // ^^^ _CCCL_BUILTIN_CEILL ^^^ // vvv !_CCCL_BUILTIN_CEILL vvv
  return ::ceill(__x);
#  endif // !_CCCL_BUILTIN_CEILL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

// The functions of <cuda_fp16.h> and <cuda_bf16.h> are called unqualified, which defers their lookup until the user
// has included those headers. See <cuda/std/__floating_point/nvfp16.h>.
#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp ceil(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hceil(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::ceil(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline __float128 ceil(__float128 __x) noexcept
{
#  ifdef _CCCL_BUILTIN_CEILF128
  return _CCCL_BUILTIN_CEILF128(__x);
#  else // ^^^ _CCCL_BUILTIN_CEILF128 ^^^ / vvv !_CCCL_BUILTIN_CEILF128 vvv
  NV_IF_TARGET(NV_PROVIDES_SM_100, (return ::__nv_fp128_ceil(__x);))
  const __float128 __t = ::cuda::std::__trunc_fp128_impl(__x);
  return (__t < __x) ? __t + 1 : __t;
#  endif // ^^^ !_CCCL_BUILTIN_CEILF128 ^^^
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double ceil(_Integer __x) noexcept
{
  return ::cuda::std::ceil((double) __x);
}

// floor

#if _CCCL_CHECK_BUILTIN(builtin_floor) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_FLOORF(...) __builtin_floorf(__VA_ARGS__)
#  define _CCCL_BUILTIN_FLOOR(...)  __builtin_floor(__VA_ARGS__)
#  define _CCCL_BUILTIN_FLOORL(...) __builtin_floorl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_floor)

#if _CCCL_HAS_FLOAT128()
#  if _CCCL_CHECK_BUILTIN(builtin_floorf128) && !_CCCL_COMPILER(CLANG, <, 19)
#    define _CCCL_BUILTIN_FLOORF128(...) __builtin_floorf128(__VA_ARGS__)
#  endif // _CCCL_CHECK_BUILTIN(builtin_floorf128) && !_CCCL_COMPILER(CLANG, <, 19)
#endif // _CCCL_HAS_FLOAT128()

// nvcc doesn't implement __builtin_floorf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_FLOORF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

[[nodiscard]] _CCCL_API inline float floor(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_FLOORF
  return _CCCL_BUILTIN_FLOORF(__x);
#else // ^^^ _CCCL_BUILTIN_FLOORF ^^^ // vvv !_CCCL_BUILTIN_FLOORF vvv
  return ::floorf(__x);
#endif // !_CCCL_BUILTIN_FLOORF
}

[[nodiscard]] _CCCL_API inline float floorf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_FLOORF
  return _CCCL_BUILTIN_FLOORF(__x);
#else // ^^^ _CCCL_BUILTIN_FLOORF ^^^ // vvv !_CCCL_BUILTIN_FLOORF vvv
  return ::floorf(__x);
#endif // !_CCCL_BUILTIN_FLOORF
}

[[nodiscard]] _CCCL_API inline double floor(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_FLOOR
  return _CCCL_BUILTIN_FLOOR(__x);
#else // ^^^ _CCCL_BUILTIN_FLOOR ^^^ // vvv !_CCCL_BUILTIN_FLOOR vvv
  return ::floor(__x);
#endif // !_CCCL_BUILTIN_FLOOR
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double floor(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_FLOORL
  return _CCCL_BUILTIN_FLOORL(__x);
#  else // ^^^ _CCCL_BUILTIN_FLOORL ^^^ // vvv !_CCCL_BUILTIN_FLOORL vvv
  return ::floorl(__x);
#  endif // !_CCCL_BUILTIN_FLOORL
}

[[nodiscard]] _CCCL_API inline long double floorl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_FLOORL
  return _CCCL_BUILTIN_FLOORL(__x);
#  else // ^^^ _CCCL_BUILTIN_FLOORL ^^^ // vvv !_CCCL_BUILTIN_FLOORL vvv
  return ::floorl(__x);
#  endif // !_CCCL_BUILTIN_FLOORL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp floor(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hfloor(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::floor(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline __float128 floor(__float128 __x) noexcept
{
#  ifdef _CCCL_BUILTIN_FLOORF128
  return _CCCL_BUILTIN_FLOORF128(__x);
#  else // ^^^ _CCCL_BUILTIN_FLOORF128 ^^^ / vvv !_CCCL_BUILTIN_FLOORF128 vvv
  NV_IF_TARGET(NV_PROVIDES_SM_100, (return ::__nv_fp128_floor(__x);))
  const __float128 __t = ::cuda::std::__trunc_fp128_impl(__x);
  return (__t > __x) ? __t - 1 : __t;
#  endif // ^^^ !_CCCL_BUILTIN_FLOORF128 ^^^
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double floor(_Integer __x) noexcept
{
  return ::cuda::std::floor((double) __x);
}

// llrint

#if _CCCL_CHECK_BUILTIN(builtin_llrint) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_LLRINTF(...) __builtin_llrintf(__VA_ARGS__)
#  define _CCCL_BUILTIN_LLRINT(...)  __builtin_llrint(__VA_ARGS__)
#  define _CCCL_BUILTIN_LLRINTL(...) __builtin_llrintl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_llrint)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "llrint"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_LLRINTF
#  undef _CCCL_BUILTIN_LLRINT
#  undef _CCCL_BUILTIN_LLRINTL
#endif // _CCCL_CUDA_COMPILER(CLANG)

_CCCL_API inline long long llrint(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LLRINTF
  return _CCCL_BUILTIN_LLRINTF(__x);
#else // ^^^ _CCCL_BUILTIN_LLRINTF ^^^ // vvv !_CCCL_BUILTIN_LLRINTF vvv
  return ::llrintf(__x);
#endif // !_CCCL_BUILTIN_LLRINTF
}

_CCCL_API inline long long llrintf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LLRINTF
  return _CCCL_BUILTIN_LLRINTF(__x);
#else // ^^^ _CCCL_BUILTIN_LLRINTF ^^^ // vvv !_CCCL_BUILTIN_LLRINTF vvv
  return ::llrintf(__x);
#endif // !_CCCL_BUILTIN_LLRINTF
}

_CCCL_API inline long long llrint(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_LLRINT
  return _CCCL_BUILTIN_LLRINT(__x);
#else // ^^^ _CCCL_BUILTIN_LLRINT ^^^ // vvv !_CCCL_BUILTIN_LLRINT vvv
  return ::llrint(__x);
#endif // !_CCCL_BUILTIN_LLRINT
}

#if _CCCL_HAS_LONG_DOUBLE()
_CCCL_API inline long long llrint(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LLRINTL
  return _CCCL_BUILTIN_LLRINTL(__x);
#  else // ^^^ _CCCL_BUILTIN_LLRINTL ^^^ // vvv !_CCCL_BUILTIN_LLRINTL vvv
  return ::llrintl(__x);
#  endif // !_CCCL_BUILTIN_LLRINTL
}

_CCCL_API inline long long llrintl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LLRINTL
  return _CCCL_BUILTIN_LLRINTL(__x);
#  else // ^^^ _CCCL_BUILTIN_LLRINTL ^^^ // vvv !_CCCL_BUILTIN_LLRINTL vvv
  return ::llrintl(__x);
#  endif // !_CCCL_BUILTIN_LLRINTL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API long long llrint(_Tp __x) noexcept
{
  return ::cuda::std::llrintf(::cuda::std::__nvfp16_to_float(__x));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline long long llrint(__float128 __x) noexcept
{
  return ::cuda::std::__lrint_fp128<long long>(__x);
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
_CCCL_API inline long long llrint(_Integer __x) noexcept
{
  return ::cuda::std::llrint((double) __x);
}

// llround

#if _CCCL_CHECK_BUILTIN(builtin_llround) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_LLROUNDF(...) __builtin_llroundf(__VA_ARGS__)
#  define _CCCL_BUILTIN_LLROUND(...)  __builtin_llround(__VA_ARGS__)
#  define _CCCL_BUILTIN_LLROUNDL(...) __builtin_llroundl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_llround)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "llround"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_LLROUNDF
#  undef _CCCL_BUILTIN_LLROUND
#  undef _CCCL_BUILTIN_LLROUNDL
#endif // _CCCL_CUDA_COMPILER(CLANG)

_CCCL_API inline long long llround(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LLROUNDF
  return _CCCL_BUILTIN_LLROUNDF(__x);
#else // ^^^ _CCCL_BUILTIN_LLROUNDF ^^^ // vvv !_CCCL_BUILTIN_LLROUNDF vvv
  return ::llroundf(__x);
#endif // !_CCCL_BUILTIN_LLROUNDF
}

_CCCL_API inline long long llroundf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LLROUNDF
  return _CCCL_BUILTIN_LLROUNDF(__x);
#else // ^^^ _CCCL_BUILTIN_LLROUNDF ^^^ // vvv !_CCCL_BUILTIN_LLROUNDF vvv
  return ::llroundf(__x);
#endif // !_CCCL_BUILTIN_LLROUNDF
}

_CCCL_API inline long long llround(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_LLROUND
  return _CCCL_BUILTIN_LLROUND(__x);
#else // ^^^ _CCCL_BUILTIN_LLROUND ^^^ // vvv !_CCCL_BUILTIN_LLROUND vvv
  return ::llround(__x);
#endif // !_CCCL_BUILTIN_LLROUND
}

#if _CCCL_HAS_LONG_DOUBLE()
_CCCL_API inline long long llround(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LLROUNDL
  return _CCCL_BUILTIN_LLROUNDL(__x);
#  else // ^^^ _CCCL_BUILTIN_LLROUNDL ^^^ // vvv !_CCCL_BUILTIN_LLROUNDL vvv
  return ::llroundl(__x);
#  endif // !_CCCL_BUILTIN_LLROUNDL
}

_CCCL_API inline long long llroundl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LLROUNDL
  return _CCCL_BUILTIN_LLROUNDL(__x);
#  else // ^^^ _CCCL_BUILTIN_LLROUNDL ^^^ // vvv !_CCCL_BUILTIN_LLROUNDL vvv
  return ::llroundl(__x);
#  endif // !_CCCL_BUILTIN_LLROUNDL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API long long llround(_Tp __x) noexcept
{
  return ::cuda::std::llroundf(::cuda::std::__nvfp16_to_float(__x));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline long long llround(__float128 __x) noexcept
{
  return ::cuda::std::__lround_fp128<long long>(__x);
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
_CCCL_API inline long long llround(_Integer __x) noexcept
{
  return ::cuda::std::llround((double) __x);
}

// lrint

#if _CCCL_CHECK_BUILTIN(builtin_lrint) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_LRINTF(...) __builtin_lrintf(__VA_ARGS__)
#  define _CCCL_BUILTIN_LRINT(...)  __builtin_lrint(__VA_ARGS__)
#  define _CCCL_BUILTIN_LRINTL(...) __builtin_lrintl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_lrint)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "lrint"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_LRINTF
#  undef _CCCL_BUILTIN_LRINT
#  undef _CCCL_BUILTIN_LRINTL
#endif // _CCCL_CUDA_COMPILER(CLANG)

_CCCL_API inline long lrint(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LRINTF
  return _CCCL_BUILTIN_LRINTF(__x);
#else // ^^^ _CCCL_BUILTIN_LRINTF ^^^ // vvv !_CCCL_BUILTIN_LRINTF vvv
  return ::lrintf(__x);
#endif // !_CCCL_BUILTIN_LRINTF
}

_CCCL_API inline long lrintf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LRINTF
  return _CCCL_BUILTIN_LRINTF(__x);
#else // ^^^ _CCCL_BUILTIN_LRINTF ^^^ // vvv !_CCCL_BUILTIN_LRINTF vvv
  return ::lrintf(__x);
#endif // !_CCCL_BUILTIN_LRINTF
}

_CCCL_API inline long lrint(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_LRINT
  return _CCCL_BUILTIN_LRINT(__x);
#else // ^^^ _CCCL_BUILTIN_LRINT ^^^ // vvv !_CCCL_BUILTIN_LRINT vvv
  return ::lrint(__x);
#endif // !_CCCL_BUILTIN_LRINT
}

#if _CCCL_HAS_LONG_DOUBLE()
_CCCL_API inline long lrint(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LRINTL
  return _CCCL_BUILTIN_LRINTL(__x);
#  else // ^^^ _CCCL_BUILTIN_LRINTL ^^^ // vvv !_CCCL_BUILTIN_LRINTL vvv
  return ::lrintl(__x);
#  endif // !_CCCL_BUILTIN_LRINTL
}

_CCCL_API inline long lrintl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LRINTL
  return _CCCL_BUILTIN_LRINTL(__x);
#  else // ^^^ _CCCL_BUILTIN_LRINTL ^^^ // vvv !_CCCL_BUILTIN_LRINTL vvv
  return ::lrintl(__x);
#  endif // !_CCCL_BUILTIN_LRINTL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API long lrint(_Tp __x) noexcept
{
  return ::cuda::std::lrintf(::cuda::std::__nvfp16_to_float(__x));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline long lrint(__float128 __x) noexcept
{
  return ::cuda::std::__lrint_fp128<long>(__x);
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
_CCCL_API inline long lrint(_Integer __x) noexcept
{
  return ::cuda::std::lrint((double) __x);
}

// lround

#if _CCCL_CHECK_BUILTIN(builtin_lround) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_LROUNDF(...) __builtin_lroundf(__VA_ARGS__)
#  define _CCCL_BUILTIN_LROUND(...)  __builtin_lround(__VA_ARGS__)
#  define _CCCL_BUILTIN_LROUNDL(...) __builtin_lroundl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_lround)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "lround"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_LROUNDF
#  undef _CCCL_BUILTIN_LROUND
#  undef _CCCL_BUILTIN_LROUNDL
#endif // _CCCL_CUDA_COMPILER(CLANG)

_CCCL_API inline long lround(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LROUNDF
  return _CCCL_BUILTIN_LROUNDF(__x);
#else // ^^^ _CCCL_BUILTIN_LROUNDF ^^^ // vvv !_CCCL_BUILTIN_LROUNDF vvv
  return ::lroundf(__x);
#endif // !_CCCL_BUILTIN_LROUNDF
}

_CCCL_API inline long lroundf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_LROUNDF
  return _CCCL_BUILTIN_LROUNDF(__x);
#else // ^^^ _CCCL_BUILTIN_LROUNDF ^^^ // vvv !_CCCL_BUILTIN_LROUNDF vvv
  return ::lroundf(__x);
#endif // !_CCCL_BUILTIN_LROUNDF
}

_CCCL_API inline long lround(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_LROUND
  return _CCCL_BUILTIN_LROUND(__x);
#else // ^^^ _CCCL_BUILTIN_LROUND ^^^ // vvv !_CCCL_BUILTIN_LROUND vvv
  return ::lround(__x);
#endif // !_CCCL_BUILTIN_LROUND
}

#if _CCCL_HAS_LONG_DOUBLE()
_CCCL_API inline long lround(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LROUNDL
  return _CCCL_BUILTIN_LROUNDL(__x);
#  else // ^^^ _CCCL_BUILTIN_LROUNDL ^^^ // vvv !_CCCL_BUILTIN_LROUNDL vvv
  return ::lroundl(__x);
#  endif // !_CCCL_BUILTIN_LROUNDL
}

_CCCL_API inline long lroundl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_LROUNDL
  return _CCCL_BUILTIN_LROUNDL(__x);
#  else // ^^^ _CCCL_BUILTIN_LROUNDL ^^^ // vvv !_CCCL_BUILTIN_LROUNDL vvv
  return ::lroundl(__x);
#  endif // !_CCCL_BUILTIN_LROUNDL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API long lround(_Tp __x) noexcept
{
  return ::cuda::std::lroundf(::cuda::std::__nvfp16_to_float(__x));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline long lround(__float128 __x) noexcept
{
  return ::cuda::std::__lround_fp128<long>(__x);
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
_CCCL_API inline long lround(_Integer __x) noexcept
{
  return ::cuda::std::lround((double) __x);
}

// nearbyint

#if _CCCL_CHECK_BUILTIN(builtin_nearbyint) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_NEARBYINTF(...) __builtin_nearbyintf(__VA_ARGS__)
#  define _CCCL_BUILTIN_NEARBYINT(...)  __builtin_nearbyint(__VA_ARGS__)
#  define _CCCL_BUILTIN_NEARBYINTL(...) __builtin_nearbyintl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_nearbyint)

#if _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_nearbyintf128) && !_CCCL_COMPILER(CLANG, <, 19)
#  define _CCCL_BUILTIN_NEARBYINTF128(...) __builtin_nearbyintf128(__VA_ARGS__)
#endif // _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_nearbyintf128) && !_CCCL_COMPILER(CLANG, <, 19)

// nvcc doesn't implement __builtin_nearbyintf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_NEARBYINTF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

[[nodiscard]] _CCCL_API inline float nearbyint(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_NEARBYINTF
  return _CCCL_BUILTIN_NEARBYINTF(__x);
#else // ^^^ _CCCL_BUILTIN_NEARBYINTF ^^^ // vvv !_CCCL_BUILTIN_NEARBYINTF vvv
  return ::nearbyintf(__x);
#endif // !_CCCL_BUILTIN_NEARBYINTF
}

[[nodiscard]] _CCCL_API inline float nearbyintf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_NEARBYINTF
  return _CCCL_BUILTIN_NEARBYINTF(__x);
#else // ^^^ _CCCL_BUILTIN_NEARBYINTF ^^^ // vvv !_CCCL_BUILTIN_NEARBYINTF vvv
  return ::nearbyintf(__x);
#endif // !_CCCL_BUILTIN_NEARBYINTF
}

[[nodiscard]] _CCCL_API inline double nearbyint(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_NEARBYINT
  return _CCCL_BUILTIN_NEARBYINT(__x);
#else // ^^^ _CCCL_BUILTIN_NEARBYINT ^^^ // vvv !_CCCL_BUILTIN_NEARBYINT vvv
  return ::nearbyint(__x);
#endif // !_CCCL_BUILTIN_NEARBYINT
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double nearbyint(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_NEARBYINTL
  return _CCCL_BUILTIN_NEARBYINTL(__x);
#  else // ^^^ _CCCL_BUILTIN_NEARBYINTL ^^^ // vvv !_CCCL_BUILTIN_NEARBYINTL vvv
  return ::nearbyintl(__x);
#  endif // !_CCCL_BUILTIN_NEARBYINTL
}

[[nodiscard]] _CCCL_API inline long double nearbyintl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_NEARBYINTL
  return _CCCL_BUILTIN_NEARBYINTL(__x);
#  else // ^^^ _CCCL_BUILTIN_NEARBYINTL ^^^ // vvv !_CCCL_BUILTIN_NEARBYINTL vvv
  return ::nearbyintl(__x);
#  endif // !_CCCL_BUILTIN_NEARBYINTL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp nearbyint(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::nearbyintf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline __float128 nearbyint(__float128 __x) noexcept
{
#  ifdef _CCCL_BUILTIN_NEARBYINTF128
  return _CCCL_BUILTIN_NEARBYINTF128(__x);
#  elif _CCCL_HOSTED() // ^^^ _CCCL_BUILTIN_NEARBYINTF128 ^^^ / vvv _CCCL_HOSTED() vvv
  // Only differs from rint in not raising FE_INEXACT, which only matters on the host as the device has no floating
  // point exceptions. feholdexcept masks the traps while rounding and fesetenv discards the raised flags, which can
  // only be FE_INEXACT as rint returns NaN and infinity before any arithmetic. The volatile keeps the rounding between
  // the two calls. There is no way to recover if fesetenv fails, so its result is ignored
  NV_IF_ELSE_TARGET(NV_IS_HOST,
                    ({
                      ::fenv_t __env;
                      if (::feholdexcept(&__env) != 0)
                      {
                        // The environment may not have been saved, so it can not be restored and FE_INEXACT may be
                        // raised
                        return ::cuda::std::__rint_fp128(__x);
                      }
                      volatile __float128 __result = __x;
                      __result                     = ::cuda::std::__rint_fp128(__result);
                      ::fesetenv(&__env);
                      return __result;
                    }),
                    (return ::cuda::std::__rint_fp128(__x);))
#  else // ^^^ _CCCL_HOSTED() ^^^ / vvv !_CCCL_HOSTED() vvv
  // Without <fenv.h> the environment can not be saved, so freestanding hosts may raise FE_INEXACT here
  return ::cuda::std::__rint_fp128(__x);
#  endif // ^^^ !_CCCL_HOSTED() ^^^
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double nearbyint(_Integer __x) noexcept
{
  return ::cuda::std::nearbyint((double) __x);
}

// nextafter

#if _CCCL_CHECK_BUILTIN(builtin_nextafter) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_NEXTAFTERF(...) __builtin_nextafterf(__VA_ARGS__)
#  define _CCCL_BUILTIN_NEXTAFTER(...)  __builtin_nextafter(__VA_ARGS__)
#  define _CCCL_BUILTIN_NEXTAFTERL(...) __builtin_nextafterl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_nextafter)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "nextafter"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_NEXTAFTERF
#  undef _CCCL_BUILTIN_NEXTAFTER
#  undef _CCCL_BUILTIN_NEXTAFTERL
#endif // _CCCL_CUDA_COMPILER(CLANG)

_CCCL_API inline float nextafter(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_NEXTAFTERF
  return _CCCL_BUILTIN_NEXTAFTERF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_NEXTAFTERF ^^^ // vvv !_CCCL_BUILTIN_NEXTAFTERF vvv
  return ::nextafterf(__x, __y);
#endif // !_CCCL_BUILTIN_NEXTAFTERF
}

_CCCL_API inline float nextafterf(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_NEXTAFTERF
  return _CCCL_BUILTIN_NEXTAFTERF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_NEXTAFTERF ^^^ // vvv !_CCCL_BUILTIN_NEXTAFTERF vvv
  return ::nextafterf(__x, __y);
#endif // !_CCCL_BUILTIN_NEXTAFTERF
}

_CCCL_API inline double nextafter(double __x, double __y) noexcept
{
#ifdef _CCCL_BUILTIN_NEXTAFTER
  return _CCCL_BUILTIN_NEXTAFTER(__x, __y);
#else // ^^^ _CCCL_BUILTIN_NEXTAFTER ^^^ // vvv !_CCCL_BUILTIN_NEXTAFTER vvv
  return ::nextafter(__x, __y);
#endif // !_CCCL_BUILTIN_NEXTAFTER
}

#if _CCCL_HAS_LONG_DOUBLE()
_CCCL_API inline long double nextafter(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_NEXTAFTERL
  return _CCCL_BUILTIN_NEXTAFTERL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_NEXTAFTERL ^^^ // vvv !_CCCL_BUILTIN_NEXTAFTERL vvv
  return ::nextafterl(__x, __y);
#  endif // !_CCCL_BUILTIN_NEXTAFTERL
}

_CCCL_API inline long double nextafterl(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_NEXTAFTERL
  return _CCCL_BUILTIN_NEXTAFTERL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_NEXTAFTERL ^^^ // vvv !_CCCL_BUILTIN_NEXTAFTERL vvv
  return ::nextafterl(__x, __y);
#  endif // !_CCCL_BUILTIN_NEXTAFTERL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp nextafter(_Tp __x, _Tp __y) noexcept
{
  // Stepping in float and rounding back would return __x, so step on the 16-bit encoding
  using __storage_t _CCCL_NODEBUG = __fp_storage_of_t<_Tp>;
  constexpr __storage_t __sign    = __fp_sign_mask_of_v<_Tp>;
  constexpr __storage_t __exp     = __fp_exp_mask_of_v<_Tp>;
  constexpr __storage_t __quiet   = static_cast<__storage_t>((__exp & -__exp) >> 1);

  const __storage_t __x_bits = ::cuda::std::__fp_get_storage(__x);
  const __storage_t __y_bits = ::cuda::std::__fp_get_storage(__y);
  const __storage_t __x_abs  = static_cast<__storage_t>(__x_bits & ~__sign);
  const __storage_t __y_abs  = static_cast<__storage_t>(__y_bits & ~__sign);

  // A zero steps from the smallest subnormal with the sign of y, which is what stepping away from a zero with the sign
  // of y gives. If x is then equal to y, they are equal or both zero, and y is returned, which gives nextafter(0, -0)
  // the sign of y. Otherwise, moving away from zero increments the encoding, which carries from max into infinity, and
  // moving towards zero decrements it
  const __storage_t __x_eff = __x_abs == 0 ? static_cast<__storage_t>(__y_bits & __sign) : __x_bits;
  const bool __away         = ((__x_eff ^ __y_bits) & __sign) == 0 && __y_abs > __x_abs;
  const int __step          = static_cast<int>(__away) - static_cast<int>(!__away && __x_eff != __y_bits);

  // A sign-masked encoding greater than infinity represents a NaN. The result is that NaN made quiet
  const __storage_t __nan = static_cast<__storage_t>((__x_abs > __exp ? __x_bits : __y_bits) | __quiet);
  return ::cuda::std::__fp_from_storage<_Tp>(
    __x_abs > __exp || __y_abs > __exp ? __nan : static_cast<__storage_t>(__x_eff + __step));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
#  if _CCCL_CHECK_BUILTIN(builtin_nextafterf128)
#    define _CCCL_BUILTIN_NEXTAFTERF128(...) __builtin_nextafterf128(__VA_ARGS__)
#  endif // _CCCL_CHECK_BUILTIN(builtin_nextafterf128)

// clang-cuda can not call into the host math library on device
#  if _CCCL_CUDA_COMPILER(CLANG)
#    undef _CCCL_BUILTIN_NEXTAFTERF128
#  endif // _CCCL_CUDA_COMPILER(CLANG)

// nvcc doesn't implement __builtin_nextafterf128 on device
#  if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#    undef _CCCL_BUILTIN_NEXTAFTERF128
#  endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

// Portable nextafter of __float128, used on device, where there is no intrinsic, and on hosts without the builtin
[[nodiscard]] _CCCL_API inline __float128 __nextafter_fp128_impl(__float128 __x, __float128 __y) noexcept
{
  using __storage_t _CCCL_NODEBUG = __fp_storage_of_t<__float128>;
  constexpr __storage_t __sign    = __fp_sign_mask_of_v<__float128>;
  constexpr __storage_t __exp     = __fp_exp_mask_of_v<__float128>;

  // A sign-masked encoding greater than infinity represents a NaN.
  const __storage_t __x_abs = ::cuda::std::__fp_get_storage(__x) & ~__sign;
  const __storage_t __y_abs = ::cuda::std::__fp_get_storage(__y) & ~__sign;
  if (__x_abs > __exp || __y_abs > __exp)
  {
    // returns a NaN, and raises FE_INVALID for a signaling one
    return __x + __y;
  }
  if (__x == __y)
  {
    // returning y gives nextafter(0, -0) the sign of y
    return __y;
  }

  __storage_t __bits = ::cuda::std::__fp_get_storage(__x);
  if (__x == __float128(0))
  {
    // the smallest subnormal with the sign of y
    __bits = (::cuda::std::__fp_get_storage(__y) & __sign) | 1;
  }
  else if ((__x < __y) == (__x > __float128(0)))
  {
    // moving away from zero increments the magnitude, which carries into the exponent and steps max to infinity
    ++__bits;
  }
  else
  {
    // moving towards zero decrements the magnitude
    --__bits;
  }
  return ::cuda::std::__fp_from_storage<__float128>(__bits);
}

// A template, so that only __float128 arguments match it exactly. A plain overload would also be reachable through
// implicit conversions and make calls like nextafter(__half, __nv_bfloat16) ambiguous
template <class _Tp, enable_if_t<is_same_v<_Tp, __float128>, int> = 0>
[[nodiscard]] _CCCL_API __float128 nextafter(_Tp __x, _Tp __y) noexcept
{
#  ifdef _CCCL_BUILTIN_NEXTAFTERF128
  return _CCCL_BUILTIN_NEXTAFTERF128(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_NEXTAFTERF128 ^^^ / vvv !_CCCL_BUILTIN_NEXTAFTERF128 vvv
  return ::cuda::std::__nextafter_fp128_impl(__x, __y);
#  endif // ^^^ !_CCCL_BUILTIN_NEXTAFTERF128 ^^^
}
#endif // _CCCL_HAS_FLOAT128()

// Admitting __float128 promotes mixed calls like nextafter(__float128, double) to __float128, rather than converting
// the __float128 argument to double. Other extended floating point types are left out, so their mixed calls resolve
// as before
template <class _Tp>
inline constexpr bool __is_nextafter_promotable_v =
  is_arithmetic_v<_Tp>
#if _CCCL_HAS_FLOAT128()
  || is_same_v<_Tp, __float128>
#endif // _CCCL_HAS_FLOAT128()
  ;

template <class _A1, class _A2, enable_if_t<__is_nextafter_promotable_v<_A1> && __is_nextafter_promotable_v<_A2>, int> = 0>
_CCCL_API inline __promote_t<_A1, _A2> nextafter(_A1 __x, _A2 __y) noexcept
{
  using __result_type = __promote_t<_A1, _A2>;
  static_assert(!(is_same_v<_A1, __result_type> && is_same_v<_A2, __result_type>) );
  return ::cuda::std::nextafter(static_cast<__result_type>(__x), static_cast<__result_type>(__y));
}

// nexttoward

#if _CCCL_CHECK_BUILTIN(builtin_nexttoward) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_NEXTTOWARDF(...) __builtin_nexttowardf(__VA_ARGS__)
#  define _CCCL_BUILTIN_NEXTTOWARD(...)  __builtin_nexttoward(__VA_ARGS__)
#  define _CCCL_BUILTIN_NEXTTOWARDL(...) __builtin_nexttowardl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_nexttoward)

#if _CCCL_HAS_LONG_DOUBLE()
_CCCL_API inline float nexttoward(float __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_NEXTTOWARDF
  return _CCCL_BUILTIN_NEXTTOWARDF(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_NEXTTOWARDF ^^^ // vvv !_CCCL_BUILTIN_NEXTTOWARDF vvv
  return ::nexttowardf(__x, __y);
#  endif // !_CCCL_BUILTIN_NEXTTOWARDF
}

_CCCL_API inline float nexttowardf(float __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_NEXTTOWARDF
  return _CCCL_BUILTIN_NEXTTOWARDF(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_NEXTTOWARDF ^^^ // vvv !_CCCL_BUILTIN_NEXTTOWARDF vvv
  return ::nexttowardf(__x, __y);
#  endif // !_CCCL_BUILTIN_NEXTTOWARDF
}

_CCCL_API inline double nexttoward(double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_NEXTTOWARD
  return _CCCL_BUILTIN_NEXTTOWARD(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_NEXTTOWARD ^^^ // vvv !_CCCL_BUILTIN_NEXTTOWARD vvv
  return ::nexttoward(__x, __y);
#  endif // !_CCCL_BUILTIN_NEXTTOWARD
}

_CCCL_API inline long double nexttoward(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_NEXTTOWARDL
  return _CCCL_BUILTIN_NEXTTOWARDL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_NEXTTOWARDL ^^^ // vvv !_CCCL_BUILTIN_NEXTTOWARDL vvv
  return ::nexttowardl(__x, __y);
#  endif // !_CCCL_BUILTIN_NEXTTOWARDL
}

_CCCL_API inline long double nexttowardl(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_NEXTTOWARDL
  return _CCCL_BUILTIN_NEXTTOWARDL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_NEXTTOWARDL ^^^ // vvv !_CCCL_BUILTIN_NEXTTOWARDL vvv
  return ::nexttowardl(__x, __y);
#  endif // !_CCCL_BUILTIN_NEXTTOWARDL
}

#  if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp nexttoward(_Tp __x, long double __y) noexcept
{
  // Stepping in float and rounding back would return __x, so step on the 16-bit encoding. The values of _Tp are exact
  // in long double, so the comparisons are exact
  using __storage_t _CCCL_NODEBUG = __fp_storage_of_t<_Tp>;
  constexpr __storage_t __sign    = __fp_sign_mask_of_v<_Tp>;
  constexpr __storage_t __exp     = __fp_exp_mask_of_v<_Tp>;
  constexpr __storage_t __quiet   = static_cast<__storage_t>((__exp & -__exp) >> 1);

  const __storage_t __x_bits = ::cuda::std::__fp_get_storage(__x);
  const __storage_t __x_abs  = static_cast<__storage_t>(__x_bits & ~__sign);
  const long double __x_ld   = ::cuda::std::__nvfp16_to_float(__x);
  const bool __up            = __x_ld < __y;
  const bool __down          = __x_ld > __y;

  // Moving away from zero increments the encoding, towards zero decrements it. A zero steps to the smallest subnormal
  // on the side of __y
  const int __step = (((__x_bits & __sign) != 0) == __down) ? 1 : -1;
  const __storage_t __stepped =
    __x_abs == 0 ? static_cast<__storage_t>((__down ? __sign : 0) | 1) : static_cast<__storage_t>(__x_bits + __step);

  // Unordered is a quiet NaN. If __x == __y, __x is returned, except that a zero takes the sign of __y
  const __storage_t __equal =
    __x_abs == 0 ? static_cast<__storage_t>(::cuda::std::signbit(__y) ? __sign : 0) : __x_bits;
  const __storage_t __rest = __x_ld == __y ? __equal : static_cast<__storage_t>(__exp | __quiet);
  return ::cuda::std::__fp_from_storage<_Tp>(__up || __down ? __stepped : __rest);
}
#  endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
_CCCL_API inline double nexttoward(_Integer __x, long double __y) noexcept
{
  return ::cuda::std::nexttoward((double) __x, __y);
}
#endif // _CCCL_HAS_LONG_DOUBLE()

// rint

#if _CCCL_CHECK_BUILTIN(builtin_rint) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_RINTF(...) __builtin_rintf(__VA_ARGS__)
#  define _CCCL_BUILTIN_RINT(...)  __builtin_rint(__VA_ARGS__)
#  define _CCCL_BUILTIN_RINTL(...) __builtin_rintl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_rint)

[[nodiscard]] _CCCL_API inline float rint(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_RINTF
  return _CCCL_BUILTIN_RINTF(__x);
#else // ^^^ _CCCL_BUILTIN_RINTF ^^^ // vvv !_CCCL_BUILTIN_RINTF vvv
  return ::rintf(__x);
#endif // !_CCCL_BUILTIN_RINTF
}

[[nodiscard]] _CCCL_API inline float rintf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_RINTF
  return _CCCL_BUILTIN_RINTF(__x);
#else // ^^^ _CCCL_BUILTIN_RINTF ^^^ // vvv !_CCCL_BUILTIN_RINTF vvv
  return ::rintf(__x);
#endif // !_CCCL_BUILTIN_RINTF
}

[[nodiscard]] _CCCL_API inline double rint(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_RINT
  return _CCCL_BUILTIN_RINT(__x);
#else // ^^^ _CCCL_BUILTIN_RINT ^^^ // vvv !_CCCL_BUILTIN_RINT vvv
  return ::rint(__x);
#endif // !_CCCL_BUILTIN_RINT
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double rint(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_RINTL
  return _CCCL_BUILTIN_RINTL(__x);
#  else // ^^^ _CCCL_BUILTIN_RINTL ^^^ // vvv !_CCCL_BUILTIN_RINTL vvv
  return ::rintl(__x);
#  endif // !_CCCL_BUILTIN_RINTL
}

[[nodiscard]] _CCCL_API inline long double rintl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_RINTL
  return _CCCL_BUILTIN_RINTL(__x);
#  else // ^^^ _CCCL_BUILTIN_RINTL ^^^ // vvv !_CCCL_BUILTIN_RINTL vvv
  return ::rintl(__x);
#  endif // !_CCCL_BUILTIN_RINTL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp rint(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hrint(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::rint(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline __float128 rint(__float128 __x) noexcept
{
  return ::cuda::std::__rint_fp128(__x);
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double rint(_Integer __x) noexcept
{
  return ::cuda::std::rint((double) __x);
}

// round

#if _CCCL_CHECK_BUILTIN(builtin_round) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_ROUNDF(...) __builtin_roundf(__VA_ARGS__)
#  define _CCCL_BUILTIN_ROUND(...)  __builtin_round(__VA_ARGS__)
#  define _CCCL_BUILTIN_ROUNDL(...) __builtin_roundl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_round)

#if _CCCL_HAS_FLOAT128()
#  if _CCCL_CHECK_BUILTIN(builtin_roundf128) && !_CCCL_COMPILER(CLANG, <, 19)
#    define _CCCL_BUILTIN_ROUNDF128(...) __builtin_roundf128(__VA_ARGS__)
#  endif // _CCCL_CHECK_BUILTIN(builtin_roundf128) && !_CCCL_COMPILER(CLANG, <, 19)
#endif // _CCCL_HAS_FLOAT128()

// nvcc doesn't implement __builtin_roundf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_ROUNDF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

[[nodiscard]] _CCCL_API inline float round(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_ROUNDF
  return _CCCL_BUILTIN_ROUNDF(__x);
#else // ^^^ _CCCL_BUILTIN_ROUNDF ^^^ // vvv !_CCCL_BUILTIN_ROUNDF vvv
  return ::roundf(__x);
#endif // !_CCCL_BUILTIN_ROUNDF
}

[[nodiscard]] _CCCL_API inline float roundf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_ROUNDF
  return _CCCL_BUILTIN_ROUNDF(__x);
#else // ^^^ _CCCL_BUILTIN_ROUNDF ^^^ // vvv !_CCCL_BUILTIN_ROUNDF vvv
  return ::roundf(__x);
#endif // !_CCCL_BUILTIN_ROUNDF
}

[[nodiscard]] _CCCL_API inline double round(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_ROUND
  return _CCCL_BUILTIN_ROUND(__x);
#else // ^^^ _CCCL_BUILTIN_ROUND ^^^ // vvv !_CCCL_BUILTIN_ROUND vvv
  return ::round(__x);
#endif // !_CCCL_BUILTIN_ROUND
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double round(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ROUNDL
  return _CCCL_BUILTIN_ROUNDL(__x);
#  else // ^^^ _CCCL_BUILTIN_ROUNDL ^^^ // vvv !_CCCL_BUILTIN_ROUNDL vvv
  return ::roundl(__x);
#  endif // !_CCCL_BUILTIN_ROUNDL
}

[[nodiscard]] _CCCL_API inline long double roundl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ROUNDL
  return _CCCL_BUILTIN_ROUNDL(__x);
#  else // ^^^ _CCCL_BUILTIN_ROUNDL ^^^ // vvv !_CCCL_BUILTIN_ROUNDL vvv
  return ::roundl(__x);
#  endif // !_CCCL_BUILTIN_ROUNDL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp round(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::roundf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline __float128 round(__float128 __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ROUNDF128
  return _CCCL_BUILTIN_ROUNDF128(__x);
#  else // ^^^ _CCCL_BUILTIN_ROUNDF128 ^^^ / vvv !_CCCL_BUILTIN_ROUNDF128 vvv
  NV_IF_TARGET(NV_PROVIDES_SM_100, (return ::__nv_fp128_round(__x);))
  // x - trunc(x) is exact, so this avoids the double rounding of trunc(x + 0.5)
  const __float128 __t    = ::cuda::std::__trunc_fp128_impl(__x);
  const __float128 __diff = (__x < 0) ? __t - __x : __x - __t;
  if (__diff >= __float128(0.5))
  {
    return (__x < 0) ? __t - 1 : __t + 1;
  }
  return __t;
#  endif // ^^^ !_CCCL_BUILTIN_ROUNDF128 ^^^
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double round(_Integer __x) noexcept
{
  return ::cuda::std::round((double) __x);
}

// trunc

#if _CCCL_CHECK_BUILTIN(builtin_trunc) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_TRUNCF(...) __builtin_truncf(__VA_ARGS__)
#  define _CCCL_BUILTIN_TRUNC(...)  __builtin_trunc(__VA_ARGS__)
#  define _CCCL_BUILTIN_TRUNCL(...) __builtin_truncl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_trunc)

#if _CCCL_HAS_FLOAT128()
#  if _CCCL_CHECK_BUILTIN(builtin_truncf128) && !_CCCL_COMPILER(CLANG, <, 19)
#    define _CCCL_BUILTIN_TRUNCF128(...) __builtin_truncf128(__VA_ARGS__)
#  endif // _CCCL_CHECK_BUILTIN(builtin_truncf128) && !_CCCL_COMPILER(CLANG, <, 19)
#endif // _CCCL_HAS_FLOAT128()

// nvcc doesn't implement __builtin_truncf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_TRUNCF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

[[nodiscard]] _CCCL_API inline float trunc(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_TRUNCF
  return _CCCL_BUILTIN_TRUNCF(__x);
#else // ^^^ _CCCL_BUILTIN_TRUNCF ^^^ // vvv !_CCCL_BUILTIN_TRUNCF vvv
  return ::truncf(__x);
#endif // !_CCCL_BUILTIN_TRUNCF
}

[[nodiscard]] _CCCL_API inline float truncf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_TRUNCF
  return _CCCL_BUILTIN_TRUNCF(__x);
#else // ^^^ _CCCL_BUILTIN_TRUNCF ^^^ // vvv !_CCCL_BUILTIN_TRUNCF vvv
  return ::truncf(__x);
#endif // !_CCCL_BUILTIN_TRUNCF
}

[[nodiscard]] _CCCL_API inline double trunc(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_TRUNC
  return _CCCL_BUILTIN_TRUNC(__x);
#else // ^^^ _CCCL_BUILTIN_TRUNC ^^^ // vvv !_CCCL_BUILTIN_TRUNC vvv
  return ::trunc(__x);
#endif // !_CCCL_BUILTIN_TRUNC
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double trunc(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_TRUNCL
  return _CCCL_BUILTIN_TRUNCL(__x);
#  else // ^^^ _CCCL_BUILTIN_TRUNCL ^^^ // vvv !_CCCL_BUILTIN_TRUNCL vvv
  return ::truncl(__x);
#  endif // !_CCCL_BUILTIN_TRUNCL
}

[[nodiscard]] _CCCL_API inline long double truncl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_TRUNCL
  return _CCCL_BUILTIN_TRUNCL(__x);
#  else // ^^^ _CCCL_BUILTIN_TRUNCL ^^^ // vvv !_CCCL_BUILTIN_TRUNCL vvv
  return ::truncl(__x);
#  endif // !_CCCL_BUILTIN_TRUNCL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp trunc(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return htrunc(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::trunc(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline __float128 trunc(__float128 __x) noexcept
{
#  ifdef _CCCL_BUILTIN_TRUNCF128
  return _CCCL_BUILTIN_TRUNCF128(__x);
#  else // ^^^ _CCCL_BUILTIN_TRUNCF128 ^^^ / vvv !_CCCL_BUILTIN_TRUNCF128 vvv
  NV_IF_TARGET(NV_PROVIDES_SM_100, (return ::__nv_fp128_trunc(__x);))
  return ::cuda::std::__trunc_fp128_impl(__x);
#  endif // ^^^ !_CCCL_BUILTIN_TRUNCF128 ^^^
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double trunc(_Integer __x) noexcept
{
  return ::cuda::std::trunc((double) __x);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_ROUNDING_FUNCTIONS_H
