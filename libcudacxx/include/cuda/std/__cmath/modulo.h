// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_MODULO_H
#define _CUDA_STD___CMATH_MODULO_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cmath/copysign.h>
#include <cuda/std/__cmath/rounding_functions.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/constants.h>
#include <cuda/std/__floating_point/device_fp128_functions.h>
#include <cuda/std/__floating_point/fp.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__host_stdlib/math.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/promote.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// fmod

#if _CCCL_CHECK_BUILTIN(builtin_fmod) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_FMODF(...) __builtin_fmodf(__VA_ARGS__)
#  define _CCCL_BUILTIN_FMOD(...)  __builtin_fmod(__VA_ARGS__)
#  define _CCCL_BUILTIN_FMODL(...) __builtin_fmodl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_fmod)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "modf"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_FMODF
#  undef _CCCL_BUILTIN_FMOD
#  undef _CCCL_BUILTIN_FMODL
#endif // _CCCL_CUDA_COMPILER(CLANG)

#if _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_fmodf128)
#  define _CCCL_BUILTIN_FMODF128(...) __builtin_fmodf128(__VA_ARGS__)
#endif // _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_fmodf128)

// With -fno-math-errno Clang can lower binary128 remainder to fmodl, whose ABI differs on x86-64.
// LLVM 19 and later use fmodf128 on x86-64 GNU/Linux.
#if _CCCL_COMPILER(CLANG)
#  if _CCCL_COMPILER(CLANG, <, 19) || !_CCCL_HOST_ARCH(X86_64) || !defined(__is_target_environment)
#    undef _CCCL_BUILTIN_FMODF128
#  elif !__is_target_environment(gnu)
#    undef _CCCL_BUILTIN_FMODF128
#  endif
#endif // _CCCL_COMPILER(CLANG)

// clang-cuda can not call the host builtin on device, and nvcc doesn't implement __builtin_fmodf128 on device
#if (_CCCL_CUDA_COMPILER(CLANG) || _CCCL_CUDA_COMPILER(NVCC)) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_FMODF128
#endif // (_CCCL_CUDA_COMPILER(CLANG) || _CCCL_CUDA_COMPILER(NVCC)) && _CCCL_DEVICE_COMPILATION()

#if _CCCL_HAS_FLOAT128()
// Splits a finite, nonzero magnitude of a __float128 into a significand with the implicit bit set and its biased
// exponent. A subnormal is normalized, which gives it an exponent below 1
[[nodiscard]] _CCCL_API inline __fp_storage_of_t<__float128>
__fmod_fp128_unpack(__fp_storage_of_t<__float128> __abs, int& __exp) noexcept
{
  using __storage_t _CCCL_NODEBUG = __fp_storage_of_t<__float128>;
  constexpr int __mant_nbits      = __fp_mant_nbits_v<__fp_format_of_v<__float128>>;
  constexpr __storage_t __one     = __storage_t{1} << __mant_nbits;

  __exp                = static_cast<int>(__abs >> __mant_nbits);
  __storage_t __signif = __abs & (__one - 1);
  if (__exp == 0)
  {
    __exp = 1;
    for (; __signif < __one; __signif <<= 1)
    {
      --__exp;
    }
    return __signif;
  }
  return __signif | __one;
}

// Portable fmod of __float128, used when neither a host builtin nor a device intrinsic is available. The result is
// always exact, so it is computed on the significands with integer long division.
[[nodiscard]] _CCCL_API inline __float128 __fmod_fp128_impl(__float128 __x, __float128 __y) noexcept
{
  using __storage_t _CCCL_NODEBUG = __fp_storage_of_t<__float128>;
  constexpr int __mant_nbits      = __fp_mant_nbits_v<__fp_format_of_v<__float128>>;
  constexpr __storage_t __one     = __storage_t{1} << __mant_nbits;
  constexpr __storage_t __inf     = __fp_exp_mask_of_v<__float128>;
  constexpr __storage_t __sign    = __fp_sign_mask_of_v<__float128>;

  const __storage_t __x_bits = ::cuda::std::__fp_get_storage(__x);
  const __storage_t __x_abs  = __x_bits & ~__sign;
  const __storage_t __y_abs  = ::cuda::std::__fp_get_storage(__y) & ~__sign;

  if (__x_abs > __inf || __y_abs > __inf)
  {
    return __x + __y;
  }
  if (__x_abs == __inf || __y_abs == 0)
  {
    return ::cuda::std::__fp_nan<__float128>();
  }
  // also covers an infinite y
  if (__x_abs < __y_abs)
  {
    return __x;
  }

  int __x_exp{};
  int __y_exp{};
  __storage_t __rem         = ::cuda::std::__fmod_fp128_unpack(__x_abs, __x_exp);
  const __storage_t __y_sig = ::cuda::std::__fmod_fp128_unpack(__y_abs, __y_exp);

  // Long division in base 2: bring down one bit of x at a time and subtract y whenever it fits
  for (; __x_exp > __y_exp; --__x_exp)
  {
    if (__rem >= __y_sig)
    {
      __rem -= __y_sig;
    }
    __rem <<= 1;
  }
  if (__rem >= __y_sig)
  {
    __rem -= __y_sig;
  }
  if (__rem == 0)
  {
    return ::cuda::std::__fp_from_storage<__float128>(__x_bits & __sign);
  }

  // Normalize the remainder, and shift it back down if it is subnormal. The remainder is a multiple of the smallest
  // subnormal, so neither shift drops a set bit
  for (; __rem < __one; __rem <<= 1)
  {
    --__y_exp;
  }
  if (__y_exp < 1)
  {
    __rem >>= 1 - __y_exp;
    __y_exp = 0;
  }
  const __storage_t __mag = (static_cast<__storage_t>(__y_exp) << __mant_nbits) | (__rem & (__one - 1));
  return ::cuda::std::__fp_from_storage<__float128>((__x_bits & __sign) | __mag);
}
#endif // _CCCL_HAS_FLOAT128()

[[nodiscard]] _CCCL_API inline float fmod(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_FMODF
  return _CCCL_BUILTIN_FMODF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_FMODF ^^^ / vvv !_CCCL_BUILTIN_FMODF vvv
  return ::fmodf(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_FMODF ^^^
}

[[nodiscard]] _CCCL_API inline float fmodf(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_FMODF
  return _CCCL_BUILTIN_FMODF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_FMODF ^^^ / vvv !_CCCL_BUILTIN_FMODF vvv
  return ::fmodf(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_FMODF ^^^
}

[[nodiscard]] _CCCL_API inline double fmod(double __x, double __y) noexcept
{
#ifdef _CCCL_BUILTIN_FMOD
  return _CCCL_BUILTIN_FMOD(__x, __y);
#else // ^^^ _CCCL_BUILTIN_FMOD ^^^ / vvv !_CCCL_BUILTIN_FMOD vvv
  return ::fmod(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_FMOD ^^^
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double fmod(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_FMODL
  return _CCCL_BUILTIN_FMODL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_FMODL ^^^ / vvv !_CCCL_BUILTIN_FMODL vvv
  return ::fmodl(__x, __y);
#  endif // ^^^ !_CCCL_BUILTIN_FMODL ^^^
}

[[nodiscard]] _CCCL_API inline long double fmodl(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_FMODL
  return _CCCL_BUILTIN_FMODL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_FMODL ^^^ / vvv !_CCCL_BUILTIN_FMODL vvv
  return ::fmodl(__x, __y);
#  endif // ^^^ !_CCCL_BUILTIN_FMODL ^^^
}
#endif // _CCCL_HAS_LONG_DOUBLE()

// The functions of <cuda_fp16.h> and <cuda_bf16.h> are called unqualified, which defers their lookup until the user
// has included those headers. See <cuda/std/__floating_point/nvfp16.h>.
#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp fmod(_Tp __x, _Tp __y) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(
    ::cuda::std::fmod(::cuda::std::__nvfp16_to_float(__x), ::cuda::std::__nvfp16_to_float(__y)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __float128>)
[[nodiscard]] _CCCL_API _Tp fmod(_Tp __x, _Tp __y) noexcept
{
#  ifdef _CCCL_BUILTIN_FMODF128
  return _CCCL_BUILTIN_FMODF128(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_FMODF128 ^^^ / vvv !_CCCL_BUILTIN_FMODF128 vvv
  _CCCL_IF_ELSE_NVVM_LATEST_TARGET(
    (return ::__nv_fp128_fmod(__x, __y);), (return ::cuda::std::__fmod_fp128_impl(__x, __y);))
#  endif // ^^^ !_CCCL_BUILTIN_FMODF128 ^^^
}
#endif // _CCCL_HAS_FLOAT128()

template <class _A1, class _A2, enable_if_t<is_arithmetic_v<_A1> && is_arithmetic_v<_A2>, int> = 0>
[[nodiscard]] _CCCL_API inline __promote_t<_A1, _A2> fmod(_A1 __x, _A2 __y) noexcept
{
  using __result_type = __promote_t<_A1, _A2>;
  static_assert(!(is_same_v<_A1, __result_type> && is_same_v<_A2, __result_type>) );
  return ::cuda::std::fmod((__result_type) __x, (__result_type) __y);
}

// modf

#if _CCCL_CHECK_BUILTIN(builtin_modf) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_MODFF(...) __builtin_modff(__VA_ARGS__)
#  define _CCCL_BUILTIN_MODF(...)  __builtin_modf(__VA_ARGS__)
#  define _CCCL_BUILTIN_MODFL(...) __builtin_modfl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_modf)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "modf"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_MODFF
#  undef _CCCL_BUILTIN_MODF
#  undef _CCCL_BUILTIN_MODFL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float modf(float __x, float* __y) noexcept
{
#ifdef _CCCL_BUILTIN_MODFF
  return _CCCL_BUILTIN_MODFF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_MODFF ^^^ / vvv !_CCCL_BUILTIN_MODFF vvv
  return ::modff(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_MODFF ^^^
}

[[nodiscard]] _CCCL_API inline float modff(float __x, float* __y) noexcept
{
#ifdef _CCCL_BUILTIN_MODFF
  return _CCCL_BUILTIN_MODFF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_MODFF ^^^ / vvv !_CCCL_BUILTIN_MODFF vvv
  return ::modff(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_MODFF ^^^
}

[[nodiscard]] _CCCL_API inline double modf(double __x, double* __y) noexcept
{
#ifdef _CCCL_BUILTIN_MODF
  return _CCCL_BUILTIN_MODF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_MODF ^^^ / vvv !_CCCL_BUILTIN_MODF vvv
  return ::modf(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_MODF ^^^
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double modf(long double __x, long double* __y) noexcept
{
#  ifdef _CCCL_BUILTIN_MODFL
  return _CCCL_BUILTIN_MODFL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_MODFL ^^^ / vvv !_CCCL_BUILTIN_MODFL vvv
  return ::modfl(__x, __y);
#  endif // ^^^ !_CCCL_BUILTIN_MODFL ^^^
}

[[nodiscard]] _CCCL_API inline long double modfl(long double __x, long double* __y) noexcept
{
#  ifdef _CCCL_BUILTIN_MODFL
  return _CCCL_BUILTIN_MODFL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_MODFL ^^^ / vvv !_CCCL_BUILTIN_MODFL vvv
  return ::modfl(__x, __y);
#  endif // ^^^ !_CCCL_BUILTIN_MODFL ^^^
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp modf(_Tp __x, _Tp* __y) noexcept
{
  const _Tp __integral_part = ::cuda::std::trunc(__x);
  *__y                      = __integral_part;
  return __heq(__integral_part, __x) // NOLINT(cccl-avoid-adl)
         ? ::cuda::std::copysign(::cuda::std::__nvfp16_from_float<_Tp>(0.0f), __x)
         : __hsub(__x, __integral_part); // NOLINT(cccl-avoid-adl)
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline __float128 modf(__float128 __x, __float128* __y) noexcept
{
  // __builtin_modff128 is not used because it takes a _Float128*, which __float128* does not convert to in C++
  _CCCL_IF_NVVM_LATEST_TARGET(return ::__nv_fp128_modf(__x, __y);)
  const __float128 __integral_part = ::cuda::std::trunc(__x);
  *__y                             = __integral_part;
  // x - trunc(x) is exact. Integral values and infinities return a zero with the sign of the argument
  return (__integral_part == __x) ? ::cuda::std::copysign(__float128(0), __x) : __x - __integral_part;
}
#endif // _CCCL_HAS_FLOAT128()

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_MODULO_H
