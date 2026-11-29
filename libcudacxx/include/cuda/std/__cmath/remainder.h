// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_REMAINDER_H
#define _CUDA_STD___CMATH_REMAINDER_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cmath/signbit.h>
#include <cuda/std/__floating_point/cuda_fp_types.h>
#include <cuda/std/__floating_point/fp.h>
#include <cuda/std/__host_stdlib/math.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/promote.h>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if _CCCL_HAS_FLOAT128()
// Portable remquo of __float128, used when neither a host builtin nor a device intrinsic is available. The remainder is
// exact, so it is computed by long division of the significands.
[[nodiscard]] _CCCL_API inline __float128 __remquo_fp128_impl(__float128 __x, __float128 __y, int* __quotient) noexcept
{
  using __storage_t              = __fp_storage_of_t<__float128>;
  constexpr int __mant_nbits     = __fp_mant_nbits_v<__fp_format_of_v<__float128>>;
  constexpr auto __exp_mask      = __fp_exp_mask_of_v<__float128>;
  constexpr auto __mant_mask     = __fp_mant_mask_of_v<__float128>;
  constexpr auto __implicit_bit  = static_cast<__storage_t>(__storage_t{1} << __mant_nbits);
  const auto __x_bits            = ::cuda::std::__fp_get_storage(__x);
  const auto __y_bits            = ::cuda::std::__fp_get_storage(__y);
  const auto __x_abs             = static_cast<__storage_t>(__x_bits & __fp_exp_mant_mask_of_v<__float128>);
  const auto __y_abs             = static_cast<__storage_t>(__y_bits & __fp_exp_mant_mask_of_v<__float128>);
  const bool __x_neg             = ::cuda::std::signbit(__x);
  const bool __quotient_negative = __x_neg != ::cuda::std::signbit(__y);

  *__quotient = 0;
  if (__y_abs == 0 || __y_abs > __exp_mask || (__x_abs & __exp_mask) == __exp_mask)
  {
    // y is zero or NaN, or x is infinite or NaN, return NaN and raise FE_INVALID
    // NOLINTNEXTLINE(misc-redundant-expression): intentional, raises FE_INVALID
    return (__x * __y) / (__x * __y);
  }
  if (__x_abs == 0 || __y_abs == __exp_mask)
  {
    // x is zero, or y is infinite
    return __x;
  }

  // |x| = __x_mant * 2^(__x_exp - bias - __mant_nbits) with the implicit bit set in __x_mant, same for y
  int __x_exp          = static_cast<int>(__x_abs >> __mant_nbits);
  int __y_exp          = static_cast<int>(__y_abs >> __mant_nbits);
  __storage_t __x_mant = __x_abs & __mant_mask;
  __storage_t __y_mant = __y_abs & __mant_mask;
  if (__x_exp == 0)
  {
    for (__x_exp = 1; (__x_mant & __implicit_bit) == 0; --__x_exp)
    {
      __x_mant <<= 1;
    }
  }
  else
  {
    __x_mant |= __implicit_bit;
  }
  if (__y_exp == 0)
  {
    for (__y_exp = 1; (__y_mant & __implicit_bit) == 0; --__y_exp)
    {
      __y_mant <<= 1;
    }
  }
  else
  {
    __y_mant |= __implicit_bit;
  }

  if (__x_exp < __y_exp - 1)
  {
    // |x| < |y| / 2
    return __x;
  }

  // only the low bits of the quotient are returned, so it may wrap
  unsigned __q = 0;
  if (__x_exp >= __y_exp)
  {
    for (; __x_exp > __y_exp; --__x_exp)
    {
      if (__x_mant >= __y_mant)
      {
        __x_mant -= __y_mant;
        ++__q;
      }
      __x_mant <<= 1;
      __q <<= 1;
    }
    if (__x_mant >= __y_mant)
    {
      __x_mant -= __y_mant;
      ++__q;
    }
    if (__x_mant == 0)
    {
      __q &= 0x7fffffff;
      *__quotient = __quotient_negative ? -static_cast<int>(__q) : static_cast<int>(__q);
      return __x_neg ? -__float128(0) : __float128(0);
    }
    for (; (__x_mant & __implicit_bit) == 0; --__x_exp)
    {
      __x_mant <<= 1;
    }
  }

  // fmod(|x|, |y|) is a multiple of the smallest subnormal, so the shift for a subnormal result is exact
  const auto __r_bits =
    (__x_exp > 0) ? static_cast<__storage_t>((__x_mant & __mant_mask) | (__storage_t(__x_exp) << __mant_nbits))
                  : static_cast<__storage_t>(__x_mant >> (1 - __x_exp));
  __float128 __r        = ::cuda::std::__fp_from_storage<__float128>(__r_bits);
  const __float128 __ay = ::cuda::std::__fp_from_storage<__float128>(__y_abs);

  // round the quotient to nearest, ties to even
  if (__x_exp == __y_exp || (__x_exp + 1 == __y_exp && (2 * __r > __ay || (2 * __r == __ay && (__q & 1)))))
  {
    // |y| / 2 <= __r < |y|, so the subtraction is exact
    __r -= __ay;
    ++__q;
  }
  __q &= 0x7fffffff;
  *__quotient = __quotient_negative ? -static_cast<int>(__q) : static_cast<int>(__q);
  return __x_neg ? -__r : __r;
}
#endif // _CCCL_HAS_FLOAT128()

// remainder

#if _CCCL_CHECK_BUILTIN(builtin_remainder) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_REMAINDERF(...) __builtin_remainderf(__VA_ARGS__)
#  define _CCCL_BUILTIN_REMAINDER(...)  __builtin_remainder(__VA_ARGS__)
#  define _CCCL_BUILTIN_REMAINDERL(...) __builtin_remainderl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_remainder)

#if _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_remainderf128)
#  define _CCCL_BUILTIN_REMAINDERF128(...) __builtin_remainderf128(__VA_ARGS__)
#endif // _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_remainderf128)

// nvcc doesn't implement __builtin_remainderf128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_REMAINDERF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "remainder"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_REMAINDERF
#  undef _CCCL_BUILTIN_REMAINDER
#  undef _CCCL_BUILTIN_REMAINDERFL
#  undef _CCCL_BUILTIN_REMAINDERF128
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float remainder(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_REMAINDERF
  return _CCCL_BUILTIN_REMAINDERF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_REMAINDERF ^^^ / vvv !_CCCL_BUILTIN_REMAINDERF vvv
  return ::remainderf(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_REMAINDERF ^^^
}

[[nodiscard]] _CCCL_API inline float remainderf(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_REMAINDERF
  return _CCCL_BUILTIN_REMAINDERF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_REMAINDERF ^^^ / vvv !_CCCL_BUILTIN_REMAINDERF vvv
  return ::remainderf(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_REMAINDERF ^^^
}

[[nodiscard]] _CCCL_API inline double remainder(double __x, double __y) noexcept
{
#ifdef _CCCL_BUILTIN_REMAINDER
  return _CCCL_BUILTIN_REMAINDER(__x, __y);
#else // ^^^ _CCCL_BUILTIN_REMAINDER ^^^ / vvv !_CCCL_BUILTIN_REMAINDER vvv
  return ::remainder(__x, __y);
#endif // ^^^ !_CCCL_BUILTIN_REMAINDER ^^^
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double remainder(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_REMAINDERL
  return _CCCL_BUILTIN_REMAINDERL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_REMAINDERL ^^^ / vvv !_CCCL_BUILTIN_REMAINDERL vvv
  return ::remainderl(__x, __y);
#  endif // ^^^ !_CCCL_BUILTIN_REMAINDERL ^^^
}

[[nodiscard]] _CCCL_API inline long double remainderl(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_REMAINDERL
  return _CCCL_BUILTIN_REMAINDERL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_REMAINDERL ^^^ / vvv !_CCCL_BUILTIN_REMAINDERL vvv
  return ::remainderl(__x, __y);
#  endif // ^^^ !_CCCL_BUILTIN_REMAINDERL ^^^
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline __float128 remainder(__float128 __x, __float128 __y) noexcept
{
#  ifdef _CCCL_BUILTIN_REMAINDERF128
  return _CCCL_BUILTIN_REMAINDERF128(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_REMAINDERF128 ^^^ / vvv !_CCCL_BUILTIN_REMAINDERF128 vvv
  NV_IF_TARGET(NV_PROVIDES_SM_100, (return ::__nv_fp128_remainder(__x, __y);))
  int __quotient;
  return ::cuda::std::__remquo_fp128_impl(__x, __y, &__quotient);
#  endif // ^^^ !_CCCL_BUILTIN_REMAINDERF128 ^^^
}
#endif // _CCCL_HAS_FLOAT128()

#if _LIBCUDACXX_HAS_NVFP16()
[[nodiscard]] _CCCL_API inline __half remainder(__half __x, __half __y) noexcept
{
  return __float2half(::cuda::std::remainder(__half2float(__x), __half2float(__y)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
[[nodiscard]] _CCCL_API inline __nv_bfloat16 remainder(__nv_bfloat16 __x, __nv_bfloat16 __y) noexcept
{
  return __float2bfloat16(::cuda::std::remainder(__bfloat162float(__x), __bfloat162float(__y)));
}
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class _A1, class _A2, enable_if_t<is_arithmetic_v<_A1> && is_arithmetic_v<_A2>, int> = 0>
[[nodiscard]] _CCCL_API inline __promote_t<_A1, _A2> remainder(_A1 __x, _A2 __y) noexcept
{
  using __result_type = __promote_t<_A1, _A2>;
  static_assert(!(is_same_v<_A1, __result_type> && is_same_v<_A2, __result_type>) );
  return ::cuda::std::remainder((__result_type) __x, (__result_type) __y);
}

// remquo

#if _CCCL_CHECK_BUILTIN(builtin_remquo) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_REMQUOF(...) __builtin_remquof(__VA_ARGS__)
#  define _CCCL_BUILTIN_REMQUO(...)  __builtin_remquo(__VA_ARGS__)
#  define _CCCL_BUILTIN_REMQUOL(...) __builtin_remquol(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_remquo)

#if _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_remquof128)
#  define _CCCL_BUILTIN_REMQUOF128(...) __builtin_remquof128(__VA_ARGS__)
#endif // _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_remquof128)

// nvcc doesn't implement __builtin_remquof128 on device
#if _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_REMQUOF128
#endif // _CCCL_CUDA_COMPILER(NVCC) && _CCCL_DEVICE_COMPILATION()

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "remquo"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_REMQUOF
#  undef _CCCL_BUILTIN_REMQUO
#  undef _CCCL_BUILTIN_REMQUOL
#  undef _CCCL_BUILTIN_REMQUOF128
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float remquo(float __x, float __y, int* __quotient) noexcept
{
#ifdef _CCCL_BUILTIN_REMQUOF
  return _CCCL_BUILTIN_REMQUOF(__x, __y, __quotient);
#else // ^^^ _CCCL_BUILTIN_REMQUOF ^^^ / vvv !_CCCL_BUILTIN_REMQUOF vvv
  return ::remquof(__x, __y, __quotient);
#endif // ^^^ !_CCCL_BUILTIN_REMQUOF ^^^
}

[[nodiscard]] _CCCL_API inline float remquof(float __x, float __y, int* __quotient) noexcept
{
#ifdef _CCCL_BUILTIN_REMQUOF
  return _CCCL_BUILTIN_REMQUOF(__x, __y, __quotient);
#else // ^^^ _CCCL_BUILTIN_REMQUOF ^^^ / vvv !_CCCL_BUILTIN_REMQUOF vvv
  return ::remquof(__x, __y, __quotient);
#endif // ^^^ !_CCCL_BUILTIN_REMQUOF ^^^
}

[[nodiscard]] _CCCL_API inline double remquo(double __x, double __y, int* __quotient) noexcept
{
#ifdef _CCCL_BUILTIN_REMQUO
  return _CCCL_BUILTIN_REMQUO(__x, __y, __quotient);
#else // ^^^ _CCCL_BUILTIN_REMQUO ^^^ / vvv !_CCCL_BUILTIN_REMQUO vvv
  return ::remquo(__x, __y, __quotient);
#endif // ^^^ !_CCCL_BUILTIN_REMQUO ^^^
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double remquo(long double __x, long double __y, int* __quotient) noexcept
{
#  ifdef _CCCL_BUILTIN_REMQUOL
  return _CCCL_BUILTIN_REMQUOL(__x, __y, __quotient);
#  else // ^^^ _CCCL_BUILTIN_REMQUOL ^^^ / vvv !_CCCL_BUILTIN_REMQUOL vvv
  return ::remquol(__x, __y, __quotient);
#  endif // ^^^ !_CCCL_BUILTIN_REMQUOL ^^^
}

[[nodiscard]] _CCCL_API inline long double remquol(long double __x, long double __y, int* __quotient) noexcept
{
#  ifdef _CCCL_BUILTIN_REMQUOL
  return _CCCL_BUILTIN_REMQUOL(__x, __y, __quotient);
#  else // ^^^ _CCCL_BUILTIN_REMQUOL ^^^ / vvv !_CCCL_BUILTIN_REMQUOL vvv
  return ::remquol(__x, __y, __quotient);
#  endif // ^^^ !_CCCL_BUILTIN_REMQUOL ^^^
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API inline __float128 remquo(__float128 __x, __float128 __y, int* __quotient) noexcept
{
#  ifdef _CCCL_BUILTIN_REMQUOF128
  return _CCCL_BUILTIN_REMQUOF128(__x, __y, __quotient);
#  else // ^^^ _CCCL_BUILTIN_REMQUOF128 ^^^ / vvv !_CCCL_BUILTIN_REMQUOF128 vvv
  return ::cuda::std::__remquo_fp128_impl(__x, __y, __quotient);
#  endif // ^^^ !_CCCL_BUILTIN_REMQUOF128 ^^^
}
#endif // _CCCL_HAS_FLOAT128()

#if _LIBCUDACXX_HAS_NVFP16()
[[nodiscard]] _CCCL_API inline __half remquo(__half __x, __half __y, int* __quotient) noexcept
{
  return __float2half(::cuda::std::remquo(__half2float(__x), __half2float(__y), __quotient));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
[[nodiscard]] _CCCL_API inline __nv_bfloat16 remquo(__nv_bfloat16 __x, __nv_bfloat16 __y, int* __quotient) noexcept
{
  return __float2bfloat16(::cuda::std::remquo(__bfloat162float(__x), __bfloat162float(__y), __quotient));
}
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class _A1, class _A2, enable_if_t<is_arithmetic_v<_A1> && is_arithmetic_v<_A2>, int> = 0>
[[nodiscard]] _CCCL_API inline __promote_t<_A1, _A2> remquo(_A1 __x, _A2 __y, int* __quotient) noexcept
{
  using __result_type = __promote_t<_A1, _A2>;
  static_assert(!(is_same_v<_A1, __result_type> && is_same_v<_A2, __result_type>) );
  return ::cuda::std::remquo((__result_type) __x, (__result_type) __y, __quotient);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_MODULO_H
