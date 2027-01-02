// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___MATH_EXPONENTIAL_FUNCTIONS_H
#define _CUDA_STD___MATH_EXPONENTIAL_FUNCTIONS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__cmath/min_max.h>
#include <cuda/std/__algorithm/clamp.h>
#include <cuda/std/__bit/bit_cast.h>
#include <cuda/std/__cmath/isinf.h>
#include <cuda/std/__cmath/isnan.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/device_fp128_functions.h>
#include <cuda/std/__floating_point/fp.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__host_stdlib/math.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/promote.h>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// exp

#if _CCCL_CHECK_BUILTIN(builtin_exp) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_EXPF(...) __builtin_expf(__VA_ARGS__)
#  define _CCCL_BUILTIN_EXP(...)  __builtin_exp(__VA_ARGS__)
#  define _CCCL_BUILTIN_EXPL(...) __builtin_expl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_exp)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "expf"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_EXPF
#  undef _CCCL_BUILTIN_EXP
#  undef _CCCL_BUILTIN_EXPL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float exp(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_EXPF
  return _CCCL_BUILTIN_EXPF(__x);
#else // ^^^ _CCCL_BUILTIN_EXPF ^^^ // vvv !_CCCL_BUILTIN_EXPF vvv
  return ::expf(__x);
#endif // !_CCCL_BUILTIN_EXPF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float expf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_EXPF
  return _CCCL_BUILTIN_EXPF(__x);
#else // ^^^ _CCCL_BUILTIN_EXPF ^^^ // vvv !_CCCL_BUILTIN_EXPF vvv
  return ::expf(__x);
#endif // !_CCCL_BUILTIN_EXPF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double exp(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_EXP
  return _CCCL_BUILTIN_EXP(__x);
#else // ^^^ _CCCL_BUILTIN_EXP ^^^ // vvv !_CCCL_BUILTIN_EXP vvv
  return ::exp(__x);
#endif // !_CCCL_BUILTIN_EXP
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double exp(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_EXPL
  return _CCCL_BUILTIN_EXPL(__x);
#  else // ^^^ _CCCL_BUILTIN_EXPL ^^^ // vvv !_CCCL_BUILTIN_EXPL vvv
  return ::expl(__x);
#  endif // !_CCCL_BUILTIN_EXPL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double expl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_EXPL
  return _CCCL_BUILTIN_EXPL(__x);
#  else // ^^^ _CCCL_BUILTIN_EXPL ^^^ // vvv !_CCCL_BUILTIN_EXPL vvv
  return ::expl(__x);
#  endif // !_CCCL_BUILTIN_EXPL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

// The functions of <cuda_fp16.h> and <cuda_bf16.h> are called unqualified, which defers their lookup until the user
// has included those headers. See <cuda/std/__floating_point/nvfp16.h>.
#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __half>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp exp(_Tp __x) noexcept
{
  {
    NV_IF_ELSE_TARGET(NV_PROVIDES_SM_53, (return hexp(__x);), ({ // NOLINT(cccl-avoid-adl)
                        float __xf = ::cuda::std::__nvfp16_to_float(__x);
                        __xf       = ::expf(__xf);
                        auto __ret_repr =
                          ::cuda::std::__fp_get_storage(__float2half_rn(__fp_adl_arg<float, _Tp>{__xf}));

                        uint16_t __repr = ::cuda::std::__fp_get_storage(__x);
                        switch (__repr)
                        {
                          case 8057:
                          case 9679:
                            __ret_repr -= 1;
                            break;

                          default:;
                        }

                        return ::cuda::std::__fp_from_storage<_Tp>(__ret_repr);
                      }))
  }
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_bfloat16>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp exp(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hexp(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::expf(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double exp(_Integer __x) noexcept
{
  return ::cuda::std::exp((double) __x);
}

// frexp

#if _CCCL_CHECK_BUILTIN(builtin_frexp) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_FREXPF(...) __builtin_frexpf(__VA_ARGS__)
#  define _CCCL_BUILTIN_FREXP(...)  __builtin_frexp(__VA_ARGS__)
#  define _CCCL_BUILTIN_FREXPL(...) __builtin_frexpl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_frexp)

#if _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_frexpf128)
#  define _CCCL_BUILTIN_FREXPF128(...) __builtin_frexpf128(__VA_ARGS__)
#endif // _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_frexpf128)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "frexp"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_FREXPF
#  undef _CCCL_BUILTIN_FREXP
#  undef _CCCL_BUILTIN_FREXPL
#endif // _CCCL_CUDA_COMPILER(CLANG)

// clang-cuda can not call the host builtin on device, and nvcc doesn't implement __builtin_frexpf128 on device
#if (_CCCL_CUDA_COMPILER(CLANG) || _CCCL_CUDA_COMPILER(NVCC)) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_FREXPF128
#endif // (_CCCL_CUDA_COMPILER(CLANG) || _CCCL_CUDA_COMPILER(NVCC)) && _CCCL_DEVICE_COMPILATION()

// clang 17 and 18 lower __builtin_frexpf128 to a call to frexpl, which returns wrong results for __float128
#if _CCCL_COMPILER(CLANG, >=, 17) && _CCCL_COMPILER(CLANG, <, 19)
#  undef _CCCL_BUILTIN_FREXPF128
#endif // _CCCL_COMPILER(CLANG, >=, 17) && _CCCL_COMPILER(CLANG, <, 19)

#if _CCCL_HAS_FLOAT128()
// Portable frexp of __float128, used when neither a host builtin nor a device intrinsic is available
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 __frexp_fp128_impl(__float128 __x, int* __e) noexcept
{
  constexpr auto __fmt       = __fp_format_of_v<__float128>;
  constexpr int __bias       = __fp_exp_bias_v<__fmt>;
  constexpr int __mant_nbits = __fp_mant_nbits_v<__fmt>;

  if (__x == 0 || ::cuda::std::isinf(__x) || ::cuda::std::isnan(__x))
  {
    // zero, infinity and NaN are returned unchanged
    *__e = 0;
    return __x;
  }

  int __exp_biased = ::cuda::std::__fp_get_exp_biased(__x);
  int __exp_offset = 0;
  if (__exp_biased == 0)
  {
    // scaling a subnormal into the normal range is exact
    __x *= ::cuda::std::__fp_set_exp(__float128(1), __mant_nbits + 1);
    __exp_biased = ::cuda::std::__fp_get_exp_biased(__x);
    __exp_offset = __mant_nbits + 1;
  }
  // the result lies in [0.5, 1), which has the biased exponent __bias - 1
  *__e = __exp_biased - __exp_offset - (__bias - 1);
  return ::cuda::std::__fp_set_exp_biased(__x, __bias - 1);
}
#endif // _CCCL_HAS_FLOAT128()

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float frexp(float __x, int* __e) noexcept
{
#ifdef _CCCL_BUILTIN_FREXPF
  return _CCCL_BUILTIN_FREXPF(__x, __e);
#else // ^^^ _CCCL_BUILTIN_FREXPF ^^^ // vvv !_CCCL_BUILTIN_FREXPF vvv
  return ::frexpf(__x, __e);
#endif // !_CCCL_BUILTIN_FREXPF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float frexpf(float __x, int* __e) noexcept
{
#ifdef _CCCL_BUILTIN_FREXPF
  return _CCCL_BUILTIN_FREXPF(__x, __e);
#else // ^^^ _CCCL_BUILTIN_FREXPF ^^^ // vvv !_CCCL_BUILTIN_FREXPF vvv
  return ::frexpf(__x, __e);
#endif // !_CCCL_BUILTIN_FREXPF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double frexp(double __x, int* __e) noexcept
{
#ifdef _CCCL_BUILTIN_FREXP
  return _CCCL_BUILTIN_FREXP(__x, __e);
#else // ^^^ _CCCL_BUILTIN_FREXP ^^^ // vvv !_CCCL_BUILTIN_FREXP vvv
  return ::frexp(__x, __e);
#endif // !_CCCL_BUILTIN_FREXP
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double frexp(long double __x, int* __e) noexcept
{
#  ifdef _CCCL_BUILTIN_FREXPL
  return _CCCL_BUILTIN_FREXPL(__x, __e);
#  else // ^^^ _CCCL_BUILTIN_FREXPL ^^^ // vvv !_CCCL_BUILTIN_FREXPL vvv
  return ::frexpl(__x, __e);
#  endif // !_CCCL_BUILTIN_FREXPL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double frexpl(long double __x, int* __e) noexcept
{
#  ifdef _CCCL_BUILTIN_FREXPL
  return _CCCL_BUILTIN_FREXPL(__x, __e);
#  else // ^^^ _CCCL_BUILTIN_FREXPL ^^^ // vvv !_CCCL_BUILTIN_FREXPL vvv
  return ::frexpl(__x, __e);
#  endif // !_CCCL_BUILTIN_FREXPL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp frexp(_Tp __x, int* __e) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::frexpf(::cuda::std::__nvfp16_to_float(__x), __e));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 frexp(__float128 __x, int* __e) noexcept
{
#  ifdef _CCCL_BUILTIN_FREXPF128
  return _CCCL_BUILTIN_FREXPF128(__x, __e);
#  else // ^^^ _CCCL_BUILTIN_FREXPF128 ^^^ / vvv !_CCCL_BUILTIN_FREXPF128 vvv
  _CCCL_IF_ELSE_NVVM_LATEST_TARGET(
    (return ::__nv_fp128_frexp(__x, __e);), (return ::cuda::std::__frexp_fp128_impl(__x, __e);))
#  endif // ^^^ !_CCCL_BUILTIN_FREXPF128 ^^^
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double frexp(_Integer __x, int* __e) noexcept
{
  return ::cuda::std::frexp((double) __x, __e);
}

// ldexp

#if _CCCL_CHECK_BUILTIN(builtin_ldexp) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_LDEXPF(...) __builtin_ldexpf(__VA_ARGS__)
#  define _CCCL_BUILTIN_LDEXP(...)  __builtin_ldexp(__VA_ARGS__)
#  define _CCCL_BUILTIN_LDEXPL(...) __builtin_ldexpl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_ldexp)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "ldexp"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_LDEXPF
#  undef _CCCL_BUILTIN_LDEXP
#  undef _CCCL_BUILTIN_LDEXPL
#endif // _CCCL_CUDA_COMPILER(CLANG)

#if _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_ldexpf128)
#  define _CCCL_BUILTIN_LDEXPF128(...) __builtin_ldexpf128(__VA_ARGS__)
#endif // _CCCL_HAS_FLOAT128() && _CCCL_CHECK_BUILTIN(builtin_ldexpf128)

// Clang can lower binary128 scaling to ldexpl, whose ABI differs on x86-64.
#if _CCCL_COMPILER(CLANG)
#  if _CCCL_COMPILER(CLANG, <, 19) || !_CCCL_HOST_ARCH(X86_64) || !defined(__is_target_environment)
#    undef _CCCL_BUILTIN_LDEXPF128
#  elif !__is_target_environment(gnu)
#    undef _CCCL_BUILTIN_LDEXPF128
#  endif
#endif // _CCCL_COMPILER(CLANG)

// clang-cuda can not call the host builtin on device, and nvcc doesn't implement __builtin_ldexpf128 on device
#if (_CCCL_CUDA_COMPILER(CLANG) || _CCCL_CUDA_COMPILER(NVCC)) && _CCCL_DEVICE_COMPILATION()
#  undef _CCCL_BUILTIN_LDEXPF128
#endif // (_CCCL_CUDA_COMPILER(CLANG) || _CCCL_CUDA_COMPILER(NVCC)) && _CCCL_DEVICE_COMPILATION()

#if _CCCL_HAS_FLOAT128()
// Portable ldexp of __float128, used when neither a host builtin nor a device intrinsic is available
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 __ldexp_fp128_impl(__float128 __x, int __e) noexcept
{
  constexpr int __exp_min = __fp_exp_min_v<__fp_format_of_v<__float128>>;
  constexpr int __exp_max = __fp_exp_max_v<__fp_format_of_v<__float128>>;
  constexpr int __digits  = __fp_digits_v<__fp_format_of_v<__float128>>;

  // x is only ever multiplied by powers of two, so zero, infinity and NaN propagate, and a product is exact unless it
  // overflows or becomes subnormal, where the multiplication rounds it and raises the floating point exceptions.
  // 2^e is not representable for every e, so the scaling is split into at most three steps
  if (__e > __exp_max)
  {
    const __float128 __two_max = ::cuda::std::__fp_set_exp(__float128(1), __exp_max);
    __x *= __two_max;
    __e -= __exp_max;
    if (__e > __exp_max)
    {
      __x *= __two_max;
      __e -= __exp_max;
      // the last factor of at least 2^exp_max overflows any nonzero x left, so clamping e does not change the result
      __e = ::cuda::min(__e, __exp_max);
    }
  }
  else if (__e < __exp_min)
  {
    // Scaling by 2^exp_min could round a subnormal intermediate that the last step rounds a second time. Keeping
    // digits bits of headroom leaves an intermediate either exact, or so small that the result underflows to zero
    // (or the smallest subnormal) regardless
    const __float128 __two_min = ::cuda::std::__fp_set_exp(__float128(1), __exp_min + __digits);
    __x *= __two_min;
    __e -= __exp_min + __digits;
    if (__e < __exp_min)
    {
      __x *= __two_min;
      __e -= __exp_min + __digits;
      // the last factor of at most 2^exp_min takes any x left below the smallest subnormal, so clamping e does not
      // change the result
      __e = ::cuda::max(__e, __exp_min);
    }
  }
  return __x * ::cuda::std::__fp_set_exp(__float128(1), __e);
}
#endif // _CCCL_HAS_FLOAT128()

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float ldexp(float __x, int __e) noexcept
{
#ifdef _CCCL_BUILTIN_LDEXPF
  return _CCCL_BUILTIN_LDEXPF(__x, __e);
#else // ^^^ _CCCL_BUILTIN_LDEXPF ^^^ // vvv !_CCCL_BUILTIN_LDEXPF vvv
  return ::ldexpf(__x, __e);
#endif // !_CCCL_BUILTIN_LDEXPF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float ldexpf(float __x, int __e) noexcept
{
#ifdef _CCCL_BUILTIN_LDEXPF
  return _CCCL_BUILTIN_LDEXPF(__x, __e);
#else // ^^^ _CCCL_BUILTIN_LDEXPF ^^^ // vvv !_CCCL_BUILTIN_LDEXPF vvv
  return ::ldexpf(__x, __e);
#endif // !_CCCL_BUILTIN_LDEXPF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double ldexp(double __x, int __e) noexcept
{
#ifdef _CCCL_BUILTIN_LDEXP
  return _CCCL_BUILTIN_LDEXP(__x, __e);
#else // ^^^ _CCCL_BUILTIN_LDEXP ^^^ // vvv !_CCCL_BUILTIN_LDEXP vvv
  return ::ldexp(__x, __e);
#endif // !_CCCL_BUILTIN_LDEXP
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double ldexp(long double __x, int __e) noexcept
{
#  ifdef _CCCL_BUILTIN_LDEXPL
  return _CCCL_BUILTIN_LDEXPL(__x, __e);
#  else // ^^^ _CCCL_BUILTIN_LDEXPL ^^^ // vvv !_CCCL_BUILTIN_LDEXPL vvv
  return ::ldexpl(__x, __e);
#  endif // !_CCCL_BUILTIN_LDEXPL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double ldexpl(long double __x, int __e) noexcept
{
#  ifdef _CCCL_BUILTIN_LDEXPL
  return _CCCL_BUILTIN_LDEXPL(__x, __e);
#  else // ^^^ _CCCL_BUILTIN_LDEXPL ^^^ // vvv !_CCCL_BUILTIN_LDEXPL vvv
  return ::ldexpl(__x, __e);
#  endif // !_CCCL_BUILTIN_LDEXPL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp ldexp(_Tp __x, int __e) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::ldexpf(::cuda::std::__nvfp16_to_float(__x), __e));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 ldexp(__float128 __x, int __e) noexcept
{
#  ifdef _CCCL_BUILTIN_LDEXPF128
  return _CCCL_BUILTIN_LDEXPF128(__x, __e);
#  else // ^^^ _CCCL_BUILTIN_LDEXPF128 ^^^ / vvv !_CCCL_BUILTIN_LDEXPF128 vvv
  _CCCL_IF_ELSE_NVVM_LATEST_TARGET(
    (return ::__nv_fp128_ldexp(__x, __e);), (return ::cuda::std::__ldexp_fp128_impl(__x, __e);))
#  endif // ^^^ !_CCCL_BUILTIN_LDEXPF128 ^^^
}

// For binary floating-point types, scaling by a power of the radix is equivalent to ldexp.
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 scalbn(__float128 __x, int __y) noexcept
{
  return ::cuda::std::ldexp(__x, __y);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline __float128 scalbln(__float128 __x, long __y) noexcept
{
  // Larger exponents already overflow or underflow every finite nonzero binary128 value.
  const long __e = ::cuda::std::clamp<long>(__y, numeric_limits<int>::min(), numeric_limits<int>::max());
  return ::cuda::std::scalbn(__x, static_cast<int>(__e));
}
#endif // _CCCL_HAS_FLOAT128()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double ldexp(_Integer __x, int __e) noexcept
{
  return ::cuda::std::ldexp((double) __x, __e);
}

// exp2

#if _CCCL_CHECK_BUILTIN(builtin_exp2) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_EXP2F(...) __builtin_exp2f(__VA_ARGS__)
#  define _CCCL_BUILTIN_EXP2(...)  __builtin_exp2(__VA_ARGS__)
#  define _CCCL_BUILTIN_EXP2L(...) __builtin_exp2l(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_exp2)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "exp2"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_EXP2F
#  undef _CCCL_BUILTIN_EXP2
#  undef _CCCL_BUILTIN_EXP2L
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float exp2(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_EXP2F
  return _CCCL_BUILTIN_EXP2F(__x);
#else // ^^^ _CCCL_BUILTIN_EXP2F ^^^ // vvv !_CCCL_BUILTIN_EXP2F vvv
  return ::exp2f(__x);
#endif // !_CCCL_BUILTIN_EXP2F
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float exp2f(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_EXP2F
  return _CCCL_BUILTIN_EXP2F(__x);
#else // ^^^ _CCCL_BUILTIN_EXP2F ^^^ // vvv !_CCCL_BUILTIN_EXP2F vvv
  return ::exp2f(__x);
#endif // !_CCCL_BUILTIN_EXP2F
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double exp2(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_EXP2
  return _CCCL_BUILTIN_EXP2(__x);
#else // ^^^ _CCCL_BUILTIN_EXP2 ^^^ // vvv !_CCCL_BUILTIN_EXP2 vvv
  return ::exp2(__x);
#endif // !_CCCL_BUILTIN_EXP2
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double exp2(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_EXP2L
  return _CCCL_BUILTIN_EXP2L(__x);
#  else // ^^^ _CCCL_BUILTIN_EXP2L ^^^ // vvv !_CCCL_BUILTIN_EXP2L vvv
  return ::exp2l(__x);
#  endif // !_CCCL_BUILTIN_EXP2L
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double exp2l(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_EXP2L
  return _CCCL_BUILTIN_EXP2L(__x);
#  else // ^^^ _CCCL_BUILTIN_EXP2L ^^^ // vvv !_CCCL_BUILTIN_EXP2L vvv
  return ::exp2l(__x);
#  endif // !_CCCL_BUILTIN_EXP2L
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp exp2(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hexp2(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::exp2f(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double exp2(_Integer __x) noexcept
{
  return ::cuda::std::exp2((double) __x);
}

// expm1

#if _CCCL_CHECK_BUILTIN(builtin_expm1) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_EXPM1F(...) __builtin_expm1f(__VA_ARGS__)
#  define _CCCL_BUILTIN_EXPM1(...)  __builtin_expm1(__VA_ARGS__)
#  define _CCCL_BUILTIN_EXPM1L(...) __builtin_expm1l(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_expm1)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "expm1"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_EXPM1F
#  undef _CCCL_BUILTIN_EXPM1
#  undef _CCCL_BUILTIN_EXPM1L
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float expm1(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_EXPM1F
  return _CCCL_BUILTIN_EXPM1F(__x);
#else // ^^^ _CCCL_BUILTIN_EXPM1F ^^^ // vvv !_CCCL_BUILTIN_EXPM1F vvv
  return ::expm1f(__x);
#endif // !_CCCL_BUILTIN_EXPM1F
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float expm1f(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_EXPM1F
  return _CCCL_BUILTIN_EXPM1F(__x);
#else // ^^^ _CCCL_BUILTIN_EXPM1F ^^^ // vvv !_CCCL_BUILTIN_EXPM1F vvv
  return ::expm1f(__x);
#endif // !_CCCL_BUILTIN_EXPM1F
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double expm1(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_EXPM1
  return _CCCL_BUILTIN_EXPM1(__x);
#else // ^^^ _CCCL_BUILTIN_EXPM1 ^^^ // vvv !_CCCL_BUILTIN_EXPM1 vvv
  return ::expm1(__x);
#endif // !_CCCL_BUILTIN_EXPM1
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double expm1(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_EXPM1L
  return _CCCL_BUILTIN_EXPM1L(__x);
#  else // ^^^ _CCCL_BUILTIN_EXPM1L ^^^ // vvv !_CCCL_BUILTIN_EXPM1L vvv
  return ::expm1l(__x);
#  endif // !_CCCL_BUILTIN_EXPM1L
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double expm1l(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_EXPM1L
  return _CCCL_BUILTIN_EXPM1L(__x);
#  else // ^^^ _CCCL_BUILTIN_EXPM1L ^^^ // vvv !_CCCL_BUILTIN_EXPM1L vvv
  return ::expm1l(__x);
#  endif // !_CCCL_BUILTIN_EXPM1L
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp expm1(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::expm1f(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double expm1(_Integer __x) noexcept
{
  return ::cuda::std::expm1((double) __x);
}

// scalbln

#if _CCCL_CHECK_BUILTIN(builtin_scalbln) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_SCALBLNF(...) __builtin_scalblnf(__VA_ARGS__)
#  define _CCCL_BUILTIN_SCALBLN(...)  __builtin_scalbln(__VA_ARGS__)
#  define _CCCL_BUILTIN_SCALBLNL(...) __builtin_scalblnl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_scalbln)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "scalblnf"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_SCALBLNF
#  undef _CCCL_BUILTIN_SCALBLN
#  undef _CCCL_BUILTIN_SCALBLNL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float scalbln(float __x, long __y) noexcept
{
#ifdef _CCCL_BUILTIN_SCALBLNF
  return _CCCL_BUILTIN_SCALBLNF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_SCALBLNF ^^^ // vvv !_CCCL_BUILTIN_SCALBLNF vvv
  return ::scalblnf(__x, __y);
#endif // !_CCCL_BUILTIN_SCALBLNF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float scalblnf(float __x, long __y) noexcept
{
#ifdef _CCCL_BUILTIN_SCALBLNF
  return _CCCL_BUILTIN_SCALBLNF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_SCALBLNF ^^^ // vvv !_CCCL_BUILTIN_SCALBLNF vvv
  return ::scalblnf(__x, __y);
#endif // !_CCCL_BUILTIN_SCALBLNF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double scalbln(double __x, long __y) noexcept
{
#ifdef _CCCL_BUILTIN_SCALBLN
  return _CCCL_BUILTIN_SCALBLN(__x, __y);
#else // ^^^ _CCCL_BUILTIN_SCALBLN ^^^ // vvv !_CCCL_BUILTIN_SCALBLN vvv
  return ::scalbln(__x, __y);
#endif // !_CCCL_BUILTIN_SCALBLN
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double scalbln(long double __x, long __y) noexcept
{
#  ifdef _CCCL_BUILTIN_SCALBLNL
  return _CCCL_BUILTIN_SCALBLNL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_SCALBLNL ^^^ // vvv !_CCCL_BUILTIN_SCALBLNL vvv
  return ::scalblnl(__x, __y);
#  endif // !_CCCL_BUILTIN_SCALBLNL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double scalblnl(long double __x, long __y) noexcept
{
#  ifdef _CCCL_BUILTIN_SCALBLNL
  return _CCCL_BUILTIN_SCALBLNL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_SCALBLNL ^^^ // vvv !_CCCL_BUILTIN_SCALBLNL vvv
  return ::scalblnl(__x, __y);
#  endif // !_CCCL_BUILTIN_SCALBLNL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp scalbln(_Tp __x, long __y) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::scalblnf(::cuda::std::__nvfp16_to_float(__x), __y));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double scalbln(_Integer __x, long __y) noexcept
{
  return ::cuda::std::scalbln((double) __x, __y);
}

// scalbn

#if _CCCL_CHECK_BUILTIN(builtin_scalbn) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_SCALBNF(...) __builtin_scalbnf(__VA_ARGS__)
#  define _CCCL_BUILTIN_SCALBN(...)  __builtin_scalbn(__VA_ARGS__)
#  define _CCCL_BUILTIN_SCALBNL(...) __builtin_scalbnl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_scalbn)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "scalbnf"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_SCALBNF
#  undef _CCCL_BUILTIN_SCALBN
#  undef _CCCL_BUILTIN_SCALBNL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float scalbn(float __x, int __y) noexcept
{
#ifdef _CCCL_BUILTIN_SCALBNF
  return _CCCL_BUILTIN_SCALBNF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_SCALBNF ^^^ // vvv !_CCCL_BUILTIN_SCALBNF vvv
  return ::scalbnf(__x, __y);
#endif // !_CCCL_BUILTIN_SCALBNF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float scalbnf(float __x, int __y) noexcept
{
#ifdef _CCCL_BUILTIN_SCALBNF
  return _CCCL_BUILTIN_SCALBNF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_SCALBNF ^^^ // vvv !_CCCL_BUILTIN_SCALBNF vvv
  return ::scalbnf(__x, __y);
#endif // !_CCCL_BUILTIN_SCALBNF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double scalbn(double __x, int __y) noexcept
{
#ifdef _CCCL_BUILTIN_SCALBN
  return _CCCL_BUILTIN_SCALBN(__x, __y);
#else // ^^^ _CCCL_BUILTIN_SCALBN ^^^ // vvv !_CCCL_BUILTIN_SCALBN vvv
  return ::scalbn(__x, __y);
#endif // !_CCCL_BUILTIN_SCALBN
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double scalbn(long double __x, int __y) noexcept
{
#  ifdef _CCCL_BUILTIN_SCALBNL
  return _CCCL_BUILTIN_SCALBNL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_SCALBNL ^^^ // vvv !_CCCL_BUILTIN_SCALBNL vvv
  return ::scalbnl(__x, __y);
#  endif // !_CCCL_BUILTIN_SCALBNL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double scalbnl(long double __x, int __y) noexcept
{
#  ifdef _CCCL_BUILTIN_SCALBNL
  return _CCCL_BUILTIN_SCALBNL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_SCALBNL ^^^ // vvv !_CCCL_BUILTIN_SCALBNL vvv
  return ::scalbnl(__x, __y);
#  endif // !_CCCL_BUILTIN_SCALBNL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp scalbn(_Tp __x, int __y) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::scalbnf(::cuda::std::__nvfp16_to_float(__x), __y));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double scalbn(_Integer __x, int __y) noexcept
{
  return ::cuda::std::scalbn((double) __x, __y);
}

//! @brief Returns 2 to the power of @c __exp, which must be the exponent of a normal number.
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr _Tp __constexpr_exp2(int __exp) noexcept
{
#if !_CCCL_HAS_CONSTEXPR_BIT_CAST()
  _CCCL_IF_CONSTEVAL_DEFAULT
  {
    const _Tp __radix = static_cast<_Tp>(numeric_limits<_Tp>::radix);
    _Tp __base        = __exp < 0 ? _Tp(1) / __radix : __radix;
    _Tp __result      = _Tp(1);
    for (int __i = __exp < 0 ? -__exp : __exp; __i > 0; __i >>= 1)
    {
      if (__i & 1)
      {
        __result *= __base;
      }
      if (__i > 1)
      { // a square that is not needed might overflow
        __base *= __base;
      }
    }
    return __result;
  }
  else
#endif // !_CCCL_HAS_CONSTEXPR_BIT_CAST()
  {
    constexpr auto __fmt = __fp_format_of_v<_Tp>;
    using _Storage       = __fp_storage_t<__fmt>;
    return ::cuda::std::__fp_from_storage<_Tp>(static_cast<_Storage>(
      (static_cast<_Storage>(__exp + __fp_exp_bias_v<__fmt>) << __fp_mant_nbits_v<__fmt>)
      | __fp_explicit_bit_mask_v<__fmt>));
  }
}

//! @brief Implements @c scalbn so that it can be evaluated in a constant expression.
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr _Tp __constexpr_scalbn(_Tp __x, int __exp) noexcept
{
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    _CCCL_CUDA_TARGET_IF(SIMT)
    {
      return ::cuda::std::scalbn(__x, __exp);
    }
  }
  else
  { // clang does not accept arithmetic on a NaN in a constant expression
    if (::cuda::std::isnan(__x))
    {
      return __x;
    }
  }

  if constexpr (is_integral_v<_Tp>)
  {
    return static_cast<_Tp>(::cuda::std::__constexpr_scalbn(static_cast<double>(__x), __exp));
  }
  else
  {
    constexpr auto __fmt = __fp_format_of_v<_Tp>;
    constexpr int __min  = __fp_exp_min_v<__fmt>;
    constexpr int __max  = __fp_exp_max_v<__fmt>;
    static_assert((2 * __min) + __max + __fp_digits_v<__fmt> + 2 <= 0 && (2 * __max) + __min > __fp_digits_v<__fmt>,
                  "The three factors must cover every exponent that does not overflow or underflow");

    // A product with a power of two is only rounded if it is subnormal. 2^__exp is therefore split into three normal
    // factors: 2^__last, which takes as much of __exp as it can, and 2^__half twice for the rest. 2^__last is applied
    // last: if an earlier product was rounded, it turns the result into zero, so no result is rounded twice.
    int __last       = ::cuda::std::clamp(__exp, __min + 1, __max - 1);
    const int __rest = ::cuda::std::clamp(__exp - __last, 2 * __min, 2 * __max);
    const int __half = __rest >> 1;
    __last += __rest & 1;
    const _Tp __factor = ::cuda::std::__constexpr_exp2<_Tp>(__half);
    return __x * __factor * __factor * ::cuda::std::__constexpr_exp2<_Tp>(__last);
  }
}

// pow

#if _CCCL_CHECK_BUILTIN(builtin_pow) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_POWF(...) __builtin_powf(__VA_ARGS__)
#  define _CCCL_BUILTIN_POW(...)  __builtin_pow(__VA_ARGS__)
#  define _CCCL_BUILTIN_POWL(...) __builtin_powl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_pow)

// clang-cuda fails with fatal error: error in backend: Undefined external symbol "pow"
#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_POWF
#  undef _CCCL_BUILTIN_POW
#  undef _CCCL_BUILTIN_POWL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float pow(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_POWF
  return _CCCL_BUILTIN_POWF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_POWF ^^^ // vvv !_CCCL_BUILTIN_POWF vvv
  return ::powf(__x, __y);
#endif // !_CCCL_BUILTIN_POWF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float powf(float __x, float __y) noexcept
{
#ifdef _CCCL_BUILTIN_POWF
  return _CCCL_BUILTIN_POWF(__x, __y);
#else // ^^^ _CCCL_BUILTIN_POWF ^^^ // vvv !_CCCL_BUILTIN_POWF vvv
  return ::powf(__x, __y);
#endif // !_CCCL_BUILTIN_POWF
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double pow(double __x, double __y) noexcept
{
#ifdef _CCCL_BUILTIN_POW
  return _CCCL_BUILTIN_POW(__x, __y);
#else // ^^^ _CCCL_BUILTIN_POW ^^^ // vvv !_CCCL_BUILTIN_POW vvv
  return ::pow(__x, __y);
#endif // !_CCCL_BUILTIN_POW
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double pow(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_POWL
  return _CCCL_BUILTIN_POWL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_POWL ^^^ // vvv !_CCCL_BUILTIN_POWL vvv
  return ::powl(__x, __y);
#  endif // !_CCCL_BUILTIN_POWL
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double powl(long double __x, long double __y) noexcept
{
#  ifdef _CCCL_BUILTIN_POWL
  return _CCCL_BUILTIN_POWL(__x, __y);
#  else // ^^^ _CCCL_BUILTIN_POWL ^^^ // vvv !_CCCL_BUILTIN_POWL vvv
  return ::powl(__x, __y);
#  endif // !_CCCL_BUILTIN_POWL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp pow(_Tp __x, _Tp __y) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(
    ::cuda::std::powf(::cuda::std::__nvfp16_to_float(__x), ::cuda::std::__nvfp16_to_float(__y)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _A1, class _A2, enable_if_t<is_arithmetic_v<_A1> && is_arithmetic_v<_A2>, int> = 0>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline __promote_t<_A1, _A2> pow(_A1 __x, _A2 __y) noexcept
{
  using __result_type = __promote_t<_A1, _A2>;
  static_assert(!(is_same_v<_A1, __result_type> && is_same_v<_A2, __result_type>) );
  return ::cuda::std::pow((__result_type) __x, (__result_type) __y);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___MATH_EXPONENTIAL_FUNCTIONS_H
