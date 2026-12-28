// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_TRIGONOMETRIC_FUNCTIONS_H
#define _CUDA_STD___CMATH_TRIGONOMETRIC_FUNCTIONS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__floating_point/storage.h>
#include <cuda/std/__host_stdlib/math.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// cos

#if _CCCL_CHECK_BUILTIN(builtin_cos) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_COSF(...) __builtin_cosf(__VA_ARGS__)
#  define _CCCL_BUILTIN_COS(...)  __builtin_cos(__VA_ARGS__)
#  define _CCCL_BUILTIN_COSL(...) __builtin_cosl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_cos)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_COSF
#  undef _CCCL_BUILTIN_COS
#  undef _CCCL_BUILTIN_COSL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float cos(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_COSF
  return _CCCL_BUILTIN_COSF(__x);
#else // ^^^ _CCCL_BUILTIN_COSF ^^^ / vvv !_CCCL_BUILTIN_COSF vvv
  return ::cosf(__x);
#endif // !_CCCL_BUILTIN_COSF
}

[[nodiscard]] _CCCL_API inline float cosf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_COSF
  return _CCCL_BUILTIN_COSF(__x);
#else // ^^^ _CCCL_BUILTIN_COSF ^^^ / vvv !_CCCL_BUILTIN_COSF vvv
  return ::cosf(__x);
#endif // !_CCCL_BUILTIN_COSF
}

[[nodiscard]] _CCCL_API inline double cos(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_COS
  return _CCCL_BUILTIN_COS(__x);
#else // ^^^ _CCCL_BUILTIN_COS ^^^ / vvv !_CCCL_BUILTIN_COS vvv
  return ::cos(__x);
#endif // !_CCCL_BUILTIN_COS
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double cos(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_COSL
  return _CCCL_BUILTIN_COSL(__x);
#  else // ^^^ _CCCL_BUILTIN_COSL ^^^ / vvv !_CCCL_BUILTIN_COSL vvv
  return ::cosl(__x);
#  endif // !_CCCL_BUILTIN_COSL
}

[[nodiscard]] _CCCL_API inline long double cosl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_COSL
  return _CCCL_BUILTIN_COSL(__x);
#  else // ^^^ _CCCL_BUILTIN_COSL ^^^ / vvv !_CCCL_BUILTIN_COSL vvv
  return ::cosl(__x);
#  endif // !_CCCL_BUILTIN_COSL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

// The functions of <cuda_fp16.h> and <cuda_bf16.h> are called unqualified, which defers their lookup until the user
// has included those headers. See <cuda/std/__floating_point/nvfp16.h>.
#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __half>)
[[nodiscard]] _CCCL_API _Tp cos(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_53, (return hcos(__x);), ({ // NOLINT(cccl-avoid-adl)
                      float __xf      = ::cuda::std::__nvfp16_to_float(__x);
                      __xf            = ::cuda::std::cosf(__xf);
                      auto __ret_repr = ::cuda::std::__fp_get_storage(__float2half_rn(__fp_adl_arg<float, _Tp>{__xf}));

                      const auto __repr = ::cuda::std::__fp_get_storage(__x);
                      switch (__repr)
                      {
                        case 11132:
                        case 43900:
                          __ret_repr += 1;
                          break;

                        default:;
                      }

                      return ::cuda::std::__fp_from_storage<_Tp>(__ret_repr);
                    }))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_bfloat16>)
[[nodiscard]] _CCCL_API _Tp cos(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hcos(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::cosf(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double cos(_Integer __x) noexcept
{
  return ::cuda::std::cos((double) __x);
}

// sin

#if _CCCL_CHECK_BUILTIN(builtin_sin) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_SINF(...) __builtin_sinf(__VA_ARGS__)
#  define _CCCL_BUILTIN_SIN(...)  __builtin_sin(__VA_ARGS__)
#  define _CCCL_BUILTIN_SINL(...) __builtin_sinl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_sin)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_SINF
#  undef _CCCL_BUILTIN_SIN
#  undef _CCCL_BUILTIN_SINL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float sin(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_SINF
  return _CCCL_BUILTIN_SINF(__x);
#else // ^^^ _CCCL_BUILTIN_SINF ^^^ / vvv !_CCCL_BUILTIN_SINF vvv
  return ::sinf(__x);
#endif // !_CCCL_BUILTIN_SINF
}

[[nodiscard]] _CCCL_API inline float sinf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_SINF
  return _CCCL_BUILTIN_SINF(__x);
#else // ^^^ _CCCL_BUILTIN_SINF ^^^ / vvv !_CCCL_BUILTIN_SINF vvv
  return ::sinf(__x);
#endif // !_CCCL_BUILTIN_SINF
}

[[nodiscard]] _CCCL_API inline double sin(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_SIN
  return _CCCL_BUILTIN_SIN(__x);
#else // ^^^ _CCCL_BUILTIN_SIN ^^^ / vvv !_CCCL_BUILTIN_SIN vvv
  return ::sin(__x);
#endif // !_CCCL_BUILTIN_SIN
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double sin(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_SINL
  return _CCCL_BUILTIN_SINL(__x);
#  else // ^^^ _CCCL_BUILTIN_SINL ^^^ / vvv !_CCCL_BUILTIN_SINL vvv
  return ::sinl(__x);
#  endif // !_CCCL_BUILTIN_SINL
}

[[nodiscard]] _CCCL_API inline long double sinl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_SINL
  return _CCCL_BUILTIN_SINL(__x);
#  else // ^^^ _CCCL_BUILTIN_SINL ^^^ / vvv !_CCCL_BUILTIN_SINL vvv
  return ::sinl(__x);
#  endif // !_CCCL_BUILTIN_SINL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __half>)
[[nodiscard]] _CCCL_API _Tp sin(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_53, (return hsin(__x);), ({ // NOLINT(cccl-avoid-adl)
                      float __xf      = ::cuda::std::__nvfp16_to_float(__x);
                      __xf            = ::cuda::std::sinf(__xf);
                      auto __ret_repr = ::cuda::std::__fp_get_storage(__float2half_rn(__fp_adl_arg<float, _Tp>{__xf}));

                      const auto __repr = ::cuda::std::__fp_get_storage(__x);
                      switch (__repr)
                      {
                        case 12979:
                        case 45747:
                          __ret_repr += 1;
                          break;

                        case 23728:
                        case 56496:
                          __ret_repr -= 1;
                          break;

                        default:;
                      }

                      return ::cuda::std::__fp_from_storage<_Tp>(__ret_repr);
                    }))
}
#endif // _LIBCUDACXX_HAS_NVFP16()

#if _LIBCUDACXX_HAS_NVBF16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_bfloat16>)
[[nodiscard]] _CCCL_API _Tp sin(_Tp __x) noexcept
{
  NV_IF_ELSE_TARGET(
    NV_IS_DEVICE,
    (return hsin(__x);), // NOLINT(cccl-avoid-adl)
    (return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::sinf(::cuda::std::__nvfp16_to_float(__x)));))
}
#endif // _LIBCUDACXX_HAS_NVBF16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double sin(_Integer __x) noexcept
{
  return ::cuda::std::sin((double) __x);
}

// tan

#if _CCCL_CHECK_BUILTIN(builtin_tan) || _CCCL_COMPILER(GCC)
#  define _CCCL_BUILTIN_TANF(...) __builtin_tanf(__VA_ARGS__)
#  define _CCCL_BUILTIN_TAN(...)  __builtin_tan(__VA_ARGS__)
#  define _CCCL_BUILTIN_TANL(...) __builtin_tanl(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(builtin_tan)

#if _CCCL_CUDA_COMPILER(CLANG)
#  undef _CCCL_BUILTIN_TANF
#  undef _CCCL_BUILTIN_TAN
#  undef _CCCL_BUILTIN_TANL
#endif // _CCCL_CUDA_COMPILER(CLANG)

[[nodiscard]] _CCCL_API inline float tan(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_TANF
  return _CCCL_BUILTIN_TANF(__x);
#else // ^^^ _CCCL_BUILTIN_TANF ^^^ / vvv !_CCCL_BUILTIN_TANF vvv
  return ::tanf(__x);
#endif // !_CCCL_BUILTIN_TANF
}

[[nodiscard]] _CCCL_API inline float tanf(float __x) noexcept
{
#ifdef _CCCL_BUILTIN_TANF
  return _CCCL_BUILTIN_TANF(__x);
#else // ^^^ _CCCL_BUILTIN_TANF ^^^ / vvv !_CCCL_BUILTIN_TANF vvv
  return ::tanf(__x);
#endif // !_CCCL_BUILTIN_TANF
}

[[nodiscard]] _CCCL_API inline double tan(double __x) noexcept
{
#ifdef _CCCL_BUILTIN_TAN
  return _CCCL_BUILTIN_TAN(__x);
#else // ^^^ _CCCL_BUILTIN_TAN ^^^ / vvv !_CCCL_BUILTIN_TAN vvv
  return ::tan(__x);
#endif // !_CCCL_BUILTIN_TAN
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API inline long double tan(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_TANL
  return _CCCL_BUILTIN_TANL(__x);
#  else // ^^^ _CCCL_BUILTIN_TANL ^^^ / vvv !_CCCL_BUILTIN_TANL vvv
  return ::tanl(__x);
#  endif // !_CCCL_BUILTIN_TANL
}

[[nodiscard]] _CCCL_API inline long double tanl(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_TANL
  return _CCCL_BUILTIN_TANL(__x);
#  else // ^^^ _CCCL_BUILTIN_TANL ^^^ / vvv !_CCCL_BUILTIN_TANL vvv
  return ::tanl(__x);
#  endif // !_CCCL_BUILTIN_TANL
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_API _Tp tan(_Tp __x) noexcept
{
  return ::cuda::std::__nvfp16_from_float<_Tp>(::cuda::std::tanf(::cuda::std::__nvfp16_to_float(__x)));
}
#endif // _LIBCUDACXX_HAS_NVFP16()

template <class _Integer, enable_if_t<is_integral_v<_Integer>, int> = 0>
[[nodiscard]] _CCCL_API inline double tan(_Integer __x) noexcept
{
  return ::cuda::std::tan((double) __x);
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_TRIGONOMETRIC_FUNCTIONS_H
