//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_ISFINITE_H
#define _CUDA_STD___CMATH_ISFINITE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__bit/bit_cast.h> // IWYU pragma: keep
#include <cuda/std/__cmath/isinf.h>
#include <cuda/std/__cmath/isnan.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/fp.h>
#include <cuda/std/__host_stdlib/math.h>
#include <cuda/std/__type_traits/is_extended_floating_point.h>
#include <cuda/std/__type_traits/is_floating_point.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if _CCCL_CHECK_BUILTIN(builtin_isfinite) || _CCCL_COMPILER(GCC) || _CCCL_CUDA_COMPILER(NVRTC, >, 12, 2)
#  define _CCCL_BUILTIN_ISFINITE(...) __builtin_isfinite(__VA_ARGS__)
#endif // _CCCL_CHECK_BUILTIN(isfinite)

template <class _Tp>
[[nodiscard]] _CCCL_API constexpr bool __isfinite_impl(_Tp __x) noexcept
{
  static_assert(is_floating_point_v<_Tp> || __is_extended_floating_point_v<_Tp>,
                "Only floating-point types are supported");
  if constexpr (is_floating_point_v<_Tp>)
  {
    _CCCL_IF_NOT_CONSTEVAL_DEFAULT
    {
      _CCCL_CUDA_TARGET_IF(SIMT) // nvbug6077402: error: "call to non-tile function not supported!"
      {
        return ::isfinite(__x);
      }
    }
  }
  return !::cuda::std::isnan(__x) && !::cuda::std::isinf(__x);
}

[[nodiscard]] _CCCL_API constexpr bool isfinite(float __x) noexcept
{
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    _CCCL_CUDA_TARGET_IF(TILE) // nvbug6077402: Cannot invoke non-tile function '__builtin_isfinite' from tile code
    {
      return (::cuda::std::__fp_get_storage(__x) & __fp_exp_mask_of_v<float>) != __fp_exp_mask_of_v<float>;
    }
  }
#ifdef _CCCL_BUILTIN_ISFINITE
  return _CCCL_BUILTIN_ISFINITE(__x);
#else // ^^^ _CCCL_BUILTIN_ISFINITE ^^^ / vvv !_CCCL_BUILTIN_ISFINITE vvv
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    _CCCL_CUDA_TARGET_IF(SIMT) // nvbug6077402: error: "call to non-tile function not supported!"
    {
      return ::isfinite(__x);
    }
  }
#  if _CCCL_HAS_CONSTEXPR_BIT_CAST()
  return (::cuda::std::__fp_get_storage(__x) & __fp_exp_mask_of_v<float>) != __fp_exp_mask_of_v<float>;
#  else // ^^^ _CCCL_HAS_CONSTEXPR_BIT_CAST() ^^^ / vvv !_CCCL_HAS_CONSTEXPR_BIT_CAST() vvv
  return ::cuda::std::__isfinite_impl(__x);
#  endif // ^^^ !_CCCL_HAS_CONSTEXPR_BIT_CAST() ^^^
#endif // ^^^ !_CCCL_BUILTIN_ISFINITE ^^^
}

[[nodiscard]] _CCCL_API constexpr bool __isfinite_storage(double __x) noexcept
{
  auto __storage = ::cuda::std::__fp_get_storage(__x); // NOLINT(misc-const-correctness) asm output operand
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    _CCCL_CUDA_TARGET_IF(SIMT) // asm statement is unsupported in tile code
    {
      // See __isinf_storage
      NV_IF_TARGET(NV_PROVIDES_SM_100, ([&] {
                     asm("mov.b64 %0, %0;" : "+l"(__storage));
                   }();))
    }
  }
  return (__storage & __fp_exp_mask_of_v<double>) != __fp_exp_mask_of_v<double>;
}

[[nodiscard]] _CCCL_API constexpr bool isfinite(double __x) noexcept
{
  // See isnan(double): use an integer comparison on GPUs with slow FP64
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    _CCCL_DISPATCH_SLOW_FP64_TARGET(return ::cuda::std::__isfinite_storage(__x);)
    _CCCL_CUDA_TARGET_IF(TILE) // See isfinite(float)
    {
      return ::cuda::std::__isfinite_storage(__x);
    }
  }
#ifdef _CCCL_BUILTIN_ISFINITE
  return _CCCL_BUILTIN_ISFINITE(__x);
#else // ^^^ _CCCL_BUILTIN_ISFINITE ^^^ / vvv !_CCCL_BUILTIN_ISFINITE vvv
  _CCCL_IF_NOT_CONSTEVAL_DEFAULT
  {
    _CCCL_CUDA_TARGET_IF(SIMT) // nvbug6077402: error: "call to non-tile function not supported!"
    {
      return ::isfinite(__x);
    }
  }
#  if _CCCL_HAS_CONSTEXPR_BIT_CAST()
  return (::cuda::std::__fp_get_storage(__x) & __fp_exp_mask_of_v<double>) != __fp_exp_mask_of_v<double>;
#  else // ^^^ _CCCL_HAS_CONSTEXPR_BIT_CAST() ^^^ / vvv !_CCCL_HAS_CONSTEXPR_BIT_CAST() vvv
  return ::cuda::std::__isfinite_impl(__x);
#  endif // ^^^ !_CCCL_HAS_CONSTEXPR_BIT_CAST() ^^^
#endif // ^^^ !_CCCL_BUILTIN_ISFINITE ^^^
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API constexpr bool isfinite(long double __x) noexcept
{
#  ifdef _CCCL_BUILTIN_ISFINITE
  return _CCCL_BUILTIN_ISFINITE(__x);
#  else
  return ::cuda::std::__isfinite_impl(__x);
#  endif // defined(_CCCL_BUILTIN_ISFINITE)
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _CCCL_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __half>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp __x) noexcept
{
  return (::cuda::std::__fp_get_storage(__x) & __fp_exp_mask_of_v<__half>) != __fp_exp_mask_of_v<__half>;
}
#endif // _CCCL_HAS_NVFP16()

#if _CCCL_HAS_NVBF16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_bfloat16>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp __x) noexcept
{
  return (::cuda::std::__fp_get_storage(__x) & __fp_exp_mask_of_v<__nv_bfloat16>) != __fp_exp_mask_of_v<__nv_bfloat16>;
}
#endif // _CCCL_HAS_NVBF16()

#if _CCCL_HAS_NVFP8_E4M3()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_fp8_e4m3>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp __x) noexcept
{
  return (__x.__x & __fp_exp_mant_mask_of_v<__nv_fp8_e4m3>) != __fp_exp_mant_mask_of_v<__nv_fp8_e4m3>;
}
#endif // _CCCL_HAS_NVFP8_E4M3()

#if _CCCL_HAS_NVFP8_E5M2()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_fp8_e5m2>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp __x) noexcept
{
  return (__x.__x & __fp_exp_mask_of_v<__nv_fp8_e5m2>) != __fp_exp_mask_of_v<__nv_fp8_e5m2>;
}
#endif // _CCCL_HAS_NVFP8_E5M2()

#if _CCCL_HAS_NVFP8_UE5M3()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_fp8_ue5m3>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp __x) noexcept
{
  return __x.__x != __fp_exp_mant_mask_of_v<__nv_fp8_ue5m3>;
}
#endif // _CCCL_HAS_NVFP8_UE5M3()

#if _CCCL_HAS_NVFP8_E8M0()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_fp8_e8m0>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp __x) noexcept
{
  return __x.__x != __fp_exp_mask_of_v<__nv_fp8_e8m0>;
}
#endif // _CCCL_HAS_NVFP8_E8M0()

#if _CCCL_HAS_NVFP6_E2M3()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_fp6_e2m3>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp) noexcept
{
  return true;
}
#endif // _CCCL_HAS_NVFP6_E2M3()

#if _CCCL_HAS_NVFP6_E3M2()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_fp6_e3m2>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp) noexcept
{
  return true;
}
#endif // _CCCL_HAS_NVFP6_E3M2()

#if _CCCL_HAS_NVFP4_E2M1()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_same_v<_Tp, __nv_fp4_e2m1>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp) noexcept
{
  return true;
}
#endif // _CCCL_HAS_NVFP4_E2M1()

#if _CCCL_HAS_FLOAT128()
[[nodiscard]] _CCCL_API constexpr bool isfinite(__float128 __x) noexcept
{
  return ::cuda::std::__isfinite_impl(__x);
}
#endif // _CCCL_HAS_FLOAT128()

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_integral_v<_Tp>)
[[nodiscard]] _CCCL_API constexpr bool isfinite(_Tp) noexcept
{
  return true;
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_ISFINITE_H
