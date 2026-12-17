// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___CMATH_MIN_MAX_H
#define _CUDA_STD___CMATH_MIN_MAX_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__type_traits/is_floating_point.h>
#include <cuda/std/__cmath/flush_subnormal_to_zero.h>
#include <cuda/std/__cmath/is_ftz_enabled.h>
#include <cuda/std/__cmath/isnan.h>
#include <cuda/std/__cmath/signbit.h>
#include <cuda/std/__cmath/traits.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/comparable_int.h>
#include <cuda/std/__floating_point/device_fp128_functions.h>
#include <cuda/std/__floating_point/storage.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_extended_arithmetic.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/promote.h>
#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// Compute fmax or fmin with integer comparisons.
// -0 < +0 is preserved
// single NaN is ignored; two NaNs return a fixed quiet NaN
template <bool _IsMax, class _Tp>
[[nodiscard]] _CCCL_API constexpr _Tp __fmax_fmin_int(const _Tp __x, const _Tp __y) noexcept
{
  // A floating-point NaN check can prevent constant folding with -ftz=true.
  const auto __x_bits     = ::cuda::std::__fp_get_storage(__x);
  const auto __y_bits     = ::cuda::std::__fp_get_storage(__y);
  const bool __x_nan      = ::cuda::std::__isnan_storage(__x);
  const bool __y_nan      = ::cuda::std::__isnan_storage(__y);
  const bool __x_lt_y     = ::cuda::std::__fp_to_comparable_int(__x) < ::cuda::std::__fp_to_comparable_int(__y);
  const bool __pick_y     = __x_nan ? !__y_nan : (!__y_nan && __x_lt_y == _IsMax);
  const auto __result     = __pick_y ? __y_bits : __x_bits;
  const auto __quiet_bits = ::cuda::std::__fp_get_storage(::cuda::std::numeric_limits<_Tp>::quiet_NaN());
  return ::cuda::std::__fp_from_storage<_Tp>((__x_nan && __y_nan) ? __quiet_bits : __result);
}

// The functions of <cuda_fp16.h> and <cuda_bf16.h> are called unqualified, so that they are found by ADL on
// instantiation and this header does not need to include them.

// Before CTK 12.2, the host compares half and bfloat16 as float for both fmax and fmin.
// Select the original input because ADL cannot find the conversion back from float.

/***********************************************************************************************************************
 * fmax
 **********************************************************************************************************************/

template <class _Tp>
[[nodiscard]] _CCCL_API constexpr bool __fmax_select_y(const _Tp __x, const _Tp __y) noexcept
{
  if (::cuda::std::isnan(__x))
  {
    return true;
  }
  if (::cuda::std::isnan(__y))
  {
    return false;
  }
  // Ensure that -0 < +0 (even though they compare equal)
  const bool __x_negative = ::cuda::std::signbit(__x);
  if (__x_negative != ::cuda::std::signbit(__y))
  {
    return __x_negative;
  }
  return ::cuda::std::isless(__x, __y);
}

#if _CCCL_CUDA_COMPILATION()
// nvcc can fold fmax to the first operand for opposite signed zeros.
// Use integer comparisons for known inputs because inline PTX prevents constant folding.
[[nodiscard]] _CCCL_CONST _CCCL_TRIVIAL_DEVICE_API float
__fmax_device(const float __x, const float __y, const bool __ftz = ::cuda::std::__is_ftz_enabled()) noexcept
{
  if (_CCCL_IS_CONSTANT_P(__x) && _CCCL_IS_CONSTANT_P(__y))
  {
    const float __result = ::cuda::std::__fmax_fmin_int<true>(__x, __y);
    return __ftz ? ::cuda::std::__flush_subnormal_to_zero(__result) : __result;
  }

  float __result;
  if (__ftz)
  {
    asm("max.ftz.f32 %0, %1, %2;" : "=f"(__result) : "f"(__x), "f"(__y));
  }
  else
  {
    asm("max.f32 %0, %1, %2;" : "=f"(__result) : "f"(__x), "f"(__y));
  }
  return __result;
}

[[nodiscard]] _CCCL_CONST _CCCL_TRIVIAL_DEVICE_API double __fmax_device(const double __x, const double __y) noexcept
{
  if (_CCCL_IS_CONSTANT_P(__x) && _CCCL_IS_CONSTANT_P(__y))
  {
    return ::cuda::std::__fmax_fmin_int<true>(__x, __y);
  }

  double __result;
  asm("max.f64 %0, %1, %2;" : "=d"(__result) : "d"(__x), "d"(__y));
  return __result;
}

#  if _CCCL_HAS_NVBF16()
// Before SM80, __hmax requires many instructions. Disable FTZ to preserve bfloat16 subnormals.
// max.f32 returns an input or the canonical NaN, so the upper 16 bits contain the exact bfloat16 result.
template <class _Tp>
[[nodiscard]] _CCCL_TRIVIAL_DEVICE_API _Tp __fmax_bf16_pre_sm80(const _Tp __x, const _Tp __y) noexcept
{
  const float __result =
    ::cuda::std::__fmax_device(__bfloat162float(__x), __bfloat162float(__y), false); // NOLINT(cccl-avoid-adl)
  return ::cuda::std::__fp_from_storage<_Tp>(static_cast<uint16_t>(::__float_as_uint(__result) >> 16));
}
#  endif // _CCCL_HAS_NVBF16()
#endif // _CCCL_CUDA_COMPILATION()

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_extended_arithmetic_v<_Tp>)
[[nodiscard]] _CCCL_API constexpr conditional_t<is_integral_v<_Tp>, double, _Tp>
fmax(const _Tp __x, const _Tp __y) noexcept
{
  // There are intentional ADL shenanigans happening here, so we must not qualify these calls.
  //
  // NOLINTBEGIN(cccl-avoid-adl)
#if _CCCL_HAS_NVFP16()
  // The half and bfloat16 branches can become identical under some CUDA Toolkit versions.
  // NOLINTBEGIN(bugprone-branch-clone)
  if constexpr (is_same_v<_Tp, ::__half>)
  {
#  if _CCCL_CTK_AT_LEAST(12, 2)
    return __hmax(__x, __y);
#  else // ^^^ _CCCL_CTK_AT_LEAST(12, 2) ^^^ / vvv !_CCCL_CTK_AT_LEAST(12, 2) vvv
    NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                      (return __hmax(__x, __y);),
                      (return ::cuda::std::__fmax_select_y(__half2float(__x), __half2float(__y)) ? __y : __x;))
#  endif // !_CCCL_CTK_AT_LEAST(12, 2)
  }
  // NOLINTEND(bugprone-branch-clone)
  else
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
    if constexpr (is_same_v<_Tp, ::__nv_bfloat16>)
  {
#  if _CCCL_CTK_AT_LEAST(12, 2)
    NV_DISPATCH_TARGET(
      NV_PROVIDES_SM_80,
      (return __hmax(__x, __y);),
      NV_IS_DEVICE,
      (return ::cuda::std::__fmax_bf16_pre_sm80(__x, __y);),
      NV_IS_HOST,
      (return __hmax(__x, __y);))
#  else // ^^^ _CCCL_CTK_AT_LEAST(12, 2) ^^^ / vvv !_CCCL_CTK_AT_LEAST(12, 2) vvv
    NV_DISPATCH_TARGET(
      NV_PROVIDES_SM_80,
      (return __hmax(__x, __y);),
      NV_IS_DEVICE,
      (return ::cuda::std::__fmax_bf16_pre_sm80(__x, __y);),
      NV_IS_HOST,
      (return ::cuda::std::__fmax_select_y(__bfloat162float(__x), __bfloat162float(__y)) ? __y : __x;))
#  endif // !_CCCL_CTK_AT_LEAST(12, 2)
  }
  else
#endif // _CCCL_HAS_NVBF16()
    if constexpr (is_integral_v<_Tp>)
    {
      return static_cast<double>(__x < __y ? __y : __x);
    }
    else
    {
      _CCCL_IF_NOT_CONSTEVAL_DEFAULT
      {
#if _CCCL_HAS_FLOAT128()
        if constexpr (is_same_v<_Tp, __float128>)
        {
          _CCCL_IF_NVVM_LATEST_TARGET(return ::__nv_fp128_fmax(__x, __y);)
        }
#endif // _CCCL_HAS_FLOAT128()
        if constexpr (is_same_v<_Tp, double>)
        {
          _CCCL_DISPATCH_SLOW_FP64_TARGET(return ::cuda::std::__fmax_fmin_int<true>(__x, __y);)
        }
#if _CCCL_CUDA_COMPILATION()
        if constexpr (is_same_v<_Tp, float> || is_same_v<_Tp, double>)
        {
          _CCCL_CUDA_TARGET_IF(SIMT) // Inline PTX is unavailable in tile code.
          {
            NV_IF_TARGET(NV_IS_DEVICE, (return ::cuda::std::__fmax_device(__x, __y);))
          }
        }
#endif // _CCCL_CUDA_COMPILATION()
      }
      return ::cuda::std::__fmax_select_y(__x, __y) ? __y : __x;
    }
  // NOLINTEND(cccl-avoid-adl)
}

[[nodiscard]] _CCCL_API constexpr float fmaxf(const float __x, const float __y) noexcept
{
  return ::cuda::std::fmax(__x, __y);
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API constexpr long double fmaxl(const long double __x, const long double __y) noexcept
{
  return ::cuda::std::fmax(__x, __y);
}
#endif // _CCCL_HAS_LONG_DOUBLE()

_CCCL_TEMPLATE(class _Tp, class _Up)
_CCCL_REQUIRES(::cuda::is_floating_point_v<_Tp> _CCCL_AND ::cuda::is_floating_point_v<_Up>)
[[nodiscard]] _CCCL_API constexpr auto fmax(const _Tp __x, const _Up __y) noexcept
{
  using __result_type _CCCL_NODEBUG = __promote_t<_Tp, _Up>;
  static_assert(!(is_same_v<_Tp, __result_type> && is_same_v<_Up, __result_type>) );
  return ::cuda::std::fmax(static_cast<__result_type>(__x), static_cast<__result_type>(__y));
}

/***********************************************************************************************************************
 * fmin
 **********************************************************************************************************************/

template <class _Tp>
[[nodiscard]] _CCCL_API constexpr bool __fmin_select_y(const _Tp __x, const _Tp __y) noexcept
{
  if (::cuda::std::isnan(__x))
  {
    return true;
  }
  if (::cuda::std::isnan(__y))
  {
    return false;
  }
  // Order -0 below +0 even though they compare equal.
  const bool __x_negative = ::cuda::std::signbit(__x);
  if (__x_negative != ::cuda::std::signbit(__y))
  {
    return !__x_negative;
  }
  return ::cuda::std::isgreater(__x, __y);
}

#if _CCCL_CUDA_COMPILATION()
// nvcc can fold fmin to the first operand for opposite signed zeros.
// Use integer comparisons for known inputs because inline PTX prevents constant folding.
[[nodiscard]] _CCCL_CONST _CCCL_TRIVIAL_DEVICE_API float
__fmin_device(const float __x, const float __y, const bool __ftz = ::cuda::std::__is_ftz_enabled()) noexcept
{
  if (_CCCL_IS_CONSTANT_P(__x) && _CCCL_IS_CONSTANT_P(__y))
  {
    const float __result = ::cuda::std::__fmax_fmin_int<false>(__x, __y);
    return __ftz ? ::cuda::std::__flush_subnormal_to_zero(__result) : __result;
  }

  float __result;
  if (__ftz)
  {
    asm("min.ftz.f32 %0, %1, %2;" : "=f"(__result) : "f"(__x), "f"(__y));
  }
  else
  {
    asm("min.f32 %0, %1, %2;" : "=f"(__result) : "f"(__x), "f"(__y));
  }
  return __result;
}

[[nodiscard]] _CCCL_CONST _CCCL_TRIVIAL_DEVICE_API double __fmin_device(const double __x, const double __y) noexcept
{
  if (_CCCL_IS_CONSTANT_P(__x) && _CCCL_IS_CONSTANT_P(__y))
  {
    return ::cuda::std::__fmax_fmin_int<false>(__x, __y);
  }

  double __result;
  asm("min.f64 %0, %1, %2;" : "=d"(__result) : "d"(__x), "d"(__y));
  return __result;
}

#  if _CCCL_HAS_NVBF16()
// Before SM80, __hmin requires many instructions. Disable FTZ to preserve bfloat16 subnormals.
// min.f32 returns an input or the canonical NaN, so the upper 16 bits contain the exact bfloat16 result.
template <class _Tp>
[[nodiscard]] _CCCL_TRIVIAL_DEVICE_API _Tp __fmin_bf16_pre_sm80(const _Tp __x, const _Tp __y) noexcept
{
  const float __result =
    ::cuda::std::__fmin_device(__bfloat162float(__x), __bfloat162float(__y), false); // NOLINT(cccl-avoid-adl)
  return ::cuda::std::__fp_from_storage<_Tp>(static_cast<uint16_t>(::__float_as_uint(__result) >> 16));
}
#  endif // _CCCL_HAS_NVBF16()
#endif // _CCCL_CUDA_COMPILATION()

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_extended_arithmetic_v<_Tp>)
[[nodiscard]] _CCCL_API constexpr conditional_t<is_integral_v<_Tp>, double, _Tp>
fmin(const _Tp __x, const _Tp __y) noexcept
{
  // There are intentional ADL shenanigans happening here, so we must not qualify these calls.
  //
  // NOLINTBEGIN(cccl-avoid-adl)
#if _CCCL_HAS_NVFP16()
  // The half and bfloat16 branches can become identical under some CUDA Toolkit versions.
  // NOLINTBEGIN(bugprone-branch-clone)
  if constexpr (is_same_v<_Tp, ::__half>)
  {
#  if _CCCL_CTK_AT_LEAST(12, 2)
    return __hmin(__x, __y);
#  else // ^^^ _CCCL_CTK_AT_LEAST(12, 2) ^^^ / vvv !_CCCL_CTK_AT_LEAST(12, 2) vvv
    NV_IF_ELSE_TARGET(NV_IS_DEVICE,
                      (return __hmin(__x, __y);),
                      (return ::cuda::std::__fmin_select_y(__half2float(__x), __half2float(__y)) ? __y : __x;))
#  endif // !_CCCL_CTK_AT_LEAST(12, 2)
  }
  // NOLINTEND(bugprone-branch-clone)
  else
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
    if constexpr (is_same_v<_Tp, ::__nv_bfloat16>)
  {
#  if _CCCL_CTK_AT_LEAST(12, 2)
    NV_DISPATCH_TARGET(
      NV_PROVIDES_SM_80,
      (return __hmin(__x, __y);),
      NV_IS_DEVICE,
      (return ::cuda::std::__fmin_bf16_pre_sm80(__x, __y);),
      NV_IS_HOST,
      (return __hmin(__x, __y);))
#  else // ^^^ _CCCL_CTK_AT_LEAST(12, 2) ^^^ / vvv !_CCCL_CTK_AT_LEAST(12, 2) vvv
    NV_DISPATCH_TARGET(
      NV_PROVIDES_SM_80,
      (return __hmin(__x, __y);),
      NV_IS_DEVICE,
      (return ::cuda::std::__fmin_bf16_pre_sm80(__x, __y);),
      NV_IS_HOST,
      (return ::cuda::std::__fmin_select_y(__bfloat162float(__x), __bfloat162float(__y)) ? __y : __x;))
#  endif // !_CCCL_CTK_AT_LEAST(12, 2)
  }
  else
#endif // _CCCL_HAS_NVBF16()
    if constexpr (is_integral_v<_Tp>)
    {
      return static_cast<double>(__y < __x ? __y : __x);
    }
    else
    {
      _CCCL_IF_NOT_CONSTEVAL_DEFAULT
      {
#if _CCCL_HAS_FLOAT128()
        if constexpr (is_same_v<_Tp, __float128>)
        {
          _CCCL_IF_NVVM_LATEST_TARGET(return ::__nv_fp128_fmin(__x, __y);)
        }
#endif // _CCCL_HAS_FLOAT128()
        if constexpr (is_same_v<_Tp, double>)
        {
          _CCCL_DISPATCH_SLOW_FP64_TARGET(return ::cuda::std::__fmax_fmin_int<false>(__x, __y);)
        }
#if _CCCL_CUDA_COMPILATION()
        if constexpr (is_same_v<_Tp, float> || is_same_v<_Tp, double>)
        {
          _CCCL_CUDA_TARGET_IF(SIMT) // Inline PTX is unavailable in tile code.
          {
            NV_IF_TARGET(NV_IS_DEVICE, (return ::cuda::std::__fmin_device(__x, __y);))
          }
        }
#endif // _CCCL_CUDA_COMPILATION()
      }
      return ::cuda::std::__fmin_select_y(__x, __y) ? __y : __x;
    }
  // NOLINTEND(cccl-avoid-adl)
}

[[nodiscard]] _CCCL_API constexpr float fminf(const float __x, const float __y) noexcept
{
  return ::cuda::std::fmin(__x, __y);
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_API constexpr long double fminl(const long double __x, const long double __y) noexcept
{
  return ::cuda::std::fmin(__x, __y);
}
#endif // _CCCL_HAS_LONG_DOUBLE()

_CCCL_TEMPLATE(class _Tp, class _Up)
_CCCL_REQUIRES(::cuda::is_floating_point_v<_Tp> _CCCL_AND ::cuda::is_floating_point_v<_Up>)
[[nodiscard]] _CCCL_API constexpr auto fmin(const _Tp __x, const _Up __y) noexcept
{
  using __result_type _CCCL_NODEBUG = __promote_t<_Tp, _Up>;
  static_assert(!(is_same_v<_Tp, __result_type> && is_same_v<_Up, __result_type>) );
  return ::cuda::std::fmin(static_cast<__result_type>(__x), static_cast<__result_type>(__y));
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___CMATH_MIN_MAX_H
