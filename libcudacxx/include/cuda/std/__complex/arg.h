//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___COMPLEX_ARG_H
#define _CUDA_STD___COMPLEX_ARG_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cmath/inverse_trigonometric_functions.h>
#include <cuda/std/__complex/complex.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__floating_point/nvfp16.h>
#include <cuda/std/__type_traits/is_integral.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// arg

template <class _Tp>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline _Tp arg(const complex<_Tp>& __c) noexcept
{
  return ::cuda::std::atan2(__c.imag(), __c.real());
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline float arg(float __re) noexcept
{
  return ::cuda::std::atan2f(0.F, __re);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API inline double arg(double __re) noexcept
{
  return ::cuda::std::atan2(0.0, __re);
}

#if _CCCL_HAS_LONG_DOUBLE()
[[nodiscard]] _CCCL_HOST_DEVICE_API inline long double arg(long double __re) noexcept
{
  return ::cuda::std::atan2l(0.L, __re);
}
#endif // _CCCL_HAS_LONG_DOUBLE()

#if _LIBCUDACXX_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API _Tp arg(_Tp __re) noexcept
{
  return ::cuda::std::atan2(::cuda::std::__nvfp16_from_float<_Tp>(0.0f), __re);
}
#endif // _LIBCUDACXX_HAS_NVFP16()

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(is_integral_v<_Tp>)
[[nodiscard]] _CCCL_HOST_DEVICE_API inline double arg(_Tp __re) noexcept
{
  // integrals need to be promoted to double
  return ::cuda::std::arg(static_cast<double>(__re));
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___COMPLEX_MATH_H
