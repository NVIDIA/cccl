//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___SIMD_MATH_MIN_MAX_H
#define _CUDA_STD___SIMD_MATH_MIN_MAX_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cmath/fdim.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__simd/math/common.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_SIMD

_CCCL_SIMD_MATH_BINARY_GENERATOR(fdim, fdim);
_CCCL_SIMD_MATH_BINARY_FUNCTION(fdim, fdim, )

_CCCL_TEMPLATE(typename _Vp0, typename _Vp1)
_CCCL_REQUIRES(__is_simd_math_v<__simd_math_result_t<_Vp0, _Vp1>, _Vp0, _Vp1>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto fmin(const _Vp0& __x, const _Vp1& __y) noexcept
{
  using _Result = __simd_math_result_t<_Vp0, _Vp1>;
  return __simd_fmin_impl(_Result{__x}, _Result{__y}); // NOLINT(cccl-avoid-adl)
}

_CCCL_TEMPLATE(typename _Vp0, typename _Vp1)
_CCCL_REQUIRES(__is_simd_math_v<__simd_math_result_t<_Vp0, _Vp1>, _Vp0, _Vp1>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto fmax(const _Vp0& __x, const _Vp1& __y) noexcept
{
  using _Result = __simd_math_result_t<_Vp0, _Vp1>;
  return __simd_fmax_impl(_Result{__x}, _Result{__y}); // NOLINT(cccl-avoid-adl)
}

_CCCL_END_NAMESPACE_CUDA_STD_SIMD

_CCCL_BEGIN_NAMESPACE_CUDA_STD

using simd::fdim;
using simd::fmax;
using simd::fmin;

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___SIMD_MATH_MIN_MAX_H
