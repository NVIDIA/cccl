//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FLOATING_POINT_NVFP16_H
#define _CUDA_STD___FLOATING_POINT_NVFP16_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__type_traits/is_same.h>

#include <cuda/std/__cccl/prologue.h>

// libcu++ only forward declares __half and __nv_bfloat16, it does not include <cuda_fp16.h> or <cuda_bf16.h>. A
// function that handles those types must therefore be a template, and it must call the functions of those headers
// unqualified with an argument that depends on a template parameter. That defers the lookup to the point of
// instantiation, where the user has included the header that defines the type.

_CCCL_BEGIN_NAMESPACE_CUDA_STD

//! Whether @c _Tp is @c __half or @c __nv_bfloat16.
template <class _Tp>
inline constexpr bool __is_nvfp16_v = false;

#if _CCCL_HAS_NVFP16()
template <>
inline constexpr bool __is_nvfp16_v<__half> = true;
#endif // _CCCL_HAS_NVFP16()

#if _CCCL_HAS_NVBF16()
template <>
inline constexpr bool __is_nvfp16_v<__nv_bfloat16> = true;
#endif // _CCCL_HAS_NVBF16()

//! Wraps a value of the builtin type @c _Tp for an unqualified call. A builtin type has no associated namespace, so
//! argument dependent lookup would not find a function like @c __float2half(float). The namespace of @c _Assoc is an
//! associated namespace of this wrapper, which makes the function visible to the lookup at the point of instantiation.
template <class _Tp, class _Assoc>
struct __fp_adl_arg
{
  _Tp __value_;

  [[nodiscard]] _CCCL_TRIVIAL_API constexpr operator _Tp() const noexcept
  {
    return __value_;
  }
};

#if _CCCL_HAS_NVFP16()
_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_TRIVIAL_API float __nvfp16_to_float(_Tp __v) noexcept
{
#  if _CCCL_HAS_NVBF16()
  if constexpr (is_same_v<_Tp, __nv_bfloat16>)
  {
    return __bfloat162float(__v); // NOLINT(cccl-avoid-adl)
  }
  else
#  endif // _CCCL_HAS_NVBF16()
  {
    return __half2float(__v); // NOLINT(cccl-avoid-adl)
  }
}

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_TRIVIAL_API _Tp __nvfp16_from_float(float __v) noexcept
{
#  if _CCCL_HAS_NVBF16()
  if constexpr (is_same_v<_Tp, __nv_bfloat16>)
  {
    return __float2bfloat16(__fp_adl_arg<float, _Tp>{__v}); // NOLINT(cccl-avoid-adl)
  }
  else
#  endif // _CCCL_HAS_NVBF16()
  {
    return __float2half(__fp_adl_arg<float, _Tp>{__v}); // NOLINT(cccl-avoid-adl)
  }
}

_CCCL_TEMPLATE(class _Tp)
_CCCL_REQUIRES(__is_nvfp16_v<_Tp>)
[[nodiscard]] _CCCL_TRIVIAL_API _Tp __nvfp16_from_double(double __v) noexcept
{
#  if _CCCL_HAS_NVBF16()
  if constexpr (is_same_v<_Tp, __nv_bfloat16>)
  {
    return __double2bfloat16(__fp_adl_arg<double, _Tp>{__v}); // NOLINT(cccl-avoid-adl)
  }
  else
#  endif // _CCCL_HAS_NVBF16()
  {
    return __double2half(__fp_adl_arg<double, _Tp>{__v}); // NOLINT(cccl-avoid-adl)
  }
}
#endif // _CCCL_HAS_NVFP16()

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FLOATING_POINT_NVFP16_H
