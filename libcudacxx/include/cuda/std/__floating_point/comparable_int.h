//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FLOATING_POINT_COMPARABLE_INT_H
#define _CUDA_STD___FLOATING_POINT_COMPARABLE_INT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__floating_point/storage.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/make_signed.h>
#include <cuda/std/__type_traits/remove_cv.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Tp>
inline constexpr bool __is_fp_comparable_v =
  is_same_v<_Tp, float> || is_same_v<_Tp, double>
#if _CCCL_HAS_NVFP16()
  || is_same_v<_Tp, __half>
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
  || is_same_v<_Tp, __nv_bfloat16>
#endif // _CCCL_HAS_NVBF16()
#if _CCCL_HAS_FLOAT128()
  || is_same_v<_Tp, __float128>
#endif // _CCCL_HAS_FLOAT128()
  ;

// Reverse the order of negative values and keep the sign bit
template <class _Int>
[[nodiscard]] _CCCL_API constexpr _Int __fp_flip_magnitude(const _Int __bits) noexcept
{
  return __bits < 0 ? static_cast<_Int>(__bits ^ (::cuda::std::numeric_limits<_Int>::max)()) : __bits;
}

// Signed integer comparison orders -0 before +0. Negative and positive NaNs are less/greater than their respective
// infinities.
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr auto __fp_to_comparable_int(const _Tp __value) noexcept
{
  static_assert(__is_fp_comparable_v<_Tp>);
  using _Int _CCCL_NODEBUG = make_signed_t<__fp_storage_of_t<_Tp>>;
  return ::cuda::std::__fp_flip_magnitude(static_cast<_Int>(::cuda::std::__fp_get_storage(__value)));
}

template <class _Tp, class _Int>
[[nodiscard]] _CCCL_API constexpr _Tp __fp_from_comparable_int(const _Int __value) noexcept
{
  static_assert(__is_fp_comparable_v<_Tp>);
  using _Storage _CCCL_NODEBUG = __fp_storage_of_t<_Tp>;
  static_assert(is_same_v<_Int, make_signed_t<_Storage>>);
  return ::cuda::std::__fp_from_storage<_Tp>(static_cast<_Storage>(::cuda::std::__fp_flip_magnitude(__value)));
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FLOATING_POINT_COMPARABLE_INT_H
