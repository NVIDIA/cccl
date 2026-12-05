//===----------------------------------------------------------------------===//
//
// Part of libcu++ in the CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___SIMD_CLMUL_H
#define _CUDA_STD___SIMD_CLMUL_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__numeric/clmul.h>
#include <cuda/std/__simd/basic_vec.h>
#include <cuda/std/__simd/concepts.h>
#include <cuda/std/__type_traits/is_unsigned_integer.h>
#include <cuda/std/__type_traits/type_identity.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_SIMD

// [simd.clmul], carry-less product

template <class _Vec>
struct __clmul_generator
{
  const _Vec& __a_;
  const _Vec& __b_;

  template <class _Idx>
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr typename _Vec::value_type operator()(_Idx) const noexcept
  {
    return ::cuda::std::clmul(__a_[_Idx::value], __b_[_Idx::value]);
  }
};

_CCCL_TEMPLATE(class _Vec)
_CCCL_REQUIRES(__simd_vec_type<_Vec> _CCCL_AND __cccl_is_unsigned_integer_v<typename _Vec::value_type>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _Vec clmul(const _Vec& __a, const _Vec& __b) noexcept
{
  return _Vec{__clmul_generator<_Vec>{__a, __b}};
}

// Keeping the whole reference type non-deduced lets older NVCC versions order the three overloads.
_CCCL_TEMPLATE(class _Vec, int = 1)
_CCCL_REQUIRES(__simd_vec_type<_Vec> _CCCL_AND __cccl_is_unsigned_integer_v<typename _Vec::value_type>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _Vec clmul(type_identity_t<const _Vec&> __a, const _Vec& __b) noexcept
{
  return ::cuda::std::simd::clmul(__a, __b);
}

_CCCL_TEMPLATE(class _Vec, int = 2)
_CCCL_REQUIRES(__simd_vec_type<_Vec> _CCCL_AND __cccl_is_unsigned_integer_v<typename _Vec::value_type>)
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _Vec clmul(const _Vec& __a, type_identity_t<const _Vec&> __b) noexcept
{
  return ::cuda::std::simd::clmul(__a, __b);
}

_CCCL_END_NAMESPACE_CUDA_STD_SIMD

_CCCL_BEGIN_NAMESPACE_CUDA_STD

using simd::clmul;

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___SIMD_CLMUL_H
