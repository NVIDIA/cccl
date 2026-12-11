//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FUNCTIONAL_RETURN_CONSTANT_H
#define _CUDA___FUNCTIONAL_RETURN_CONSTANT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__type_traits/is_nothrow_copy_constructible.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

template <class _Tp>
struct __return_constant
{
  _Tp __value_;

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_API constexpr __return_constant(const _Tp& __value) noexcept(::cuda::std::is_nothrow_copy_constructible_v<_Tp>)
      : __value_(__value)
  {}

  _CCCL_EXEC_CHECK_DISABLE
  template <class... _Args>
  [[nodiscard]] _CCCL_API _CCCL_FORCEINLINE constexpr _Tp& operator()(const _Args&...) const noexcept
  {
    return __value_;
  }
};

template <class _Tp>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES __return_constant(_Tp) -> __return_constant<_Tp>;

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___FUNCTIONAL_RETURN_CONSTANT_H
