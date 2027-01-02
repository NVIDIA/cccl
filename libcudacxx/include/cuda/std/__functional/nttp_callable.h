//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FUNCTIONAL_NTTP_CALLABLE_H
#define _CUDA_STD___FUNCTIONAL_NTTP_CALLABLE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__type_traits/is_member_pointer.h>
#include <cuda/std/__type_traits/is_pointer.h>
#include <cuda/std/__utility/forward.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// Keep the callable in the type and let the ordinary adaptors forward their bound arguments.
template <auto _Fn>
struct __nttp_callable
{
private:
  _CCCL_API static constexpr bool __is_valid() noexcept
  {
    if constexpr (is_pointer_v<decltype(_Fn)> || is_member_pointer_v<decltype(_Fn)>)
    {
      return _Fn != nullptr;
    }
    return true;
  }
  static_assert(__is_valid(), "the callable must not be null");

public:
  template <class... _Args>
  _CCCL_API constexpr auto _CCCL_STATIC_CALL_OPERATOR(_Args&&... __args) noexcept(
    noexcept(::cuda::std::invoke(_Fn, ::cuda::std::forward<_Args>(__args)...)))
    -> decltype(::cuda::std::invoke(_Fn, ::cuda::std::forward<_Args>(__args)...))
  {
    return ::cuda::std::invoke(_Fn, ::cuda::std::forward<_Args>(__args)...);
  }
};

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FUNCTIONAL_NTTP_CALLABLE_H
