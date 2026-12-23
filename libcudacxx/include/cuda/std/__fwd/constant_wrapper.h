//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FWD_CONSTANT_WRAPPER_H
#define _CUDA_STD___FWD_CONSTANT_WRAPPER_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__type_traits/remove_cvref.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <auto _Xp, class = remove_cvref_t<decltype(_Xp)>>
struct _CCCL_TYPE_VISIBILITY_DEFAULT constant_wrapper;

template <class _Tp>
inline constexpr bool __is_cuda_std_constant_wrapper_v = false;
template <auto _Xp, class _Tp>
inline constexpr bool __is_cuda_std_constant_wrapper_v<constant_wrapper<_Xp, _Tp>> = true;

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FWD_CONSTANT_WRAPPER_H
