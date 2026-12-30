//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___TYPE_TRAITS_CONDITIONAL_H
#define _CUDA_STD___TYPE_TRAITS_CONDITIONAL_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <bool _Bp, class _If, class _Then>
struct _CCCL_TYPE_VISIBILITY_DEFAULT conditional
{
  using type _CCCL_NODEBUG = _If;
};
template <class _If, class _Then>
struct _CCCL_TYPE_VISIBILITY_DEFAULT conditional<false, _If, _Then>
{
  using type _CCCL_NODEBUG = _Then;
};

#if _CCCL_COMPILER(MSVC)
// MSVC does not accept an alias template of this `conditional_t` as the name of a base class in a constructor
// initializer (C2614). Classes with such a base name it through a member alias.
template <bool _Bp, class _If, class _Then>
using conditional_t _CCCL_NODEBUG = typename conditional<_Bp, _If, _Then>::type;
#else // ^^^ _CCCL_COMPILER(MSVC) ^^^ / vvv !_CCCL_COMPILER(MSVC) vvv
template <bool>
struct _IfImpl;

template <>
struct _IfImpl<true>
{
  template <class _IfRes, class _ElseRes>
  using _Select _CCCL_NODEBUG = _IfRes;
};

template <>
struct _IfImpl<false>
{
  template <class _IfRes, class _ElseRes>
  using _Select _CCCL_NODEBUG = _ElseRes;
};

template <bool _Cond, class _IfRes, class _ElseRes>
using conditional_t _CCCL_NODEBUG = typename _IfImpl<_Cond>::template _Select<_IfRes, _ElseRes>;
#endif // !_CCCL_COMPILER(MSVC)

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___TYPE_TRAITS_CONDITIONAL_H
