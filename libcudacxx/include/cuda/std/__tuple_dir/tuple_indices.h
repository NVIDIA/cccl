//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___TUPLE_MAKE_TUPLE_INDICES_H
#define _CUDA_STD___TUPLE_MAKE_TUPLE_INDICES_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__utility/integer_sequence.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if defined(_CCCL_BUILTIN_MAKE_INTEGER_SEQ) && _CCCL_COMPILER(MSVC)

// MSVC rejects an alias template as the first argument of __make_integer_seq (C2938).
template <class _Tp, _Tp... _Is>
struct __tuple_indices_impl
{
  using type _CCCL_NODEBUG = __tuple_indices<_Is...>;
};

template <size_t _Size>
using __make_tuple_indices_t
  _CCCL_NODEBUG = typename _CCCL_BUILTIN_MAKE_INTEGER_SEQ(__tuple_indices_impl, size_t, _Size)::type;

#elif defined(_CCCL_BUILTIN_MAKE_INTEGER_SEQ)

template <class _Tp, _Tp... _Is>
using __tuple_indices_impl _CCCL_NODEBUG = __tuple_indices<_Is...>;

template <size_t _Size>
using __make_tuple_indices_t _CCCL_NODEBUG = _CCCL_BUILTIN_MAKE_INTEGER_SEQ(__tuple_indices_impl, size_t, _Size);

#elif defined(_CCCL_BUILTIN_INTEGER_PACK)

template <size_t _Size>
using __make_tuple_indices_t _CCCL_NODEBUG = __tuple_indices<_CCCL_BUILTIN_INTEGER_PACK(_Size)...>;

#else // ^^^ _CCCL_BUILTIN_INTEGER_PACK ^^^ / vvv no builtin vvv

template <size_t _Size>
using __make_tuple_indices_t _CCCL_NODEBUG = typename __detail::__make_indices<_Size>::type;

#endif // no builtin

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___TUPLE_MAKE_TUPLE_INDICES_H
