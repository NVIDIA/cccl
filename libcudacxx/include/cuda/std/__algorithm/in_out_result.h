//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ALGORITHM_IN_OUT_RESULT_H
#define _CUDA_STD___ALGORITHM_IN_OUT_RESULT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class _InIter1, class _OutIter1>
struct in_out_result
{
  _CCCL_NO_UNIQUE_ADDRESS _InIter1 in;
  _CCCL_NO_UNIQUE_ADDRESS _OutIter1 out;

  _CCCL_TEMPLATE(class _InIter2, class _OutIter2)
  _CCCL_REQUIRES(convertible_to<const _InIter1&, _InIter2> _CCCL_AND convertible_to<const _OutIter1&, _OutIter2>)
  _CCCL_API constexpr operator in_out_result<_InIter2, _OutIter2>() const&
  {
    return {in, out};
  }

  _CCCL_TEMPLATE(class _InIter2, class _OutIter2)
  _CCCL_REQUIRES(convertible_to<_InIter1, _InIter2> _CCCL_AND convertible_to<_OutIter1, _OutIter2>)
  _CCCL_API constexpr operator in_out_result<_InIter2, _OutIter2>() &&
  {
    return {::cuda::std::move(in), ::cuda::std::move(out)};
  }
};

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ALGORITHM_IN_OUT_RESULT_H
