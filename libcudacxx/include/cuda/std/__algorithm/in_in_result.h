//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ALGORITHM_IN_IN_RESULT_H
#define _CUDA_STD___ALGORITHM_IN_IN_RESULT_H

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

template <class _InIter1, class _InIter2>
struct in_in_result
{
  _CCCL_NO_UNIQUE_ADDRESS _InIter1 in1;
  _CCCL_NO_UNIQUE_ADDRESS _InIter2 in2;

  _CCCL_TEMPLATE(class _InIter3, class _InIter4)
  _CCCL_REQUIRES(convertible_to<const _InIter1&, _InIter3> _CCCL_AND convertible_to<const _InIter2&, _InIter4>)
  _CCCL_API constexpr operator in_in_result<_InIter3, _InIter4>() const&
  {
    return {in1, in2};
  }

  _CCCL_TEMPLATE(class _InIter3, class _InIter4)
  _CCCL_REQUIRES(convertible_to<_InIter1, _InIter3> _CCCL_AND convertible_to<_InIter2, _InIter4>)
  _CCCL_API constexpr operator in_in_result<_InIter3, _InIter4>() &&
  {
    return {::cuda::std::move(in1), ::cuda::std::move(in2)};
  }
};

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ALGORITHM_IN_IN_RESULT_H
