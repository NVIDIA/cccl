//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ALGORITHM_OUT_VALUE_RESULT_H
#define _CUDA_STD___ALGORITHM_OUT_VALUE_RESULT_H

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

//! @brief The final output iterator and value of an algorithm.
template <class _OutIter1, class _Tp1>
struct out_value_result
{
  _CCCL_NO_UNIQUE_ADDRESS _OutIter1 out;
  _CCCL_NO_UNIQUE_ADDRESS _Tp1 value;

  _CCCL_TEMPLATE(class _OutIter2, class _Tp2)
  _CCCL_REQUIRES(convertible_to<const _OutIter1&, _OutIter2> _CCCL_AND convertible_to<const _Tp1&, _Tp2>)
  _CCCL_API constexpr operator out_value_result<_OutIter2, _Tp2>() const&
  {
    return {out, value};
  }

  _CCCL_TEMPLATE(class _OutIter2, class _Tp2)
  _CCCL_REQUIRES(convertible_to<_OutIter1, _OutIter2> _CCCL_AND convertible_to<_Tp1, _Tp2>)
  _CCCL_API constexpr operator out_value_result<_OutIter2, _Tp2>() &&
  {
    return {::cuda::std::move(out), ::cuda::std::move(value)};
  }
};

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ALGORITHM_OUT_VALUE_RESULT_H
