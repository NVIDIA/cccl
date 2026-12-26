//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___NUMERIC_RANGES_IOTA_H
#define _CUDA_STD___NUMERIC_RANGES_IOTA_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__algorithm/out_value_result.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/dangling.h>
#include <cuda/std/__utility/as_const.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

//! @brief The end iterator and next value returned by ranges::iota.
template <class _OutIter, class _Tp>
using iota_result = out_value_result<_OutIter, _Tp>;

_CCCL_BEGIN_NAMESPACE_CPO(__iota)
struct __fn
{
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Iter, class _Sent, class _Tp)
  _CCCL_REQUIRES(input_or_output_iterator<_Iter> _CCCL_AND sentinel_for<_Sent, _Iter> _CCCL_AND
                   weakly_incrementable<_Tp> _CCCL_AND indirectly_writable<_Iter, const _Tp&>)
  _CCCL_API constexpr iota_result<_Iter, _Tp> _CCCL_STATIC_CALL_OPERATOR(_Iter __first, _Sent __last, _Tp __value)
  {
    while (__first != __last)
    {
      *__first = ::cuda::std::as_const(__value);
      ++__first;
      ++__value;
    }
    return {::cuda::std::move(__first), ::cuda::std::move(__value)};
  }

  _CCCL_TEMPLATE(class _Tp, class _Range)
  _CCCL_REQUIRES(weakly_incrementable<_Tp> _CCCL_AND output_range<_Range, const _Tp&>)
  _CCCL_API constexpr iota_result<borrowed_iterator_t<_Range>, _Tp>
  _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Tp __value)
  {
    return __fn{}(::cuda::std::ranges::begin(__range), ::cuda::std::ranges::end(__range), ::cuda::std::move(__value));
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Fill a range with successive values and return the end iterator and next value.
_CCCL_GLOBAL_CONSTANT auto iota = __iota::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___NUMERIC_RANGES_IOTA_H
