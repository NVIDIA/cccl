//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ALGORITHM_RANGES_FIND_H
#define _CUDA_STD___ALGORITHM_RANGES_FIND_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__functional/identity.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__functional/ranges_operations.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/projected.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/dangling.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CPO(__find)
struct __fn
{
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Ip, class _Sp, class _Tp, class _Proj>
  _CCCL_API static constexpr _Ip __find_impl(_Ip __first, _Sp __last, const _Tp& __value, _Proj& __proj)
  {
    for (; __first != __last; ++__first)
    {
      if (::cuda::std::invoke(__proj, *__first) == __value)
      {
        break;
      }
    }
    return __first;
  }

  _CCCL_TEMPLATE(class _Ip, class _Sp, class _Tp, class _Proj = identity)
  _CCCL_REQUIRES(input_iterator<_Ip> _CCCL_AND sentinel_for<_Sp, _Ip> _CCCL_AND
                   indirect_binary_predicate<::cuda::std::ranges::equal_to, projected<_Ip, _Proj>, const _Tp*>)
  [[nodiscard]] _CCCL_API constexpr _Ip
  _CCCL_STATIC_CALL_OPERATOR(_Ip __first, _Sp __last, const _Tp& __value, _Proj __proj = {})
  {
    return __find_impl(::cuda::std::move(__first), ::cuda::std::move(__last), __value, __proj);
  }

  _CCCL_TEMPLATE(class _Rp, class _Tp, class _Proj = identity)
  _CCCL_REQUIRES(
    input_range<_Rp> _CCCL_AND
      indirect_binary_predicate<::cuda::std::ranges::equal_to, projected<iterator_t<_Rp>, _Proj>, const _Tp*>)
  [[nodiscard]] _CCCL_API constexpr borrowed_iterator_t<_Rp>
  _CCCL_STATIC_CALL_OPERATOR(_Rp&& __r, const _Tp& __value, _Proj __proj = {})
  {
    return __find_impl(::cuda::std::ranges::begin(__r), ::cuda::std::ranges::end(__r), __value, __proj);
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
_CCCL_GLOBAL_CONSTANT auto find = __find::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ALGORITHM_RANGES_FIND_H
