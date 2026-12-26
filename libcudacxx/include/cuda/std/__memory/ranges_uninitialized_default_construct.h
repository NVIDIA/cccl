//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___MEMORY_RANGES_UNINITIALIZED_DEFAULT_CONSTRUCT_H
#define _CUDA_STD___MEMORY_RANGES_UNINITIALIZED_DEFAULT_CONSTRUCT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/constructible.h>
#include <cuda/std/__concepts/same_as.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/incrementable_traits.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__iterator/readable_traits.h>
#include <cuda/std/__memory/uninitialized_algorithms.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/dangling.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class _Iter>
_CCCL_CONCEPT __nothrow_forward_iterator = _CCCL_REQUIRES_EXPR((_Iter))(
  requires(forward_iterator<_Iter>),
  requires(is_lvalue_reference_v<iter_reference_t<_Iter>>),
  requires(same_as<remove_cvref_t<iter_reference_t<_Iter>>, iter_value_t<_Iter>>));

_CCCL_BEGIN_NAMESPACE_CPO(__uninitialized_default_construct)
struct __fn
{
  _CCCL_TEMPLATE(class _Iter, class _Sent)
  _CCCL_REQUIRES(__nothrow_forward_iterator<_Iter> _CCCL_AND sentinel_for<_Sent, _Iter> _CCCL_AND
                   default_initializable<iter_value_t<_Iter>>)
  _CCCL_API constexpr _Iter _CCCL_STATIC_CALL_OPERATOR(_Iter __first, _Sent __last)
  {
    return ::cuda::std::__uninitialized_default_construct<iter_value_t<_Iter>>(
      ::cuda::std::move(__first), ::cuda::std::move(__last));
  }

  _CCCL_TEMPLATE(class _Range)
  _CCCL_REQUIRES(forward_range<_Range> _CCCL_AND __nothrow_forward_iterator<iterator_t<_Range>> _CCCL_AND
                   default_initializable<range_value_t<_Range>>)
  _CCCL_API constexpr borrowed_iterator_t<_Range> _CCCL_STATIC_CALL_OPERATOR(_Range&& __range)
  {
    return ::cuda::std::__uninitialized_default_construct<range_value_t<_Range>>(
      ::cuda::std::ranges::begin(__range), ::cuda::std::ranges::end(__range));
  }
};
_CCCL_END_NAMESPACE_CPO

_CCCL_BEGIN_NAMESPACE_CPO(__uninitialized_default_construct_n)
struct __fn
{
  _CCCL_TEMPLATE(class _Iter)
  _CCCL_REQUIRES(__nothrow_forward_iterator<_Iter> _CCCL_AND default_initializable<iter_value_t<_Iter>>)
  _CCCL_API constexpr _Iter _CCCL_STATIC_CALL_OPERATOR(_Iter __first, iter_difference_t<_Iter> __n)
  {
    return ::cuda::std::__uninitialized_default_construct_n<iter_value_t<_Iter>>(::cuda::std::move(__first), __n);
  }
};
_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
//! @brief Default-initialize objects in a range of uninitialized storage.
_CCCL_GLOBAL_CONSTANT auto uninitialized_default_construct = __uninitialized_default_construct::__fn{};
//! @brief Default-initialize a count of objects in uninitialized storage.
_CCCL_GLOBAL_CONSTANT auto uninitialized_default_construct_n = __uninitialized_default_construct_n::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___MEMORY_RANGES_UNINITIALIZED_DEFAULT_CONSTRUCT_H
