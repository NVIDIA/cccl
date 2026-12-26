//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ALGORITHM_RANGES_ITERATOR_CONCEPT_H
#define _CUDA_STD___ALGORITHM_RANGES_ITERATOR_CONCEPT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/remove_cvref.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

template <class _IterMaybeQualified>
_CCCL_API constexpr auto __get_iterator_concept()
{
  using _Iter = remove_cvref_t<_IterMaybeQualified>;

  if constexpr (contiguous_iterator<_Iter>)
  {
    return contiguous_iterator_tag();
  }
  else if constexpr (random_access_iterator<_Iter>)
  {
    return random_access_iterator_tag();
  }
  else if constexpr (bidirectional_iterator<_Iter>)
  {
    return bidirectional_iterator_tag();
  }
  else if constexpr (forward_iterator<_Iter>)
  {
    return forward_iterator_tag();
  }
  else if constexpr (input_iterator<_Iter>)
  {
    return input_iterator_tag();
  }
}

template <class _Iter>
using __iterator_concept _CCCL_NODEBUG = decltype(::cuda::std::ranges::__get_iterator_concept<_Iter>());

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// [algorithms.requirements] A classic algorithm may read through a forward iterator
// even when a prvalue reference makes its legacy iterator_category input-only.
// Keep category-based dispatch for legacy iterators and for mutable outputs.
template <class _Iter>
[[nodiscard]] _CCCL_API _CCCL_CONSTEVAL auto __get_classic_input_category() noexcept
{
  if constexpr (__has_iterator_category_convertible_to<_Iter, random_access_iterator_tag>)
  {
    return random_access_iterator_tag{};
  }
  else if constexpr (forward_iterator<_Iter>)
  {
    return ::cuda::std::ranges::__get_iterator_concept<_Iter>();
  }
  else
  {
    return __iterator_traits_category_or_concept_t<_Iter>{};
  }
}

template <class _Iter>
using __classic_input_category_t _CCCL_NODEBUG = decltype(::cuda::std::__get_classic_input_category<_Iter>());

template <class _Iter>
inline constexpr bool __has_forward_input_traversal =
  is_convertible_v<__classic_input_category_t<_Iter>, forward_iterator_tag>;

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ALGORITHM_RANGES_ITERATOR_CONCEPT_H
