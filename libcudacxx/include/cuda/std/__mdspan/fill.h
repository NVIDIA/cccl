//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___MDSPAN_FILL_H
#define _CUDA_STD___MDSPAN_FILL_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__algorithm/fill_n.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/mdspan.h>
#include <cuda/std/__mdspan/aligned_accessor.h>
#include <cuda/std/__mdspan/for_each_in_extents.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_assignable.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_volatile.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

template <class _Accessor>
inline constexpr bool __mdspan_fill_can_use_pointer_v = false;

template <class _Element>
inline constexpr bool __mdspan_fill_can_use_pointer_v<::cuda::std::default_accessor<_Element>> = true;

template <class _Element, size_t _Alignment>
inline constexpr bool __mdspan_fill_can_use_pointer_v<::cuda::std::aligned_accessor<_Element, _Alignment>> = true;

template <class _Mdspan>
[[nodiscard]] _CCCL_API constexpr bool __mdspan_fill_is_contiguous(const _Mdspan& __dst) noexcept
{
  using _Mapping = typename _Mdspan::mapping_type;
  if constexpr (::cuda::std::is_same_v<typename _Mapping::layout_type, ::cuda::std::layout_stride>)
  {
    // layout_stride is unique, so an exhaustive mapping has no holes.
    return static_cast<typename _Mdspan::size_type>(__dst.mapping().required_span_size()) == __dst.size();
  }
  else
  {
    return ::cuda::std::__is_cuda_std_layout_left_or_right_mapping_v<_Mapping>;
  }
}

template <class _Mdspan, class _Tp>
struct __mdspan_fill_fn
{
  template <class... _Is>
  _CCCL_API constexpr void operator()(_Is... __is) const
  {
    __mdspan_(__is...) = __value_;
  }

  const _Mdspan& __mdspan_;
  const _Tp& __value_;
};

_CCCL_TEMPLATE(class _Dst, class _Tp = typename _Dst::value_type)
_CCCL_REQUIRES(__is_cuda_std_mdspan_v<_Dst> _CCCL_AND is_assignable_v<typename _Dst::reference, const _Tp&>)
_CCCL_API constexpr void fill(const _Dst& __dst, const _Tp& __v)
{
  using _Element = typename _Dst::element_type;

  // Only reorder assignments when they are non-volatile, built-in, same-type stores.
  if constexpr (_Dst::rank() > 1 && ::cuda::std::__mdspan_fill_can_use_pointer_v<typename _Dst::accessor_type>
                && ::cuda::std::is_same_v<_Element, _Tp> && ::cuda::std::is_arithmetic_v<_Element>
                && !::cuda::std::is_volatile_v<_Element>)
  {
    if (__dst.empty())
    {
      return;
    }

    if (::cuda::std::__mdspan_fill_is_contiguous(__dst))
    {
      ::cuda::std::fill_n(__dst.accessor().offset(__dst.data_handle(), 0), __dst.size(), __v);
      return;
    }
  }

  ::cuda::std::__for_each_in_extents(__mdspan_fill_fn<_Dst, _Tp>{__dst, __v}, __dst.extents());
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___MDSPAN_FILL_H
