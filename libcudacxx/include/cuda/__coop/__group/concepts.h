//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_CONCEPTS_H
#define _CUDA___COOP___GROUP_CONCEPTS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__warp/lane_mask.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__concepts/same_as.h> // IWYU pragma: keep
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/integral_constant.h>
#  include <cuda/std/__type_traits/is_copy_constructible.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <class _Group>
_CCCL_CONCEPT group = _CCCL_REQUIRES_EXPR((_Group), _Group&& __g, const _Group&& __cg)(
  // Member types.
  typename(typename _Group::unit_level),
  requires(__is_hierarchy_level_v<typename _Group::unit_level>),
  typename(typename _Group::boundary_level),
  requires(__is_hierarchy_level_v<typename _Group::boundary_level>),
  typename(typename _Group::hierarchy_type),
  requires(__is_hierarchy_v<typename _Group::hierarchy_type>),

  // Getters.
  _Same_as(const typename _Group::hierarchy_type&) __cg.hierarchy(),

  // Synchronization.
  _Same_as(void) __g.sync(),
  _Same_as(void) __g.sync(aligned),

  // Properties.
  _Same_as(bool) _Group::is_always_contiguous(),
  (::cuda::std::bool_constant<_Group::is_always_contiguous()>::value)

  // todo: add __sub_unit_queryable and __super_unit_queryable
);

//! @brief Semantic requirement: @c is_always_contiguous() is true only if each group
//! occupies a contiguous range of physical units and @c unit_rank() numbers them
//! in ascending physical order, starting at zero. This must hold after mapping
//! composition as well; contiguous membership alone is insufficient.
template <class _Tp>
_CCCL_CONCEPT __group_mapping_result = _CCCL_REQUIRES_EXPR((_Tp), const _Tp& __v)(
  requires(::cuda::std::is_copy_constructible_v<_Tp>),
  _Same_as(::cuda::std::size_t) _Tp::static_group_count(),
  (::cuda::std::integral_constant<::cuda::std::size_t, _Tp::static_group_count()>::value),
  _Same_as(::cuda::std::uint32_t) __v.group_count(),
  _Same_as(::cuda::std::size_t) _Tp::static_group_rank(),
  (::cuda::std::integral_constant<::cuda::std::size_t, _Tp::static_group_rank()>::value),
  _Same_as(::cuda::std::uint32_t) __v.group_rank(),
  _Same_as(::cuda::std::size_t) _Tp::static_unit_count(),
  (::cuda::std::integral_constant<::cuda::std::size_t, _Tp::static_unit_count()>::value),
  _Same_as(bool) _Tp::has_uniform_static_unit_count(),
  (::cuda::std::bool_constant<_Tp::has_uniform_static_unit_count()>::value),
  _Same_as(::cuda::std::size_t) _Tp::static_unit_count(::cuda::std::size_t{}),
  (::cuda::std::integral_constant<::cuda::std::size_t, _Tp::static_unit_count(::cuda::std::size_t{0})>::value),
  _Same_as(::cuda::std::uint32_t) __v.unit_count(),
  _Same_as(::cuda::std::uint32_t) __v.unit_rank(),
  _Same_as(::cuda::device::lane_mask) __v.lane_mask(),
  _Same_as(bool) _Tp::is_always_exhaustive(),
  (::cuda::std::bool_constant<_Tp::is_always_exhaustive()>::value),
  _Same_as(bool) _Tp::is_always_contiguous(),
  (::cuda::std::bool_constant<_Tp::is_always_contiguous()>::value));

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#endif // _CUDA___COOP___GROUP_CONCEPTS_H
