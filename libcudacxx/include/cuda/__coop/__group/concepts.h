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

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__warp/lane_mask.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__concepts/same_as.h> // IWYU pragma: keep
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/integral_constant.h>
#  include <cuda/std/__type_traits/is_convertible.h>
#  include <cuda/std/__type_traits/is_copy_constructible.h>
#  include <cuda/std/__type_traits/is_destructible.h>
#  include <cuda/std/__type_traits/is_move_constructible.h>
#  include <cuda/std/__type_traits/is_object.h>
#  include <cuda/std/__type_traits/void_t.h>
#  include <cuda/std/__utility/declval.h>
#  include <cuda/std/__utility/move.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

// NVCC 12.0 and some later versions with MSVC can crash on non-constexpr properties in _CCCL_REQUIRES_EXPR.
// Check both properties in a partial specialization so substitution fails cleanly.
template <class _Group, class = void>
inline constexpr bool __valid_group_properties_v = false;

template <class _Group>
inline constexpr bool
  __valid_group_properties_v<_Group,
                             ::cuda::std::void_t<::cuda::std::bool_constant<_Group::provides_arrive_wait()>,
                                                 ::cuda::std::bool_constant<_Group::is_always_contiguous()>>> = true;

// Avoid instantiating the arrive/wait expressions for sync-only groups in C++17.
template <class _Group,
          class _Token             = typename _Group::arrival_token,
          bool _ProvidesArriveWait = _Group::provides_arrive_wait(),
          class                    = void>
inline constexpr bool __valid_group_arrive_wait_v = false;

template <class _Group>
inline constexpr bool __valid_group_arrive_wait_v<_Group, disabled_arrival_token, false> = true;

// Check completeness before instantiating the traits. Form an array to avoid nvcc's sizeof(void) warning.
template <class _Group, class _Token>
inline constexpr bool
  __valid_group_arrive_wait_v<_Group, _Token, true, ::cuda::std::void_t<decltype(sizeof(_Token[1]))>> =
    _CCCL_REQUIRES_EXPR((_Group, _Token), const _Group& __g, _Token& __token)(
      // Token properties. Must satisfy MoveConstructible, MoveAssignable and Destructible properties.
      requires(::cuda::std::is_object_v<_Token>),
      requires(::cuda::std::is_move_constructible_v<_Token>),
      requires(::cuda::std::is_convertible_v<_Token, _Token>),
      _Same_as(_Token&) __token = ::cuda::std::declval<_Token>(),
      requires(::cuda::std::is_destructible_v<_Token>),

      // Arrive APIs.
      _Same_as(_Token) __g.arrive(),
      _Same_as(_Token) __g.arrive(aligned),

      // Wait APIs.
      _Same_as(void) __g.wait(::cuda::std::move(__token)),
      _Same_as(void) __g.wait(aligned, ::cuda::std::move(__token)));

template <class _Group>
_CCCL_CONCEPT group = _CCCL_REQUIRES_EXPR((_Group), const _Group&& __g)(
  // Member types.
  typename(typename _Group::unit_level),
  requires(__is_hierarchy_level_v<typename _Group::unit_level>),
  typename(typename _Group::boundary_level),
  requires(__is_hierarchy_level_v<typename _Group::boundary_level>),
  typename(typename _Group::hierarchy_type),
  requires(__is_hierarchy_v<typename _Group::hierarchy_type>),

  // Properties.
  _Same_as(bool) _Group::provides_arrive_wait(),
  _Same_as(bool) _Group::is_always_contiguous(),
  requires(__valid_group_properties_v<_Group>),

  // Getters.
  _Same_as(typename _Group::hierarchy_type) __g.hierarchy(),

  // Synchronization.
  _Same_as(void) __g.sync(),
  _Same_as(void) __g.sync(aligned),

  // Split synchronization.
  typename(typename _Group::arrival_token),
  requires(__valid_group_arrive_wait_v<_Group>)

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
  // Dispatch can instantiate a nested mapping with no groups in an unreachable zero-size case.
  (::cuda::std::integral_constant<
    ::cuda::std::size_t,
    _Tp::static_group_count() == 0 ? 0 : _Tp::static_unit_count(::cuda::std::size_t{0})>::value),
  _Same_as(::cuda::std::uint32_t) __v.unit_count(),
  _Same_as(::cuda::std::uint32_t) __v.unit_rank(),
  _Same_as(::cuda::device::lane_mask) __v.lane_mask(),
  _Same_as(bool) _Tp::is_always_exhaustive(),
  (::cuda::std::bool_constant<_Tp::is_always_exhaustive()>::value),
  _Same_as(bool) _Tp::is_always_contiguous(),
  (::cuda::std::bool_constant<_Tp::is_always_contiguous()>::value));

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_CONCEPTS_H
