//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_TRAITS_H
#define _CUDA___COOP___GROUP_TRAITS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/hierarchy>
#  include <cuda/std/__type_traits/remove_cvref.h>
#  include <cuda/std/__type_traits/type_identity.h>
#  include <cuda/std/__utility/declval.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <class _HierarchyLike>
using __hierarchy_type_of _CCCL_NODEBUG =
  ::cuda::std::remove_cvref_t<decltype(::cuda::__unpack_hierarchy_if_needed(::cuda::std::declval<_HierarchyLike>()))>;

template <class _Group>
struct __viewed_group
{
  using type _CCCL_NODEBUG = _Group;
};
template <class _Unit, class _Group, class _MappingResult>
struct __viewed_group<group_view<_Unit, _Group, _MappingResult>>
{
  using type _CCCL_NODEBUG = _Group;
};

template <class _Group>
using __viewed_group_t _CCCL_NODEBUG = typename __viewed_group<_Group>::type;

template <class _Arg, class _ParentGroup>
inline constexpr bool __is_parent_group_query_v = false;
template <class _ParentGroup>
inline constexpr bool __is_parent_group_query_v<_ParentGroup, _ParentGroup> = true;
template <class _ParentGroup>
inline constexpr bool __is_parent_group_query_v<parent_group_t, _ParentGroup> = true;
template <class _ParentGroup, class _ViewMappingResult>
inline constexpr bool
  __is_parent_group_query_v<group_view<typename _ParentGroup::unit_level, _ParentGroup, _ViewMappingResult>,
                            _ParentGroup> = true;

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#endif // _CUDA___COOP___GROUP_TRAITS_H
