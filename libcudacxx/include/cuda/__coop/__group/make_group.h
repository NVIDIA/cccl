//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_MAKE_GROUP_H
#define _CUDA___COOP___GROUP_MAKE_GROUP_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#  include <cuda/__coop/__group/concepts.h>
#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/__coop/__group/generic_group.h>
#  include <cuda/__coop/__group/group_view.h>
#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__coop/__group/virtual_group.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__optional/optional.h>
#  include <cuda/std/__utility/declval.h>
#  include <cuda/std/__utility/forward.h>
#  include <cuda/std/__utility/in_place.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <template <class...> class _Lhs, template <class...> class _Rhs>
inline constexpr bool __is_same_templ_v = false;
template <template <class...> class _Templ>
inline constexpr bool __is_same_templ_v<_Templ, _Templ> = true;

// exhaustive make_group

_CCCL_TEMPLATE(template <class...> class _GroupTempl,
               class... _Args,
               class _Group = decltype(_GroupTempl{::cuda::std::declval<_Args>()...}))
_CCCL_REQUIRES(group<_Group>)
[[nodiscard]] _CCCL_DEVICE_API _Group make_group(_Args&&... __args)
{
  return _Group{::cuda::std::forward<_Args>(__args)...};
}

// non-exhaustive make_group

_CCCL_TEMPLATE(
  template <class...> class _GroupTempl,
  class _Unit,
  class _ParentGroup,
  class _Mapping,
  class _Synchronizer,
  class _MappingResult        = __group_mapping_result_t<non_exhaustive_t, _Unit, _ParentGroup, _Mapping>,
  class _SynchronizerInstance = __group_synchronizer_instance_t<_Unit, _ParentGroup, _MappingResult, _Synchronizer>,
  class _Group                = _GroupTempl<_Unit, _ParentGroup, _MappingResult, _SynchronizerInstance>)
_CCCL_REQUIRES(__is_same_templ_v<generic_group, _GroupTempl> _CCCL_AND __is_hierarchy_level_v<_Unit> _CCCL_AND
                 group<_ParentGroup> _CCCL_AND __unit_same_as_or_below_v<_Unit, typename _ParentGroup::unit_level>)
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::optional<_Group> make_group(
  const non_exhaustive_t& __non_exhaustive,
  const _Unit& __unit,
  const _ParentGroup& __parent,
  _Mapping&& __mapping,
  _Synchronizer&& __synchronizer)
{
  const auto __mapping_result =
    ::cuda::__coop::__do_group_mapping(__non_exhaustive, __unit, __parent, ::cuda::std::forward<_Mapping>(__mapping));
  const auto __synchronizer_instance =
    ::cuda::std::forward<_Synchronizer>(__synchronizer).make_instance(__unit, __parent, __mapping_result);
  using _Ret = ::cuda::std::optional<_Group>;
  return (__mapping_result.is_valid())
         ? _Ret{::cuda::std::in_place, __private_tag{}, __unit, __parent, __mapping_result, __synchronizer_instance}
         : _Ret{};
}

_CCCL_TEMPLATE(
  template <class...> class _GroupTempl,
  class _Unit,
  class _ParentUnit,
  class _ParentGroup,
  class _ParentMappingResult,
  class _Mapping,
  class _Synchronizer,
  class _ParentView           = group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>,
  class _MappingResult        = __group_mapping_result_t<non_exhaustive_t, _Unit, _ParentView, _Mapping>,
  class _SynchronizerInstance = __group_synchronizer_instance_t<_Unit, _ParentView, _MappingResult, _Synchronizer>,
  class _Group                = _GroupTempl<_Unit, _ParentGroup, _MappingResult, _SynchronizerInstance>)
_CCCL_REQUIRES(__is_same_templ_v<generic_group, _GroupTempl> _CCCL_AND __is_hierarchy_level_v<_Unit> _CCCL_AND
                 __unit_same_as_or_below_v<_Unit, _ParentUnit>)
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::optional<_Group> make_group(
  const non_exhaustive_t& __non_exhaustive,
  const _Unit& __unit,
  const group_view<_ParentUnit, _ParentGroup, _ParentMappingResult>& __parent,
  _Mapping&& __mapping,
  _Synchronizer&& __synchronizer)
{
  const auto __mapping_result =
    ::cuda::__coop::__do_group_mapping(__non_exhaustive, __unit, __parent, ::cuda::std::forward<_Mapping>(__mapping));
  const auto __synchronizer_instance =
    ::cuda::std::forward<_Synchronizer>(__synchronizer).make_instance(__unit, __parent, __mapping_result);
  using _Ret = ::cuda::std::optional<_Group>;
  return (__mapping_result.is_valid())
         ? _Ret{::cuda::std::in_place, __private_tag{}, __unit, __parent, __mapping_result, __synchronizer_instance}
         : _Ret{};
}

_CCCL_TEMPLATE(template <class...> class _GroupTempl, class... _Args)
_CCCL_REQUIRES(__is_same_templ_v<virtual_group, _GroupTempl>)
auto make_group(const non_exhaustive_t&, _Args&&... __args) = delete;

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#endif // _CUDA___COOP___GROUP_MAKE_GROUP_H
