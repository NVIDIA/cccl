//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_MAPPING_COMPOSITE_MAPPING_H
#define _CUDA___COOP___GROUP_MAPPING_COMPOSITE_MAPPING_H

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
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__tuple_dir/get.h>
#  include <cuda/std/__tuple_dir/tie.h>
#  include <cuda/std/__tuple_dir/tuple.h>
#  include <cuda/std/__utility/integer_sequence.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <class... _Mappings>
class composite_mapping
{
  ::cuda::std::tuple<_Mappings...> __mappings_;

  template <::cuda::std::size_t _Ip = 0, class _PrevMappingResult, class... _Args>
  _CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto
  __map_impl(const _PrevMappingResult& __prev_mapping_result, const _Args&... __args)
  {
    const auto __result = ::cuda::std::get<_Ip>(__mappings_).map(__args..., __prev_mapping_result);
    if constexpr (_Ip + 1 < sizeof...(_Mappings))
    {
      return __map_impl<_Ip + 1>(__result, __args...);
    }
    else
    {
      return __result;
    }
  }

public:
  _CCCL_DEVICE_API constexpr composite_mapping(const _Mappings&... __mappings)
      : __mappings_{__mappings...}
  {}

  [[nodiscard]] _CCCL_DEVICE_API constexpr const ::cuda::std::tuple<_Mappings...>& get() const _CCCL_LIFETIMEBOUND
  {
    return __mappings_;
  }

  template <class _Unit, class _ParentGroup, class _PrevMappingResult>
  _CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto
  map(const _Unit& __unit, const _ParentGroup& __parent, const _PrevMappingResult& __prev_mapping_result)
  {
    if constexpr (sizeof...(_Mappings) > 0)
    {
      return __map_impl(__prev_mapping_result, __unit, __parent);
    }
    else
    {
      return __prev_mapping_result;
    }
  }

  template <class _Unit, class _ParentGroup, class _PrevMappingResult>
  _CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto
  map(const non_exhaustive_t& __non_exhaustive,
      const _Unit& __unit,
      const _ParentGroup& __parent,
      const _PrevMappingResult& __prev_mapping_result)
  {
    if constexpr (sizeof...(_Mappings) > 0)
    {
      return __map_impl(__prev_mapping_result, __non_exhaustive, __unit, __parent);
    }
    else
    {
      return __prev_mapping_result;
    }
  }
};

template <class... _Mappings>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES composite_mapping(const _Mappings&...) -> composite_mapping<_Mappings...>;

// Creates a composite mapping of the mappings in two tuples
template <class _Result, class _LhsTuple, ::cuda::std::size_t... _LhsIds, class _RhsTuple, ::cuda::std::size_t... _RhsIds>
[[nodiscard]] _CCCL_DEVICE_API constexpr _Result __concat_mappings(
  const _LhsTuple& __lhs,
  ::cuda::std::index_sequence<_LhsIds...>,
  const _RhsTuple& __rhs,
  ::cuda::std::index_sequence<_RhsIds...>)
{
  return _Result{::cuda::std::get<_LhsIds>(__lhs)..., ::cuda::std::get<_RhsIds>(__rhs)...};
}

_CCCL_TEMPLATE(class _Lhs, class _Rhs)
_CCCL_REQUIRES(__is_group_mapping_v<_Lhs> _CCCL_AND __is_group_mapping_v<_Rhs>)
[[nodiscard]] _CCCL_DEVICE_API constexpr composite_mapping<_Lhs, _Rhs> operator|(const _Lhs& __lhs, const _Rhs& __rhs)
{
  return {__lhs, __rhs};
}

_CCCL_TEMPLATE(class... _LhsMappings, class _Rhs)
_CCCL_REQUIRES(__is_group_mapping_v<_Rhs>)
[[nodiscard]] _CCCL_DEVICE_API constexpr composite_mapping<_LhsMappings..., _Rhs>
operator|(const composite_mapping<_LhsMappings...>& __lhs, const _Rhs& __rhs)
{
  return ::cuda::__coop::__concat_mappings<composite_mapping<_LhsMappings..., _Rhs>>(
    __lhs.get(),
    ::cuda::std::index_sequence_for<_LhsMappings...>{},
    ::cuda::std::tie(__rhs),
    ::cuda::std::index_sequence<0>{});
}

_CCCL_TEMPLATE(class _Lhs, class... _RhsMappings)
_CCCL_REQUIRES(__is_group_mapping_v<_Lhs>)
[[nodiscard]] _CCCL_DEVICE_API constexpr composite_mapping<_Lhs, _RhsMappings...>
operator|(const _Lhs& __lhs, const composite_mapping<_RhsMappings...>& __rhs)
{
  return ::cuda::__coop::__concat_mappings<composite_mapping<_Lhs, _RhsMappings...>>(
    ::cuda::std::tie(__lhs),
    ::cuda::std::index_sequence<0>{},
    __rhs.get(),
    ::cuda::std::index_sequence_for<_RhsMappings...>{});
}

template <class... _LhsMappings, class... _RhsMappings>
[[nodiscard]] _CCCL_DEVICE_API constexpr composite_mapping<_LhsMappings..., _RhsMappings...>
operator|(const composite_mapping<_LhsMappings...>& __lhs, const composite_mapping<_RhsMappings...>& __rhs)
{
  return ::cuda::__coop::__concat_mappings<composite_mapping<_LhsMappings..., _RhsMappings...>>(
    __lhs.get(),
    ::cuda::std::index_sequence_for<_LhsMappings...>{},
    __rhs.get(),
    ::cuda::std::index_sequence_for<_RhsMappings...>{});
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_MAPPING_COMPOSITE_MAPPING_H
