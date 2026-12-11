//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_QUERIES_H
#define _CUDA___COOP___GROUP_QUERIES_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#  include <cuda/__hierarchy/queries/count.h>
#  include <cuda/__hierarchy/queries/rank.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__utility/declval.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <class _Unit, class _Group>
[[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::size_t __static_count_query_group()
{
  using _GroupUnit          = typename _Group::unit_level;
  using _GroupMappingResult = typename _Group::__mapping_result_type;

  constexpr auto __group_unit_count = _GroupMappingResult::static_unit_count();

  if constexpr (::cuda::std::is_same_v<_Unit, _GroupUnit>)
  {
    return __group_unit_count;
  }
  else
  {
    using _UnitExts = decltype(_Unit::extents(_GroupUnit{}, ::cuda::std::declval<typename _Group::hierarchy_type>()));

    if constexpr (_UnitExts::rank_dynamic() == 0 && __group_unit_count != ::cuda::std::dynamic_extent)
    {
      auto __ret = __group_unit_count;
      for (::cuda::std::size_t __i = 0; __i < _UnitExts::rank(); ++__i)
      {
        __ret *= _UnitExts::static_extent(__i);
      }
      return __ret;
    }
    else
    {
      return ::cuda::std::dynamic_extent;
    }
  }
}

template <class _Tp, class _Unit, class _Group>
[[nodiscard]] _CCCL_DEVICE_API constexpr _Tp __count_query_group(const _Group& __group)
{
  using _GroupUnit = typename _Group::unit_level;

  constexpr auto __static_count = ::cuda::__coop::__static_count_query_group<_Unit, _Group>();
  if constexpr (__static_count != ::cuda::std::dynamic_extent)
  {
    return static_cast<_Tp>(__static_count);
  }
  else
  {
    const auto __group_unit_count = static_cast<_Tp>(__group.__mapping_result().unit_count());
    if constexpr (::cuda::std::is_same_v<_Unit, _GroupUnit>)
    {
      return __group_unit_count;
    }
    else
    {
      // NOLINTNEXTLINE(cccl-avoid-adl)
      const auto __unit_count = __count_query<_Unit, _GroupUnit>::template __call<_Tp>(__group.hierarchy());
      return static_cast<_Tp>(__unit_count * __group_unit_count);
    }
  }
}

template <class _Tp, class _Unit, class _Group>
[[nodiscard]] _CCCL_DEVICE_API _Tp __rank_query_group(const _Group& __group)
{
  using _GroupUnit = typename _Group::unit_level;

  const auto __group_unit_rank = static_cast<_Tp>(__group.__mapping_result().unit_rank());
  if constexpr (::cuda::std::is_same_v<_Unit, _GroupUnit>)
  {
    return __group_unit_rank;
  }
  else
  {
    // NOLINTNEXTLINE(cccl-avoid-adl)
    const auto __unit_rank = __rank_query<_Unit, _GroupUnit>::template __call<_Tp>(__group.hierarchy());
    // NOLINTNEXTLINE(cccl-avoid-adl)
    const auto __unit_count = __count_query<_Unit, _GroupUnit>::template __call<_Tp>(__group.hierarchy());
    return static_cast<_Tp>((__group_unit_rank * __unit_count) + __unit_rank);
  }
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#endif // _CUDA___COOP___GROUP_QUERIES_H
