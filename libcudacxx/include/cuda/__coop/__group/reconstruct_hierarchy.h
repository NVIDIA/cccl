//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_RECONSTRUCT_HIERARCHY_H
#define _CUDA___COOP___GROUP_RECONSTRUCT_HIERARCHY_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/std/__type_traits/type_identity.h>
#  include <cuda/std/__type_traits/type_list.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <class _BottomUnit, class _Desc, class... _LowerDescs, class... _UpperDescs>
[[nodiscard]] _CCCL_DEVICE_API constexpr hierarchy<_BottomUnit, _UpperDescs..., _Desc, _LowerDescs...>
__reconstruct_hierarchy(::cuda::std::type_identity<hierarchy<_BottomUnit, _Desc, _LowerDescs...>>,
                        const _UpperDescs&... __upper)
{
  using _Extents _CCCL_NODEBUG = typename _Desc::extents_type;
  using _Rest _CCCL_NODEBUG    = ::cuda::std::type_identity<hierarchy<_BottomUnit, _LowerDescs...>>;

  // Append a fully static suffix in one constructor call.
  constexpr bool __static_tail = ((_LowerDescs::extents_type::rank_dynamic() == 0) && ...);
  if constexpr (_Extents::rank_dynamic() == 0)
  {
    if constexpr (__static_tail)
    {
      return {__upper..., _Desc{}, _LowerDescs{}...};
    }
    else
    {
      return ::cuda::__coop::__reconstruct_hierarchy(_Rest{}, __upper..., _Desc{});
    }
  }
  else
  {
    // Each descriptor counts units of the level immediately below it.
    using _Unit _CCCL_NODEBUG = ::cuda::std::__type_index_c<0, typename _LowerDescs::level_type..., _BottomUnit>;
    const _Desc __desc{_Extents{_Unit::extents(typename _Desc::level_type{})}};

    if constexpr (__static_tail)
    {
      return {__upper..., __desc, _LowerDescs{}...};
    }
    else
    {
      return ::cuda::__coop::__reconstruct_hierarchy(_Rest{}, __upper..., __desc);
    }
  }
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_RECONSTRUCT_HIERARCHY_H
