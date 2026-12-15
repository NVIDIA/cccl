//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_ELECT_ONE_H
#define _CUDA___COOP___GROUP_ELECT_ONE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__group/concepts.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/__ptx/instructions/elect_sync.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__type_traits/is_same.h>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! @brief Elects one unit at or below the group's unit level.
//! @pre All threads in the group participate in the election.
//! @returns @c true for every thread in the elected unit and @c false for all other threads in the group.
_CCCL_TEMPLATE(class _QUnit, class _Group)
_CCCL_REQUIRES(__is_hierarchy_level_v<_QUnit> _CCCL_AND group<_Group> _CCCL_AND
                 __unit_same_as_or_below_v<_QUnit, typename _Group::unit_level>)
[[nodiscard]] _CCCL_DEVICE_API bool elect_one(const _QUnit& __qunit, const _Group& __group)
{
  NV_IF_ELSE_TARGET(
    NV_PROVIDES_SM_90,
    ({
      using _GroupUnit _CCCL_NODEBUG = typename _Group::unit_level;

      if constexpr (::cuda::std::is_same_v<_QUnit, thread_level> && !::cuda::std::is_same_v<_GroupUnit, thread_level>)
      {
        // Only groups made up of warps or larger units can elect a lane with a full warp mask.
        return warp.is_root_rank(__group) && ::cuda::ptx::elect_sync(~0u);
      }
      else
      {
        return __qunit.is_root_rank(__group);
      }
    }),
    (return __qunit.is_root_rank(__group);))
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_ELECT_ONE_H
