//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_COOP___GROUP_MAKE_GROUP_CUH
#define _CUDA_EXPERIMENTAL_COOP___GROUP_MAKE_GROUP_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION()

#  include <cuda/__coop/__group/coalesced_group.h>
#  include <cuda/__coop/__group/generic_group.h>
#  include <cuda/__coop/__group/make_group.h>
#  include <cuda/__coop/__group/mapping/group_by.h>
#  include <cuda/__coop/__group/synchronizer/lane_synchronizer.h>
#  include <cuda/__coop/__group/this_group.h>
#  include <cuda/hierarchy>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/always_false.h>
#  include <cuda/std/__type_traits/integral_constant.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/is_void.h>
#  include <cuda/std/__type_traits/type_identity.h>

#  include <cuda/experimental/coop/__group/fwd.cuh>

#  include <cuda/std/__cccl/prologue.h>

#  ifndef _CCCL_DOXYGEN_INVOKED

namespace cuda::experimental::coop
{
using ::cuda::__coop::make_group;

// CG interoperability

#    if _CCCL_HAS_COOPERATIVE_GROUPS()

_CCCL_TEMPLATE(class _HierarchyLike)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_HierarchyLike>)
[[nodiscard]] _CCCL_DEVICE_API auto
make_group(const ::cooperative_groups::grid_group&, const _HierarchyLike& __hier_like)
{
  return this_grid{__hier_like};
}

#      ifdef _CG_HAS_CLUSTER_GROUP
_CCCL_TEMPLATE(class _HierarchyLike)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_HierarchyLike>)
[[nodiscard]] _CCCL_DEVICE_API auto
make_group(const ::cooperative_groups::cluster_group&, const _HierarchyLike& __hier_like)
{
  return this_cluster{__hier_like};
}
#      endif // _CG_HAS_CLUSTER_GROUP

_CCCL_TEMPLATE(class _HierarchyLike)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_HierarchyLike>)
[[nodiscard]] _CCCL_DEVICE_API auto
make_group(const ::cooperative_groups::thread_block&, const _HierarchyLike& __hier_like)
{
  return this_block{__hier_like};
}

_CCCL_TEMPLATE(class _HierarchyLike, class _CgGroup = ::cooperative_groups::coalesced_group)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_HierarchyLike>)
[[nodiscard]] _CCCL_DEVICE_API auto
make_group(const ::cuda::std::type_identity_t<_CgGroup>& __cg_group, const _HierarchyLike& __hier_like)
{
  // todo(dabayer): CG's coalesced_group may be dynamically tiled, thus it's not exactly equivalent to CG's
  // coalesced_group. We should probably just return an ordinary generic_group that would be able to handle this.
  _CCCL_ASSERT(__coalesced_mapping_result{}.unit_count() == __cg_group.size(),
               "CG coalesced group can't be partitioned for now");
  return coalesced_group{__hier_like};
}

_CCCL_TEMPLATE(unsigned _Size, class _ParentT, class _HierarchyLike)
_CCCL_REQUIRES(__is_or_has_hierarchy_member_v<_HierarchyLike>)
[[nodiscard]] _CCCL_DEVICE_API auto
make_group(const ::cooperative_groups::thread_block_tile<_Size, _ParentT>&, const _HierarchyLike& __hier_like)
{
  if constexpr (_Size == 1 && ::cuda::std::is_void_v<_ParentT>)
  {
    return this_thread{__hier_like};
  }
  else if constexpr (_Size < 32 && ::cuda::std::is_same_v<_ParentT, ::cooperative_groups::thread_block>)
  {
    return generic_group{
      gpu_thread,
      this_warp{__hier_like},
      group_by{::cuda::std::integral_constant<::cuda::std::size_t, _Size>{}},
      lane_synchronizer{}};
  }
  else if constexpr (_Size == 32 && ::cuda::std::is_same_v<_ParentT, ::cooperative_groups::thread_block>)
  {
    return this_warp{__hier_like};
  }
  else
  {
    static_assert(::cuda::std::__always_false_v<_ParentT>,
                  "make_group has not been implemented for this thread_block_tile CG group yet");
  }
}

#    endif // _CCCL_HAS_COOPERATIVE_GROUPS()
} // namespace cuda::experimental::coop

#  endif // !_CCCL_DOXYGEN_INVOKED

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION()

#endif // _CUDA_EXPERIMENTAL_COOP___GROUP_MAKE_GROUP_CUH
