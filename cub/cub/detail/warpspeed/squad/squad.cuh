// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/arch_constants.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__coop/__group/generic_group.h>
#include <cuda/__coop/__group/group_view.h>
#include <cuda/__coop/__group/make_group.h>
#include <cuda/__coop/__group/mapping/group_as.h>
#include <cuda/__coop/__group/synchronizer/interwarp_synchronizer.h>
#include <cuda/__coop/__group/this_group.h>
#include <cuda/__hierarchy/hierarchy_dimensions.h>
#include <cuda/__hierarchy/hierarchy_levels.h>
#include <cuda/__hierarchy/level_dimensions.h>
#include <cuda/__memcpy_async/make_warp_uniform.h>
#include <cuda/std/__utility/integer_sequence.h>

CUB_NAMESPACE_BEGIN

namespace detail::warpspeed
{
// All warps enter the partition together. Make the uniformity of the warp rank visible to the compiler
// before group_as branches on it, so it can also prove that each role executes with full warps.
template <class Counts>
struct squad_mapping
{
  template <class Block, class Mapping>
  _CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto
  map(const ::cuda::warp_level& unit, const Block& block, const Mapping& initial) const
  {
    const auto rank = ::cuda::device::__make_warp_uniform(initial.unit_rank());
    const Mapping uniform{initial.group_count(), initial.group_rank(), initial.unit_count(), rank, initial.lane_mask()};
    return ::cuda::__coop::group_as{Counts{}}.map(unit, block, uniform);
  }
};

// A squad is a group of consecutive warps with its own barrier. Reserve barrier zero for the entire block.
template <int... Warps, int... Ranks>
_CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto make_squad(::cuda::std::integer_sequence<int, Ranks...>)
{
  using counts   = ::cuda::std::index_sequence<Warps...>;
  using barriers = ::cuda::std::integer_sequence<int, (Ranks + 1)...>;
  constexpr ::cuda::hierarchy hierarchy{::cuda::block_dims<(Warps + ...) * warp_threads>()};
  const ::cuda::__coop::this_block block{hierarchy};
  return ::cuda::__coop::make_group<::cuda::__coop::generic_group>(
    ::cuda::warp, block, squad_mapping<counts>{}, ::cuda::__coop::interwarp_synchronizer{barriers{}});
}

// The warp counts in role order determine the mapping and the resulting group type.
template <int... Warps>
_CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API auto make_squad()
{
  return _CUB::detail::warpspeed::make_squad<Warps...>(::cuda::std::make_integer_sequence<int, sizeof...(Warps)>{});
}
} // namespace detail::warpspeed

CUB_NAMESPACE_END
