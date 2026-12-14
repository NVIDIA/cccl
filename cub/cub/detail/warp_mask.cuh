// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

//! \file
//! Member mask of a logical warp.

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
#include <cub/warp/warp_utils.cuh>

#include <cuda/__cmath/pow2.h>

CUB_NAMESPACE_BEGIN

/**
 * @brief Returns the warp mask for a logical warp of @p LogicalWarpThreads threads
 *
 * @par
 * If the number of threads assigned to the logical warp is not a power of two, it's assumed that only one logical warp
 * exists within the hardware warp.
 *
 * @pre @p LogicalWarpThreads must be in the range [1, 32].
 * @pre @p warp_id must be less than `32 / LogicalWarpThreads`.
 * @pre If @p LogicalWarpThreads is not a power of two, @p warp_id must be zero.
 *
 * @tparam LogicalWarpThreads The number of threads per logical warp
 *                            (may be less than the number of hardware warp threads).
 * @param warp_id Index of the logical warp within the hardware warp.
 */
template <int LogicalWarpThreads>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE unsigned WarpMask([[maybe_unused]] unsigned warp_id)
{
  static_assert(detail::is_valid_logical_warp_size_v<LogicalWarpThreads>, "invalid logical warp size");
  _CCCL_ASSERT(warp_id < detail::warp_threads / LogicalWarpThreads, "invalid logical warp id");

  constexpr bool is_pow_of_two   = ::cuda::is_power_of_two(LogicalWarpThreads);
  constexpr bool is_arch_warp    = LogicalWarpThreads == detail::warp_threads;
  constexpr unsigned member_mask = 0xFFFFFFFFu >> (detail::warp_threads - LogicalWarpThreads);

  if constexpr (is_pow_of_two && !is_arch_warp)
  {
    return member_mask << (warp_id * LogicalWarpThreads);
  }
  else
  {
    _CCCL_ASSERT(warp_id == 0, "non-power-of-two or full-warp sizes require warp_id to be zero");
    return member_mask;
  }
}

CUB_NAMESPACE_END
