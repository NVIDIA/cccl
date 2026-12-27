// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

//! \file
//! Constants and buffer size computations for bulk copies from global to shared memory.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/util_namespace.cuh>

#include <cuda/__cmath/round_up.h>
#include <cuda/__memory/is_valid_alignment.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__limits/numeric_limits.h>

CUB_NAMESPACE_BEGIN

namespace detail
{
// This should stay an implementation detail even when below functions become public.
inline constexpr int bulk_copy_min_align = 16;

// Maximum pending transaction count (bytes) of an mbarrier phase; the same for `.layout::v0` and `.layout::v1`.
inline constexpr int mbarrier_max_tx_count = (1 << 20) - 1;

//! @brief Returns the alignment needed for the shared memory destination buffer of BlockLoadToShared.
//! @tparam T
//!   Value type to be loaded.
template <typename T>
_CCCL_HOST_DEVICE_API constexpr int LoadToSharedBufferAlignBytes()
{
  return (::cuda::std::max) (int{alignof(T)}, detail::bulk_copy_min_align);
}

//! @brief Returns the size needed for the shared memory destination buffer of BlockLoadToShared.
//! @tparam T
//!   Value type to be loaded.
//! @tparam GmemAlign
//!   Guaranteed alignment in bytes of the source range (both begin and end) in global memory
//! @param[in] num_items
//!   Size of the source range in global memory
template <typename T, ::cuda::std::size_t GmemAlign = alignof(T)>
_CCCL_HOST_DEVICE_API constexpr int LoadToSharedBufferSizeBytes(::cuda::std::size_t num_items)
{
  static_assert(::cuda::__is_valid_alignment<T>(GmemAlign));
  _CCCL_ASSERT(num_items <= ::cuda::std::size_t{(::cuda::std::numeric_limits<int>::max)()},
               "num_items must fit into an int");
  const int num_bytes = static_cast<int>(num_items) * int{sizeof(T)};
  if constexpr (GmemAlign >= static_cast<::cuda::std::size_t>(detail::bulk_copy_min_align))
  {
    return num_bytes;
  }
  const int extra_space = (num_bytes == 0) ? 0 : detail::bulk_copy_min_align;
  return ::cuda::round_up(num_bytes, detail::bulk_copy_min_align) + extra_space;
}
} // namespace detail

CUB_NAMESPACE_END
