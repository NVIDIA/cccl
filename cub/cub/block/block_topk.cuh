// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/block/specializations/block_topk_air.cuh>
#include <cub/block/specializations/block_topk_warp_select.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_same.h>

CUB_NAMESPACE_BEGIN

namespace detail
{
//! @brief Algorithm used for block-level top-k selection.
//!
//! The warp policies apply to partial-tile maximum selection on float keys with int values,
//! with 64 threads, two items per thread, and ``1 <= k <= 32`` and ``k < num_valid <= 96``.
//! All other inputs and operations use AIR.
enum class block_topk_algorithm
{
  //! Select the cutoff by radix histogramming.
  air,
  //! Select the cutoff with a warp sorting network.
  warp_select,
  //! For k < 32, try zero as the cutoff before running the warp sorting network.
  warp_select_with_zero_check
};

// TODO (elstehle): Add documentation
template <typename KeyT,
          int BlockDimX,
          int ItemsPerThread,
          typename ValueT                = NullType,
          block_topk_algorithm Algorithm = block_topk_algorithm::air>
class block_topk
{
  static constexpr bool use_warp_select =
    Algorithm != block_topk_algorithm::air && BlockDimX == 64 && ItemsPerThread == 2
    && ::cuda::std::is_same_v<KeyT, float> && ::cuda::std::is_same_v<ValueT, int>;

  using internal_block_topk_t = block_topk_air<KeyT, BlockDimX, ItemsPerThread, ValueT>;

  using warp_select_t = block_topk_warp_select<Algorithm == block_topk_algorithm::warp_select_with_zero_check>;

  struct air_storage
  {
    typename internal_block_topk_t::TempStorage topk_storage;
  };

  // Runtime k and num_valid can select either backend on successive calls using the same storage.
  struct warp_select_storage
  {
    typename warp_select_t::TempStorage warp_storage;
    typename internal_block_topk_t::TempStorage topk_storage;
  };

public:
  struct TempStorage : ::cuda::std::conditional_t<use_warp_select, warp_select_storage, air_storage>
  {};

private:
  TempStorage& storage;

public:
  _CCCL_DEVICE_API _CCCL_FORCEINLINE block_topk(TempStorage& storage)
      : storage(storage)
  {}

  template <bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  max_pairs(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int k, int num_valid)
  {
    if constexpr (use_warp_select && !IsFullTile)
    {
      if (warp_select_t::supports(k, num_valid))
      {
        warp_select_t::select_pairs(storage.warp_storage, keys, values, k, num_valid);
        return;
      }
    }
    internal_block_topk_t(storage.topk_storage)
      .template select_pairs<detail::topk::select::max, IsFullTile>(keys, values, k, num_valid);
  }

  template <bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_keys(KeyT (&keys)[ItemsPerThread], int k, int num_valid)
  {
    internal_block_topk_t(storage.topk_storage)
      .template select_keys<detail::topk::select::max, IsFullTile>(keys, k, num_valid);
  }

  template <bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  min_pairs(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int k, int num_valid)
  {
    internal_block_topk_t(storage.topk_storage)
      .template select_pairs<detail::topk::select::min, IsFullTile>(keys, values, k, num_valid);
  }

  template <bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_keys(KeyT (&keys)[ItemsPerThread], int k, int num_valid)
  {
    internal_block_topk_t(storage.topk_storage)
      .template select_keys<detail::topk::select::min, IsFullTile>(keys, k, num_valid);
  }
};
} // namespace detail

CUB_NAMESPACE_END
