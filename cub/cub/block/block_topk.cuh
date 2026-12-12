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
#include <cub/detail/null_type.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/util_namespace.cuh>

CUB_NAMESPACE_BEGIN

namespace detail
{
// TODO (elstehle): Add documentation
template <typename KeyT, int BlockDimX, int ItemsPerThread, typename ValueT = NullType>
class block_topk
{
  using internal_block_topk_t = block_topk_air<KeyT, BlockDimX, ItemsPerThread, ValueT>;

public:
  struct TempStorage
  {
    typename internal_block_topk_t::TempStorage topk_storage;
  };

private:
  TempStorage& storage;

public:
  _CCCL_DEVICE_API _CCCL_FORCEINLINE block_topk(TempStorage& storage)
      : storage(storage)
  {}

  template <bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void max_pairs(
    KeyT (&keys)[ItemsPerThread],
    ValueT (&values)[ItemsPerThread],
    int k,
    int num_valid,
    int begin_bit = 0,
    int end_bit   = sizeof(KeyT) * 8)
  {
    internal_block_topk_t(storage.topk_storage)
      .template select_pairs<detail::topk::select::max, IsFullTile>(keys, values, k, num_valid, begin_bit, end_bit);
  }

  template <bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  max_keys(KeyT (&keys)[ItemsPerThread], int k, int num_valid, int begin_bit = 0, int end_bit = sizeof(KeyT) * 8)
  {
    internal_block_topk_t(storage.topk_storage)
      .template select_keys<detail::topk::select::max, IsFullTile>(keys, k, num_valid, begin_bit, end_bit);
  }

  template <bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void min_pairs(
    KeyT (&keys)[ItemsPerThread],
    ValueT (&values)[ItemsPerThread],
    int k,
    int num_valid,
    int begin_bit = 0,
    int end_bit   = sizeof(KeyT) * 8)
  {
    internal_block_topk_t(storage.topk_storage)
      .template select_pairs<detail::topk::select::min, IsFullTile>(keys, values, k, num_valid, begin_bit, end_bit);
  }

  template <bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  min_keys(KeyT (&keys)[ItemsPerThread], int k, int num_valid, int begin_bit = 0, int end_bit = sizeof(KeyT) * 8)
  {
    internal_block_topk_t(storage.topk_storage)
      .template select_keys<detail::topk::select::min, IsFullTile>(keys, k, num_valid, begin_bit, end_bit);
  }
};
} // namespace detail

CUB_NAMESPACE_END
