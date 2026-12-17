// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Sort segments shorter than the tiny-walk cutoff with one logical warp per segment.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/segmented_sort_lrb.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/warp_load.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cub/warp/warp_store.cuh>

#include <cuda/std/__functional/operations.h>
#include <cuda/std/__iterator/readable_traits.h>
#include <cuda/std/__type_traits/conditional.h>

CUB_NAMESPACE_BEGIN

namespace detail::segmented_sort_lrb
{
// Keys-only sort of one segment per logical warp of 1, 2, or 4 threads.
template <typename Key>
struct agent_tiny_sort
{
  static constexpr int items_per_thread  = tiny_walk_constants::items_per_thread;
  static constexpr int threads_per_block = tiny_walk_constants::threads_per_block;
  static_assert(tiny_walk_constants::max_threads_per_segment == 4,
                "temp_storage provides logical warps of 1, 2, and 4 threads");
  static_assert(threads_per_block % tiny_walk_constants::max_threads_per_segment == 0);

  template <int LogicalWarpThreads>
  struct logical_warp
  {
    using load_t  = WarpLoad<Key, items_per_thread, WARP_LOAD_TRANSPOSE, LogicalWarpThreads>;
    using sort_t  = WarpMergeSort<Key, items_per_thread, LogicalWarpThreads>;
    using store_t = WarpStore<Key, items_per_thread, WARP_STORE_DIRECT, LogicalWarpThreads>;
    union temp_storage
    {
      typename load_t::TempStorage load;
      typename sort_t::TempStorage sort;
      typename store_t::TempStorage store;
    };
  };

  // Every logical warp size reuses the same bytes, with one slot per logical warp in the block.
  union temp_storage
  {
    typename logical_warp<1>::temp_storage threads_1[threads_per_block];
    typename logical_warp<2>::temp_storage threads_2[threads_per_block / 2];
    typename logical_warp<4>::temp_storage threads_4[threads_per_block / 4];
  };

  template <int LogicalWarpThreads>
  [[nodiscard]] _CCCL_DEVICE_API static typename logical_warp<LogicalWarpThreads>::temp_storage&
  slot(temp_storage& storage)
  {
    const int logical_warp_idx = static_cast<int>(threadIdx.x) / LogicalWarpThreads;
    if constexpr (LogicalWarpThreads == 1)
    {
      return storage.threads_1[logical_warp_idx];
    }
    else if constexpr (LogicalWarpThreads == 2)
    {
      return storage.threads_2[logical_warp_idx];
    }
    else
    {
      static_assert(LogicalWarpThreads == 4);
      return storage.threads_4[logical_warp_idx];
    }
  }

  // Every thread of the warp calls this with the same LogicalWarpThreads. Logical warps without a
  // segment pass is_valid = false and still take part in the collectives with zero keys.
  // The segment holds at most LogicalWarpThreads * items_per_thread keys. in and out may be the same buffer:
  // every key of the segment is in registers before the first key is stored.
  // The load and the sort alias one slot. No barrier is needed between them: each merge round synchronizes the
  // logical warp before it writes the slot, and the store uses no shared memory. Callers synchronize the warp
  // before the slot is reused.
  template <int LogicalWarpThreads, bool Descending, typename BeginIterator, typename EndIterator>
  _CCCL_DEVICE_API static void sort_segment(
    temp_storage& storage,
    unsigned segment_id,
    bool is_valid,
    BeginIterator begins,
    EndIterator ends,
    const Key* in,
    Key* out)
  {
    const ::cuda::std::conditional_t<Descending, ::cuda::std::greater<Key>, ::cuda::std::less<Key>> compare_op{};
    using warp_t    = logical_warp<LogicalWarpThreads>;
    using offset_t  = ::cuda::std::iter_value_t<BeginIterator>;
    auto& slot_tile = slot<LogicalWarpThreads>(storage);
    // Read the offset by value: begins may yield a proxy reference.
    const offset_t begin = is_valid ? static_cast<offset_t>(begins[segment_id]) : offset_t{};
    const int num_keys   = is_valid ? static_cast<int>(ends[segment_id] - begin) : 0;
    Key keys[items_per_thread];
    typename warp_t::load_t(slot_tile.load).Load(in + begin, keys, num_keys);
    typename warp_t::sort_t(slot_tile.sort).Sort(keys, compare_op, num_keys);
    typename warp_t::store_t(slot_tile.store).Store(out + begin, keys, num_keys);
  }
};
} // namespace detail::segmented_sort_lrb

CUB_NAMESPACE_END
