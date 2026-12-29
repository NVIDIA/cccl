// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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

#include <cub/agent/agent_merge_sort.cuh>
#include <cub/block/block_load_to_shared.cuh>
#include <cub/block/block_merge_sort.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/bulk_copy.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/iterator/cache_modified_input_iterator.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_namespace.cuh>

#include <thrust/type_traits/unwrap_contiguous_iterator.h>

#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/span>

CUB_NAMESPACE_BEGIN
namespace detail::merge
{
// TODO(bgruber): can we unify this one with AgentMerge in agent_merge_sort.cuh?
// TODO(bgruber): pass a merge_policy by value instead of individual template parameters in C++20
template <int ThreadsPerBlock,
          int ItemsPerThread,
          CacheLoadModifier LoadModifier,
          BlockStoreAlgorithm StoreAlgorithm,
          bool UseBl2ShForKeys,
          bool UseBl2ShForItems,
          bool Unroll,
          typename KeysIt1,
          typename ItemsIt1,
          typename KeysIt2,
          typename ItemsIt2,
          typename KeysOutputIt,
          typename ItemsOutputIt,
          typename Offset,
          typename CompareOp>
struct agent_t
{
  static constexpr int threads_per_block = ThreadsPerBlock; // also used for kernel launch bounds and dispatch logic
  static constexpr int items_per_tile    = ItemsPerThread * ThreadsPerBlock; // also used by dispatch logic

  // The serial merge produces the items in a blocked arrangement
  static_assert(StoreAlgorithm != BLOCK_STORE_STRIPED,
                "MergePolicy: store_algorithm must not be BLOCK_STORE_STRIPED, since the merge produces a blocked "
                "arrangement");

  // key and value type are taken from the first input sequence (consistent with old Thrust behavior)
  using key_type  = it_value_t<KeysIt1>;
  using item_type = it_value_t<ItemsIt1>;

  // Bulk copy loads both input ranges as raw memory into one shared memory buffer of the value type of the first range
  static_assert(!UseBl2ShForKeys
                  || (THRUST_NS_QUALIFIER::is_contiguous_iterator_v<KeysIt1>
                      && THRUST_NS_QUALIFIER::is_contiguous_iterator_v<KeysIt2>
                      && ::cuda::std::is_same_v<key_type, it_value_t<KeysIt2>>),
                "MergePolicy: use_bulk_copy_for_keys requires both key ranges to be contiguous and have the same value "
                "type");
  static_assert(!UseBl2ShForItems
                  || (THRUST_NS_QUALIFIER::is_contiguous_iterator_v<ItemsIt1>
                      && THRUST_NS_QUALIFIER::is_contiguous_iterator_v<ItemsIt2>
                      && ::cuda::std::is_same_v<item_type, it_value_t<ItemsIt2>>),
                "MergePolicy: use_bulk_copy_for_values requires both value ranges to be contiguous and have the same "
                "value type");

  // Bulk copy copies the bytes of the input ranges
  static_assert(!UseBl2ShForKeys || ::cuda::is_trivially_copyable_v<key_type>,
                "MergePolicy: use_bulk_copy_for_keys requires a trivially copyable key type");
  static_assert(!UseBl2ShForItems || ::cuda::is_trivially_copyable_v<item_type>,
                "MergePolicy: use_bulk_copy_for_values requires a trivially copyable value type");
  // Bulk copy loads both input ranges into one shared memory buffer, which is then indexed as one array. The second
  // range only starts at a multiple of the type's size if the size equals the alignment.
  static_assert(!UseBl2ShForKeys || sizeof(key_type) == alignof(key_type),
                "MergePolicy: use_bulk_copy_for_keys requires a key type whose size equals its alignment");
  static_assert(!UseBl2ShForItems || sizeof(item_type) == alignof(item_type),
                "MergePolicy: use_bulk_copy_for_values requires a value type whose size equals its alignment");

  using block_load_to_shared = BlockLoadToShared<ThreadsPerBlock>;
  using block_store_keys     = BlockStore<key_type, ThreadsPerBlock, ItemsPerThread, StoreAlgorithm>;
  using block_store_items    = BlockStore<item_type, ThreadsPerBlock, ItemsPerThread, StoreAlgorithm>;

  static constexpr int bl2sh_minimum_align = _CUB::detail::LoadToSharedBufferAlignBytes<char>();

  template <typename ValueT>
  struct alignas(_CUB::detail::LoadToSharedBufferAlignBytes<ValueT>()) buffer_t
  {
    // Need extra bytes of padding for TMA because this static buffer has to hold the two dynamically sized buffers.
    static constexpr int bytes_needed = _CUB::detail::LoadToSharedBufferSizeBytes<ValueT>(items_per_tile + 1ULL)
                                      + (alignof(ValueT) < bl2sh_minimum_align ? 2 * bl2sh_minimum_align : 0);

    char c_array[bytes_needed];
  };

  struct temp_storages_without_bl2sh
  {
    using keys_smem  = ::cuda::std::conditional_t<UseBl2ShForKeys, buffer_t<key_type>, key_type[items_per_tile + 1]>;
    using items_smem = ::cuda::std::conditional_t<UseBl2ShForItems, buffer_t<item_type>, item_type[items_per_tile + 1]>;
    union
    {
      typename block_store_keys::TempStorage store_keys;
      typename block_store_items::TempStorage store_items;
      keys_smem keys_shared;
      items_smem items_shared;
    };
  };

  // inherit from data storage, so it's positioned at the start of the shared memory
  struct temp_storages_with_bl2sh : temp_storages_without_bl2sh
  {
    typename block_load_to_shared::TempStorage load2sh;
  };

  using temp_storages = ::cuda::std::
    conditional_t<UseBl2ShForKeys || UseBl2ShForItems, temp_storages_with_bl2sh, temp_storages_without_bl2sh>;

  using TempStorage = Uninitialized<temp_storages>;

  // Per thread data
  temp_storages& storage;
  KeysIt1 keys1_in;
  ItemsIt1 items1_in;
  Offset keys1_count;
  KeysIt2 keys2_in;
  ItemsIt2 items2_in;
  Offset keys2_count;
  KeysOutputIt keys_out;
  ItemsOutputIt items_out;
  CompareOp compare_op;
  Offset* key1_beg_offsets;

  template <bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void consume_tile(Offset tile_idx, Offset tile_base, int num_remaining)
  {
    const Offset diag0 = items_per_tile * tile_idx;
    Offset diag1       = diag0 + items_per_tile;
    if constexpr (IsFullTile)
    {
      _CCCL_ASSERT(diag1 <= keys1_count + keys2_count, "");
    }
    else
    {
      diag1 = keys1_count + keys2_count;
    }

    // compute bounding box for keys1 & keys2
    const Offset keys1_beg = key1_beg_offsets[tile_idx + 0];
    const Offset keys1_end = key1_beg_offsets[tile_idx + 1];
    const Offset keys2_beg = diag0 - keys1_beg;
    const Offset keys2_end = diag1 - keys1_end;

    // number of keys per tile
    const int keys1_count_tile = static_cast<int>(keys1_end - keys1_beg);
    const int keys2_count_tile = static_cast<int>(keys2_end - keys2_beg);
    if constexpr (IsFullTile) // NOLINT(bugprone-branch-clone)
    {
      _CCCL_ASSERT(keys1_count_tile + keys2_count_tile == items_per_tile, "");
    }
    else
    {
      _CCCL_ASSERT(keys1_count_tile + keys2_count_tile == num_remaining, "");
    }

    [[maybe_unused]] auto load2sh = [&] { // NOLINT(misc-const-correctness)
      if constexpr (UseBl2ShForKeys || UseBl2ShForItems)
      {
        return block_load_to_shared{storage.load2sh};
      }
      else
      {
        return NullType{};
      }
    }();

    using ::cuda::std::data;

    key_type keys_loc[ItemsPerThread];
    key_type* keys1_shared;
    key_type* keys2_shared;
    int keys2_offset;
    if constexpr (UseBl2ShForKeys)
    {
      const ::cuda::std::span keys1_src{
        THRUST_NS_QUALIFIER::unwrap_contiguous_iterator(keys1_in + keys1_beg),
        static_cast<::cuda::std::size_t>(keys1_count_tile),
      };
      const ::cuda::std::span keys2_src{
        THRUST_NS_QUALIFIER::unwrap_contiguous_iterator(keys2_in + keys2_beg),
        static_cast<::cuda::std::size_t>(keys2_count_tile),
      };
      const ::cuda::std::span keys_buffers{storage.keys_shared.c_array};
      const auto keys1_buffer =
        keys_buffers.first(_CUB::detail::LoadToSharedBufferSizeBytes<key_type>(keys1_count_tile));
      const auto keys2_buffer =
        keys_buffers.last(_CUB::detail::LoadToSharedBufferSizeBytes<key_type>(keys2_count_tile));
      _CCCL_ASSERT(keys1_buffer.end() <= keys2_buffer.begin(),
                   "Keys buffer needs to be appropriately sized (internal)");
      keys1_shared = ::cuda::std::data(load2sh.CopyAsync(keys1_buffer, keys1_src));
      keys2_shared = ::cuda::std::data(load2sh.CopyAsync(keys2_buffer, keys2_src));
      auto token   = load2sh.Commit();
      // Needed for using keys1_shared as one big buffer including both ranges in SerialMerge
      keys2_offset = static_cast<int>(keys2_shared - keys1_shared);
      load2sh.Wait(::cuda::std::move(token));
    }
    else
    {
      const auto keys1_in_cm = _CUB::detail::try_make_cache_modified_iterator<LoadModifier>(keys1_in);
      const auto keys2_in_cm = _CUB::detail::try_make_cache_modified_iterator<LoadModifier>(keys2_in);
      _CUB::detail::merge_sort::gmem_to_reg<ThreadsPerBlock, IsFullTile>(
        keys_loc, keys1_in_cm + keys1_beg, keys2_in_cm + keys2_beg, keys1_count_tile, keys2_count_tile);
      keys1_shared = &storage.keys_shared[0];
      // Needed for using keys1_shared as one big buffer including both ranges in SerialMerge
      keys2_offset = keys1_count_tile;
      keys2_shared = keys1_shared + keys2_offset;
      _CUB::detail::merge_sort::reg_to_shared<ThreadsPerBlock>(keys1_shared, keys_loc);
      __syncthreads();
    }

    // Now find the merge path for each of the threads.
    // We can use int type here, because the number of items in shared memory is limited.
    int diag0_thread = ItemsPerThread * static_cast<int>(threadIdx.x); // NOLINT(misc-const-correctness)
    if constexpr (IsFullTile)
    {
      _CCCL_ASSERT(num_remaining == items_per_tile, "");
      _CCCL_ASSERT(diag0_thread < num_remaining, "");
    }
    else
    { // for partial tiles, clamp the thread diagonal to the valid items
      diag0_thread = (::cuda::std::min) (diag0_thread, num_remaining);
    }

    const int keys1_beg_thread =
      _CUB::MergePath(keys1_shared, keys2_shared, keys1_count_tile, keys2_count_tile, diag0_thread, compare_op);
    const int keys2_beg_thread = diag0_thread - keys1_beg_thread;

    const int keys1_count_thread = keys1_count_tile - keys1_beg_thread;
    const int keys2_count_thread = keys2_count_tile - keys2_beg_thread;

    // perform serial merge
    int indices[ItemsPerThread];
    _CUB::detail::serial_merge<Unroll>(
      keys1_shared,
      keys1_beg_thread,
      keys2_offset + keys2_beg_thread,
      keys1_count_thread,
      keys2_count_thread,
      keys_loc,
      indices,
      compare_op);

    // write keys
    __syncthreads(); // sync after reading from SMEM before so block store can use SMEM again
    if constexpr (IsFullTile)
    {
      block_store_keys{storage.store_keys}.Store(keys_out + tile_base, keys_loc);
    }
    else
    {
      block_store_keys{storage.store_keys}.Store(keys_out + tile_base, keys_loc, num_remaining);
    }

    // if items are provided, merge them
    static constexpr bool have_items = !::cuda::std::is_same_v<item_type, NullType>;
    if constexpr (have_items)
    {
      // Both of these are only needed when either keys or items or both use BlockLoadToShared introducing padding (that
      // can differ between the keys and items)
      [[maybe_unused]] const auto translate_indices = [&](int items2_offset) -> void {
        const int diff = items2_offset - keys2_offset;
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int i = 0; i < ItemsPerThread; ++i)
        {
          if (indices[i] >= keys2_offset)
          {
            indices[i] += diff;
          }
        }
      };
      // WAR for MSVC erroring ("declared but never referenced") despite [[maybe_unused]]
      (void) translate_indices;

      item_type items_loc[ItemsPerThread];
      item_type* items1_shared;
      if constexpr (UseBl2ShForItems)
      {
        const ::cuda::std::span items1_src{
          THRUST_NS_QUALIFIER::unwrap_contiguous_iterator(items1_in + keys1_beg),
          static_cast<::cuda::std::size_t>(keys1_count_tile),
        };
        const ::cuda::std::span items2_src{
          THRUST_NS_QUALIFIER::unwrap_contiguous_iterator(items2_in + keys2_beg),
          static_cast<::cuda::std::size_t>(keys2_count_tile),
        };
        const ::cuda::std::span items_buffers{storage.items_shared.c_array};
        const auto items1_buffer =
          items_buffers.first(_CUB::detail::LoadToSharedBufferSizeBytes<item_type>(keys1_count_tile));
        const auto items2_buffer =
          items_buffers.last(_CUB::detail::LoadToSharedBufferSizeBytes<item_type>(keys2_count_tile));
        _CCCL_ASSERT(items1_buffer.end() <= items2_buffer.begin(),
                     "Items buffer needs to be appropriately sized (internal)");
        // block_store_keys above uses shared memory, so make sure all threads are done before we write
        __syncthreads();
        items1_shared                  = ::cuda::std::data(load2sh.CopyAsync(items1_buffer, items1_src));
        const item_type* items2_shared = ::cuda::std::data(load2sh.CopyAsync(items2_buffer, items2_src));
        auto token                     = load2sh.Commit();
        const int items2_offset        = static_cast<int>(items2_shared - items1_shared);
        translate_indices(items2_offset);
        load2sh.Wait(::cuda::std::move(token));
      }
      else
      {
        {
          const auto items1_in_cm = _CUB::detail::try_make_cache_modified_iterator<LoadModifier>(items1_in);
          const auto items2_in_cm = _CUB::detail::try_make_cache_modified_iterator<LoadModifier>(items2_in);
          _CUB::detail::merge_sort::gmem_to_reg<ThreadsPerBlock, IsFullTile>(
            items_loc, items1_in_cm + keys1_beg, items2_in_cm + keys2_beg, keys1_count_tile, keys2_count_tile);
          __syncthreads(); // block_store_keys above uses SMEM, so make sure all threads are done before we write to it
          items1_shared = &storage.items_shared[0];
          if constexpr (UseBl2ShForKeys)
          {
            const int items2_offset = keys1_count_tile;
            translate_indices(items2_offset);
          }
          _CUB::detail::merge_sort::reg_to_shared<ThreadsPerBlock>(items1_shared, items_loc);
          __syncthreads();
        }
      }

      // gather items from shared mem
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        items_loc[i] = items1_shared[indices[i]];
      }
      __syncthreads();

      // write from reg to gmem
      if constexpr (IsFullTile)
      {
        block_store_items{storage.store_items}.Store(items_out + tile_base, items_loc);
      }
      else
      {
        block_store_items{storage.store_items}.Store(items_out + tile_base, items_loc, num_remaining);
      }
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()()
  {
    const Offset tile_idx  = blockIdx.x;
    const Offset tile_base = tile_idx * items_per_tile;
    const int items_in_tile =
      static_cast<int>((::cuda::std::min) (static_cast<Offset>(items_per_tile), keys1_count + keys2_count - tile_base));
    if (items_in_tile == items_per_tile)
    {
      consume_tile</* IsFullTile = */ true>(tile_idx, tile_base, items_per_tile);
    }
    else
    {
      consume_tile</* IsFullTile = */ false>(tile_idx, tile_base, items_in_tile);
    }
  }
};
} // namespace detail::merge
CUB_NAMESPACE_END
