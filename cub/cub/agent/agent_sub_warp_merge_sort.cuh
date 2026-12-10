// SPDX-FileCopyrightText: Copyright (c) 2011-2021, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/block/block_merge_sort.cuh>
#include <cub/block/radix_rank_sort_operations.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/iterator/cache_modified_input_iterator.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/warp_load.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cub/warp/warp_store.cuh>

#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_same.h>

#include <nv/target>

CUB_NAMESPACE_BEGIN

namespace detail
{
// TODO(bgruber): drop in CCCL 4.0
template <int ThreadsPerBlock,
          int WarpThreadsArg,
          int ItemsPerThreadArg,
          cub::WarpLoadAlgorithm LoadAlgorithmArg   = cub::WARP_LOAD_DIRECT,
          cub::CacheLoadModifier LoadModifierArg    = cub::LOAD_LDG,
          cub::WarpStoreAlgorithm StoreAlgorithmArg = cub::WARP_STORE_DIRECT>
struct agent_sub_warp_merge_sort_policy
{
  static constexpr int BLOCK_THREADS      = ThreadsPerBlock;
  static constexpr int WARP_THREADS       = WarpThreadsArg;
  static constexpr int ITEMS_PER_THREAD   = ItemsPerThreadArg;
  static constexpr int ITEMS_PER_TILE     = WARP_THREADS * ITEMS_PER_THREAD;
  static constexpr int SEGMENTS_PER_BLOCK = BLOCK_THREADS / WARP_THREADS;

  static constexpr cub::WarpLoadAlgorithm LOAD_ALGORITHM   = LoadAlgorithmArg;
  static constexpr cub::CacheLoadModifier LOAD_MODIFIER    = LoadModifierArg;
  static constexpr cub::WarpStoreAlgorithm STORE_ALGORITHM = StoreAlgorithmArg;
};
} // namespace detail

//! Deprecated [Since 3.5]
template <int ThreadsPerBlock,
          int WarpThreadsArg,
          int ItemsPerThreadArg,
          cub::WarpLoadAlgorithm LoadAlgorithmArg   = cub::WARP_LOAD_DIRECT,
          cub::CacheLoadModifier LoadModifierArg    = cub::LOAD_LDG,
          cub::WarpStoreAlgorithm StoreAlgorithmArg = cub::WARP_STORE_DIRECT>
using AgentSubWarpMergeSortPolicy
  CCCL_DEPRECATED_BECAUSE("Use the tuning API for DeviceSegmentedSort") = detail::agent_sub_warp_merge_sort_policy<
    ThreadsPerBlock,
    WarpThreadsArg,
    ItemsPerThreadArg,
    LoadAlgorithmArg,
    LoadModifierArg,
    StoreAlgorithmArg>;

namespace detail::sub_warp_merge_sort
{
/**
 * @brief AgentSubWarpSort implements a sub-warp merge sort.
 *
 * This agent can work with any power of two number of threads, not exceeding
 * 32. The number of threads is defined in the `PolicyT::WARP_THREADS`. Virtual
 * warp of `PolicyT::WARP_THREADS` will efficiently load data using
 * `PolicyT::LOAD_ALGORITHM`, sort it using `WarpMergeSort`, and store it back
 * using `PolicyT::STORE_ALGORITHM`.
 *
 * @tparam IsDescending
 *   Whether or not the sorted-order is high-to-low
 *
 * @tparam PolicyT
 *   Chained tuning policy
 *
 * @tparam KeyT
 *   Key type
 *
 * @tparam ValueT
 *   Value type
 *
 * @tparam OffsetT
 *   Signed integer type for global offsets
 *
 * @tparam SortedPrefix
 *   Number of leading items already sorted in the requested order. If a
 *   segment is shorter, the whole segment is already sorted.
 */
template <bool IsDescending, typename PolicyT, typename KeyT, typename ValueT, typename OffsetT, int SortedPrefix = 0>
class AgentSubWarpSort
{
  using traits           = detail::radix::traits_t<KeyT>;
  using bit_ordered_type = typename traits::bit_ordered_type;

  static constexpr int warp_threads     = PolicyT::WARP_THREADS;
  static constexpr int items_per_thread = PolicyT::ITEMS_PER_THREAD;
  static constexpr int segment_capacity = warp_threads * items_per_thread;
  static_assert(0 <= SortedPrefix && SortedPrefix <= segment_capacity,
                "The sorted prefix must fit in the segment tile");

  static constexpr int suffix_capacity = segment_capacity - SortedPrefix;
  static constexpr int sort_items_per_thread =
    suffix_capacity == 0 ? 1 : (suffix_capacity + warp_threads - 1) / warp_threads;

  struct BinaryOpT
  {
    // __half and __nv_bfloat16 are handled here and not by overloads, because <cuda_fp16.h> and <cuda_bf16.h> may not
    // be included yet. Their functions are called unqualified so that lookup happens when T is known.
    template <typename T>
    _CCCL_DEVICE_API bool operator()(T lhs, T rhs) const noexcept
    {
#if _CCCL_HAS_NVFP16()
      if constexpr (::cuda::std::is_same_v<T, __half>)
      {
        // Need to explicitly cast to float for SM <= 52.
        if constexpr (IsDescending)
        {
          NV_IF_ELSE_TARGET(NV_PROVIDES_SM_53,
                            (return __hgt(lhs, rhs);), // NOLINT(cccl-avoid-adl)
                            (return __half2float(lhs) > __half2float(rhs);));
        }
        else
        {
          NV_IF_ELSE_TARGET(NV_PROVIDES_SM_53,
                            (return __hlt(lhs, rhs);), // NOLINT(cccl-avoid-adl)
                            (return __half2float(lhs) < __half2float(rhs);));
        }
      }
      else
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
        if constexpr (::cuda::std::is_same_v<T, __nv_bfloat16>)
      {
        // Need to explicitly cast to float for SM < 80.
        if constexpr (IsDescending)
        {
          NV_IF_ELSE_TARGET(NV_PROVIDES_SM_80,
                            (return __hgt(lhs, rhs);),
                            (return __bfloat162float(lhs) > __bfloat162float(rhs);)); // NOLINT(cccl-avoid-adl)
        }
        else
        {
          NV_IF_ELSE_TARGET(NV_PROVIDES_SM_80,
                            (return __hlt(lhs, rhs);),
                            (return __bfloat162float(lhs) < __bfloat162float(rhs);)); // NOLINT(cccl-avoid-adl)
        }
      }
      else
#endif // _CCCL_HAS_NVBF16()
      {
        if constexpr (IsDescending)
        {
          return lhs > rhs;
        }
        else
        {
          return lhs < rhs;
        }
      }
      _CCCL_UNREACHABLE();
    }
  };

  template <typename T>
  _CCCL_DEVICE_API static bool equal(T lhs, T rhs)
  {
#if _CCCL_HAS_NVFP16()
    if constexpr (::cuda::std::is_same_v<T, __half>)
    {
      // Need to explicitly cast to float for SM <= 52.
      NV_IF_ELSE_TARGET(NV_PROVIDES_SM_53,
                        (return __heq(lhs, rhs);), // NOLINT(cccl-avoid-adl)
                        (return __half2float(lhs) == __half2float(rhs);));
    }
    else
#endif // _CCCL_HAS_NVFP16()
#if _CCCL_HAS_NVBF16()
      if constexpr (::cuda::std::is_same_v<T, __nv_bfloat16>)
    {
      // Need to explicitly cast to float for SM < 80.
      NV_IF_ELSE_TARGET(NV_PROVIDES_SM_80,
                        (return __heq(lhs, rhs);),
                        (return __bfloat162float(lhs) == __bfloat162float(rhs);)); // NOLINT(cccl-avoid-adl)
    }
    else
#endif // _CCCL_HAS_NVBF16()
    {
      return lhs == rhs;
    }
  }

public:
  static constexpr bool KEYS_ONLY = ::cuda::std::is_same_v<ValueT, cub::NullType>;

  static_assert(PolicyT::WARP_THREADS <= detail::warp_threads,
                "SegmentedSortSubWarpMergeSortPolicy: threads_per_warp must not exceed the warp size (32)");
  // WarpMergeSort expects and produces a blocked arrangement of items
  static_assert(PolicyT::LOAD_ALGORITHM != WARP_LOAD_STRIPED,
                "SegmentedSortSubWarpMergeSortPolicy: load_algorithm must not be WARP_LOAD_STRIPED, since the "
                "sub-warp merge sort requires a blocked arrangement");
  static_assert(PolicyT::STORE_ALGORITHM != WARP_STORE_STRIPED,
                "SegmentedSortSubWarpMergeSortPolicy: store_algorithm must not be WARP_STORE_STRIPED, since the "
                "sub-warp merge sort produces a blocked arrangement");

  using WarpMergeSortT = WarpMergeSort<KeyT, sort_items_per_thread, warp_threads, ValueT>;

  using KeysLoadItT  = try_make_cache_modified_iterator_t<PolicyT::LOAD_MODIFIER, const KeyT*>;
  using ItemsLoadItT = try_make_cache_modified_iterator_t<PolicyT::LOAD_MODIFIER, const ValueT*>;

  using WarpLoadKeysT  = cub::WarpLoad<KeyT, sort_items_per_thread, PolicyT::LOAD_ALGORITHM, warp_threads>;
  using WarpLoadItemsT = cub::WarpLoad<ValueT, sort_items_per_thread, PolicyT::LOAD_ALGORITHM, warp_threads>;

  using WarpStoreKeysT =
    cub::WarpStore<KeyT, PolicyT::ITEMS_PER_THREAD, PolicyT::STORE_ALGORITHM, PolicyT::WARP_THREADS>;
  using WarpStoreItemsT =
    cub::WarpStore<ValueT, PolicyT::ITEMS_PER_THREAD, PolicyT::STORE_ALGORITHM, PolicyT::WARP_THREADS>;

  struct merge_storage
  {
    KeyT keys[segment_capacity];
    ValueT values[KEYS_ONLY ? 1 : segment_capacity];
  };

  union _TempStorage
  {
    typename WarpLoadKeysT::TempStorage load_keys;
    typename WarpLoadItemsT::TempStorage load_items;
    typename WarpMergeSortT::TempStorage sort;
    typename WarpStoreKeysT::TempStorage store_keys;
    typename WarpStoreItemsT::TempStorage store_items;
    ::cuda::std::conditional_t<(SortedPrefix > 0), merge_storage, NullType> merge;
  };

  /// Alias wrapper allowing storage to be unioned
  using TempStorage = Uninitialized<_TempStorage>;

  _TempStorage& storage;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE explicit AgentSubWarpSort(TempStorage& temp_storage)
      : storage(temp_storage.Alias())
  {}

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void ProcessSegment(
    int segment_size, KeysLoadItT keys_input, KeyT* keys_output, ItemsLoadItT values_input, ValueT* values_output)
  {
    if constexpr (SortedPrefix == 0)
    {
      process_unsorted_segment(segment_size, keys_input, keys_output, values_input, values_output);
    }
    else
    {
      process_presorted_segment(segment_size, keys_input, keys_output, values_input, values_output);
    }
  }

private:
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void process_unsorted_segment(
    int segment_size, KeysLoadItT keys_input, KeyT* keys_output, ItemsLoadItT values_input, ValueT* values_output)
  {
    WarpMergeSortT warp_merge_sort(storage.sort);

    if (segment_size < 3)
    {
      ShortCircuit(
        warp_merge_sort.get_linear_tid(),
        segment_size,
        keys_input,
        keys_output,
        values_input,
        values_output,
        BinaryOpT{});
    }
    else
    {
      KeyT keys[PolicyT::ITEMS_PER_THREAD];
      ValueT values[PolicyT::ITEMS_PER_THREAD];

      KeyT oob_default = [&] {
        if constexpr (::cuda::std::is_same_v<bool, KeyT>)
        {
          // Traits<KeyT>::MAX_KEY for `bool` is 0xFF which is different from `true` and makes
          // comparison with oob unreliable.
          return !IsDescending;
        }
        else
        {
          // For FP64 the difference is:
          // Lowest() -> -1.79769e+308 = 00...00b -> TwiddleIn -> -0 = 10...00b
          // LOWEST   -> -nan          = 11...11b -> TwiddleIn ->  0 = 00...00b

          // Segmented sort doesn't support custom types at the moment.
          bit_ordered_type default_key_bits = IsDescending ? traits::min_raw_binary_key(identity_decomposer_t{})
                                                           : traits::max_raw_binary_key(identity_decomposer_t{});
          return reinterpret_cast<KeyT&>(default_key_bits);
        }
      }();

      WarpLoadKeysT(storage.load_keys).Load(keys_input, keys, segment_size, oob_default);
      ::__syncwarp(warp_merge_sort.get_member_mask());

      if (!KEYS_ONLY)
      {
        WarpLoadItemsT(storage.load_items).Load(values_input, values, segment_size);

        ::__syncwarp(warp_merge_sort.get_member_mask());
      }

      warp_merge_sort.Sort(keys, values, BinaryOpT{}, segment_size, oob_default);
      ::__syncwarp(warp_merge_sort.get_member_mask());

      WarpStoreKeysT(storage.store_keys).Store(keys_output, keys, segment_size);

      if (!KEYS_ONLY)
      {
        ::__syncwarp(warp_merge_sort.get_member_mask());
        WarpStoreItemsT(storage.store_items).Store(values_output, values, segment_size);
      }
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void process_presorted_segment(
    int segment_size, KeysLoadItT keys_input, KeyT* keys_output, ItemsLoadItT values_input, ValueT* values_output)
  {
    WarpMergeSortT suffix_sort(storage.sort);
    const int lane         = suffix_sort.get_linear_tid();
    const auto member_mask = suffix_sort.get_member_mask();

    if (segment_size <= SortedPrefix)
    {
      for (int item = lane; item < segment_size; item += warp_threads)
      {
        keys_output[item] = keys_input[item];
        if constexpr (!KEYS_ONLY)
        {
          values_output[item] = values_input[item];
        }
      }
      __syncwarp(member_mask);
      return;
    }

    const int suffix_size = segment_size - SortedPrefix;
    {
      KeyT suffix_keys[sort_items_per_thread];
      ValueT suffix_values[sort_items_per_thread];
      const auto suffix_keys_input = keys_input + SortedPrefix;
      WarpLoadKeysT(storage.load_keys).Load(suffix_keys_input, suffix_keys, suffix_size, suffix_keys_input[0]);
      __syncwarp(member_mask);

      if constexpr (!KEYS_ONLY)
      {
        const auto suffix_values_input = values_input + SortedPrefix;
        WarpLoadItemsT(storage.load_items).Load(suffix_values_input, suffix_values, suffix_size, suffix_values_input[0]);
        __syncwarp(member_mask);
      }

      suffix_sort.StableSort(suffix_keys, suffix_values, BinaryOpT{}, suffix_size);
      __syncwarp(member_mask);

      // Stage both runs before writing any output, including for in-place sorts.
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int item = lane; item < SortedPrefix; item += warp_threads)
      {
        storage.merge.keys[item] = keys_input[item];
        if constexpr (!KEYS_ONLY)
        {
          storage.merge.values[item] = values_input[item];
        }
      }

      _CCCL_PRAGMA_UNROLL_FULL()
      for (int item = 0; item < sort_items_per_thread; ++item)
      {
        const int index = lane * sort_items_per_thread + item;
        if (index < suffix_size)
        {
          storage.merge.keys[SortedPrefix + index] = suffix_keys[item];
          if constexpr (!KEYS_ONLY)
          {
            storage.merge.values[SortedPrefix + index] = suffix_values[item];
          }
        }
      }
    }
    __syncwarp(member_mask);

    const BinaryOpT compare{};
    const int output_begin = lane * items_per_thread;
    const int diagonal     = output_begin < segment_size ? output_begin : segment_size;
    int prefix_index       = cub::MergePath(
      storage.merge.keys, storage.merge.keys + SortedPrefix, SortedPrefix, suffix_size, diagonal, compare);
    int suffix_index = SortedPrefix + diagonal - prefix_index;
    KeyT keys[items_per_thread];
    ValueT values[items_per_thread];
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int item = 0; item < items_per_thread; ++item)
    {
      // The store may transpose the entire register tile before guarding the
      // global write. Fill unused slots from a valid element of the prefix.
      int index = 0;
      if (output_begin + item < segment_size)
      {
        const bool take_prefix =
          prefix_index < SortedPrefix
          && (suffix_index == segment_size
              || !compare(storage.merge.keys[suffix_index], storage.merge.keys[prefix_index]));
        index = take_prefix ? prefix_index++ : suffix_index++;
      }
      keys[item] = storage.merge.keys[index];
      if constexpr (!KEYS_ONLY)
      {
        values[item] = storage.merge.values[index];
      }
    }
    __syncwarp(member_mask);

    WarpStoreKeysT(storage.store_keys).Store(keys_output, keys, segment_size);
    __syncwarp(member_mask);
    if constexpr (!KEYS_ONLY)
    {
      WarpStoreItemsT(storage.store_items).Store(values_output, values, segment_size);
      __syncwarp(member_mask);
    }
  }

  /**
   * This method implements a shortcut for sorting less than three items.
   * Only the first thread of a virtual warp is used for soring.
   */
  template <typename CompareOpT>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void ShortCircuit(
    unsigned int linear_tid,
    OffsetT segment_size,
    KeysLoadItT keys_input,
    KeyT* keys_output,
    ItemsLoadItT values_input,
    ValueT* values_output,
    CompareOpT binary_op)
  {
    if (segment_size == 1)
    {
      if (linear_tid == 0)
      {
        if (keys_input.ptr != keys_output)
        {
          keys_output[0] = keys_input[0];
        }

        if (!KEYS_ONLY)
        {
          if (values_input.ptr != values_output)
          {
            values_output[0] = values_input[0];
          }
        }
      }
    }
    else if (segment_size == 2)
    {
      if (linear_tid == 0)
      {
        KeyT lhs = keys_input[0];
        KeyT rhs = keys_input[1];

        if (equal(lhs, rhs) || binary_op(lhs, rhs))
        {
          keys_output[0] = lhs;
          keys_output[1] = rhs;

          if (!KEYS_ONLY)
          {
            if (values_output != values_input.ptr)
            {
              values_output[0] = values_input[0];
              values_output[1] = values_input[1];
            }
          }
        }
        else
        {
          keys_output[0] = rhs;
          keys_output[1] = lhs;

          if (!KEYS_ONLY)
          {
            // values_output might be an alias for values_input, so
            // we have to use registers here

            const ValueT lhs_val = values_input[0];
            const ValueT rhs_val = values_input[1];

            values_output[0] = rhs_val;
            values_output[1] = lhs_val;
          }
        }
      }
    }
  }
};
} // namespace detail::sub_warp_merge_sort

CUB_NAMESPACE_END
