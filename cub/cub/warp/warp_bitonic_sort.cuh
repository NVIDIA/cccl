// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include <cub/detail/arch_constants.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/warp_utils.cuh>

#include <cuda/__cmath/pow2.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/__utility/static_for.h>
#include <cuda/__warp/warp_shuffle.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__bit/countr.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__type_traits/is_default_constructible.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_one_of.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/swap.h>

CUB_NAMESPACE_BEGIN

namespace detail
{
template <typename KeyT, int ItemsPerThread, int LogicalWarpThreads = detail::warp_threads, typename ValueT = NullType>
class WarpBitonicSortNetwork
{
  static_assert(::cuda::std::is_default_constructible_v<KeyT> && ::cuda::is_trivially_copyable_v<KeyT>);
  static_assert(::cuda::std::is_default_constructible_v<ValueT> && ::cuda::is_trivially_copyable_v<ValueT>);
  static_assert(detail::is_valid_logical_warp_size_v<LogicalWarpThreads>,
                "LogicalWarpThreads must not exceed the architectural warp size");
  // The sorting network exchanges items between lanes "lane" and "lane ^ stride", which only stays inside the
  // logical warp when its size is a power of two.
  static_assert(::cuda::is_power_of_two(LogicalWarpThreads), "LogicalWarpThreads must be a power of two");

public:
  _CCCL_DEVICE_API _CCCL_FORCEINLINE WarpBitonicSortNetwork()
  {
    _CCCL_ASSUME(lane >= 0);
  }

  //! @brief Sorts key-value pairs across a logical warp of threads.
  //!
  //! @par
  //! - Sort is not guaranteed to be stable. That is, suppose that `i` and `j` are equivalent: neither one is less than
  //!   the other. It is not guaranteed that the relative order of these two elements will be preserved by sort.
  //! - All threads in the calling logical warp must invoke this collective.
  //!
  //! @tparam CompareOp Comparison functor type
  //! @tparam Reverse If true, results are in reverse order
  //!
  //! @param[in,out] keys Keys to sort, in striped arrangement
  //! @param[in,out] values Values to sort (reordered to match key order). Unused when `ValueT` is `NullType`; may be
  //! `nullptr`
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  template <typename CompareOp, bool Reverse>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Sort(KeyT* keys, ValueT* values, CompareOp compare_op) const
  {
    sort_impl<CompareOp, Reverse, /*AllowMinMax=*/true>(keys, values, compare_op);
  }

  //! @brief Merges a bitonic sequence of key-value pairs across a logical warp of threads into a monotonic sequence.
  //!
  //! @par
  //! - All threads in the calling logical warp must invoke this collective.
  //!
  //! @tparam CompareOp Comparison functor type
  //! @tparam Reverse If true, results are in reverse order
  //!
  //! @param[in,out] keys Keys to merge, in striped arrangement. Input keys must form a bitonic sequence meeting one of
  //! these conditions:
  //!   (1) `ItemsPerThread` is a power of 2
  //!   (2) If `ItemsPerThread` is not a power of 2 and `Reverse` is false: the sequence must be reverse-sorted first,
  //!       then sorted
  //!   (3) If `ItemsPerThread` is not a power of 2 and `Reverse` is true: the sequence must be sorted first, then
  //!       reverse-sorted
  //! @param[in,out] values Values to merge (reordered to match key order). Unused when `ValueT` is `NullType`; may be
  //! `nullptr`
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  template <typename CompareOp, bool Reverse>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Merge(KeyT* keys, ValueT* values, CompareOp compare_op) const
  {
    merge_impl<CompareOp, Reverse, /*AllowMinMax=*/true>(keys, values, compare_op);
  }

  //! @brief Sorts key-value pairs across a logical warp of threads.
  //!
  //! @par
  //! - Sort is not guaranteed to be stable. That is, suppose that `i` and `j` are equivalent: neither one is less than
  //!   the other. It is not guaranteed that the relative order of these two elements will be preserved by sort.
  //! - All threads in the calling logical warp must invoke this collective.
  //! - All threads in the calling logical warp must agree on the same value for `valid_items`.
  //! - All items must be initialized, including those beyond `valid_items`. This applies to keys and, when `ValueT` is
  //!   not `NullType`, to values.
  //!
  //! @tparam CompareOp Comparison functor type
  //! @tparam Reverse If true, results are in reverse order
  //!
  //! @param[in,out] keys Keys to sort, in striped arrangement
  //! @param[in,out] values Values to sort (reordered to match key order). Unused when `ValueT` is `NullType`; may be
  //! `nullptr`.
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  //! @param[in] valid_items Total number of valid items across the logical warp
  template <typename CompareOp, bool Reverse>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Sort(KeyT* keys, ValueT* values, CompareOp compare_op, int valid_items) const
  {
    if (valid_items > first_half_len * LogicalWarpThreads)
    {
      // Keep single-compare inside partial-sort control flow to avoid extra predicate register pressure.
      SortFirstHalfT{}.template sort_impl<CompareOp, !Reverse, /*AllowMinMax=*/false>(keys, values, compare_op);
      SortSecondHalfT{}.template Sort<CompareOp, Reverse>(
        keys + first_half_len,
        (keys_only ? nullptr : values + first_half_len),
        compare_op,
        valid_items - (first_half_len * LogicalWarpThreads));
      Merge<CompareOp, Reverse>(keys, values, compare_op, valid_items);
    }
    else
    {
      SortFirstHalfT{}.template Sort<CompareOp, Reverse>(keys, values, compare_op, valid_items);
    }
  }

  //! @brief Merges a bitonic sequence of key-value pairs across a logical warp of threads into a monotonic sequence.
  //!
  //! @par
  //! - All threads in the calling logical warp must invoke this collective.
  //! - All threads in the calling logical warp must agree on the same value for `valid_items`.
  //! - All items must be initialized, including those beyond `valid_items`. This applies to keys and, when `ValueT` is
  //!   not `NullType`, to values.
  //!
  //! @tparam CompareOp Comparison functor type
  //! @tparam Reverse If true, results are in reverse order
  //!
  //! @param[in,out] keys Keys to merge, in striped arrangement. Input keys must form a bitonic sequence meeting one of
  //! these conditions:
  //!   (1) If `Reverse` is false: the sequence must be reverse-sorted first, then sorted
  //!   (2) If `Reverse` is true: the sequence must be sorted first, then reverse-sorted
  //! @param[in,out] values Values to merge (reordered to match key order). Unused when `ValueT` is `NullType`; may be
  //! `nullptr`
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  //! @param[in] valid_items Total number of valid items across the logical warp
  template <typename CompareOp, bool Reverse>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Merge(KeyT* keys, ValueT* values, CompareOp compare_op, int valid_items) const
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < second_half_len; ++i)
    {
      const int other_i      = i + first_half_len;
      KeyT& key              = keys[i];
      KeyT& other_key        = keys[other_i];
      const bool should_swap = Reverse ? compare_op(key, other_key) : compare_op(other_key, key);

      if (should_swap && (other_i * LogicalWarpThreads) + lane < valid_items)
      {
        using ::cuda::std::swap;
        swap(key, other_key);
        if constexpr (!keys_only)
        {
          swap(values[i], values[other_i]);
        }
      }
    }

    if (valid_items > first_half_len * LogicalWarpThreads)
    {
      SortFirstHalfT{}.template merge_impl<CompareOp, Reverse, /*AllowMinMax=*/false>(keys, values, compare_op);
      SortSecondHalfT{}.template Merge<CompareOp, Reverse>(
        keys + first_half_len,
        (keys_only ? nullptr : values + first_half_len),
        compare_op,
        valid_items - (first_half_len * LogicalWarpThreads));
    }
    else
    {
      SortFirstHalfT{}.template Merge<CompareOp, Reverse>(keys, values, compare_op, valid_items);
    }
  }

private:
  // WarpBitonicSort uses the lane index of its network to initialize the items beyond valid_items
  template <typename, int, int, typename>
  friend class WarpBitonicSort;

  template <typename, int, int, typename>
  friend class WarpBitonicSortNetwork;

  template <typename CompareOp, bool Reverse, bool AllowMinMax>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void sort_impl(KeyT* keys, ValueT* values, CompareOp compare_op) const
  {
    SortFirstHalfT{}.template sort_impl<CompareOp, !Reverse, AllowMinMax>(keys, values, compare_op);
    SortSecondHalfT{}.template sort_impl<CompareOp, Reverse, AllowMinMax>(
      keys + first_half_len, (keys_only ? nullptr : values + first_half_len), compare_op);
    merge_impl<CompareOp, Reverse, AllowMinMax>(keys, values, compare_op);
  }

  template <typename CompareOp, bool Reverse, bool AllowMinMax>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void merge_impl(KeyT* keys, ValueT* values, CompareOp compare_op) const
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < second_half_len; ++i)
    {
      const int other_i      = i + first_half_len;
      KeyT& key              = keys[i];
      KeyT& other_key        = keys[other_i];
      const bool should_swap = Reverse ? compare_op(key, other_key) : compare_op(other_key, key);

      if (should_swap)
      {
        using ::cuda::std::swap;
        swap(key, other_key);
        if constexpr (!keys_only)
        {
          swap(values[i], values[other_i]);
        }
      }
    }

    SortFirstHalfT{}.template merge_impl<CompareOp, Reverse, AllowMinMax>(keys, values, compare_op);
    SortSecondHalfT{}.template merge_impl<CompareOp, Reverse, AllowMinMax>(
      keys + first_half_len, (keys_only ? nullptr : values + first_half_len), compare_op);
  }

  static constexpr bool keys_only = ::cuda::std::is_same_v<ValueT, NullType>;

  static constexpr int first_half_len  = ::cuda::prev_power_of_two(ItemsPerThread - 1);
  static constexpr int second_half_len = ItemsPerThread - first_half_len;
  using SortFirstHalfT                 = WarpBitonicSortNetwork<KeyT, first_half_len, LogicalWarpThreads, ValueT>;
  using SortSecondHalfT                = WarpBitonicSortNetwork<KeyT, second_half_len, LogicalWarpThreads, ValueT>;

  int lane = _CUB::detail::logical_lane_id<LogicalWarpThreads>();
};

// When each thread holds a single item, the network operates entirely across logical warp lanes using shuffles.
template <typename KeyT, int LogicalWarpThreads, typename ValueT>
class WarpBitonicSortNetwork<KeyT, 1, LogicalWarpThreads, ValueT>
{
  static_assert(::cuda::std::is_default_constructible_v<KeyT> && ::cuda::is_trivially_copyable_v<KeyT>);
  static_assert(::cuda::std::is_default_constructible_v<ValueT> && ::cuda::is_trivially_copyable_v<ValueT>);
  static_assert(detail::is_valid_logical_warp_size_v<LogicalWarpThreads>,
                "LogicalWarpThreads must not exceed the architectural warp size");
  // The sorting network exchanges items between lanes "lane" and "lane ^ stride", which only stays inside the
  // logical warp when its size is a power of two.
  static_assert(::cuda::is_power_of_two(LogicalWarpThreads), "LogicalWarpThreads must be a power of two");

public:
  _CCCL_DEVICE_API _CCCL_FORCEINLINE WarpBitonicSortNetwork()
  {
    _CCCL_ASSUME(lane >= 0);
  }

  template <typename CompareOp, bool Reverse>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Sort(KeyT* keys, ValueT* values, CompareOp compare_op) const
  {
    sort_impl<CompareOp, Reverse, /*AllowMinMax=*/true>(keys, values, compare_op);
  }

  template <typename CompareOp, bool Reverse>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Merge(KeyT* keys, ValueT* values, CompareOp compare_op) const
  {
    merge_impl<CompareOp, Reverse, /*AllowMinMax=*/true>(keys, values, compare_op);
  }

  template <typename CompareOp, bool Reverse>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Sort(KeyT* keys, ValueT* values, CompareOp compare_op, int valid_items) const
  {
    ::cuda::static_for<num_stages>(
      partial_merge_stage_op<CompareOp, Reverse>{*this, keys, values, compare_op, valid_items});
  }

  template <typename CompareOp, bool Reverse>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Merge(KeyT* keys, ValueT* values, CompareOp compare_op, int valid_items) const
  {
    if constexpr (num_stages > 0)
    {
      merge_stage<CompareOp, Reverse, /*Full=*/false, /*SymmetricFirstStep=*/false, /*AllowMinMax=*/false, num_stages - 1>(
        keys, values, compare_op, valid_items);
    }
  }

private:
  // WarpBitonicSort uses the lane index of its network to initialize the items beyond valid_items
  template <typename, int, int, typename>
  friend class WarpBitonicSort;

  template <typename, int, int, typename>
  friend class WarpBitonicSortNetwork;

  static constexpr bool keys_only = ::cuda::std::is_same_v<ValueT, NullType>;

  template <typename CompareOp>
  static constexpr bool is_std_less_v =
    ::cuda::std::__is_one_of_v<::cuda::std::remove_cvref_t<CompareOp>, ::cuda::std::less<>, ::cuda::std::less<KeyT>>;

  template <typename CompareOp>
  static constexpr bool is_std_greater_v = ::cuda::std::
    __is_one_of_v<::cuda::std::remove_cvref_t<CompareOp>, ::cuda::std::greater<>, ::cuda::std::greater<KeyT>>;

  template <typename CompareOp>
  static constexpr bool is_std_integral_order_v =
    ::cuda::std::is_integral_v<KeyT> && (is_std_less_v<CompareOp> || is_std_greater_v<CompareOp>);

  // A logical warp of 2^n lanes is sorted by a network of n stages.
  static constexpr int num_stages = ::cuda::std::countr_zero(static_cast<unsigned>(LogicalWarpThreads));

  int lane                 = _CUB::detail::logical_lane_id<LogicalWarpThreads>();
  unsigned int member_mask = _CUB::detail::warp_mask<LogicalWarpThreads>();

  template <typename CompareOp, bool Reverse, bool AllowMinMax>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void sort_impl(KeyT* keys, ValueT* values, CompareOp compare_op) const
  {
    ::cuda::static_for<num_stages>(merge_stage_op<CompareOp, Reverse, AllowMinMax>{*this, keys, values, compare_op});
  }

  template <typename CompareOp, bool Reverse, bool AllowMinMax>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void merge_impl(KeyT* keys, ValueT* values, CompareOp compare_op) const
  {
    // A single-lane logical warp holds a single item, so there is nothing to merge.
    if constexpr (num_stages > 0)
    {
      merge_stage<CompareOp, Reverse, /*Full=*/true, /*SymmetricFirstStep=*/false, AllowMinMax, num_stages - 1>(
        keys, values, compare_op);
    }
  }

  template <typename CompareOp, bool Reverse, bool AllowMinMax>
  struct merge_stage_op
  {
    const WarpBitonicSortNetwork& self;
    KeyT*& keys;
    ValueT*& values;
    CompareOp& compare_op;

    template <typename Stage>
    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()(Stage stage) const
    {
      self.template merge_stage<CompareOp, Reverse, /*Full=*/true, /*SymmetricFirstStep=*/true, AllowMinMax, stage()>(
        keys, values, compare_op);
    }
  };

  template <typename CompareOp, bool Reverse>
  struct partial_merge_stage_op
  {
    const WarpBitonicSortNetwork& self;
    KeyT*& keys;
    ValueT*& values;
    CompareOp& compare_op;
    int& valid_items;

    template <typename Stage>
    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()(Stage stage) const
    {
      self.template merge_stage<CompareOp,
                                Reverse,
                                /*Full=*/false,
                                /*SymmetricFirstStep=*/true,
                                /*AllowMinMax=*/false,
                                stage()>(keys, values, compare_op, valid_items);
    }
  };

  //! @brief Single stage of the bitonic sorting network operating across logical warp lanes via shuffles.
  //!
  //! When ``SymmetricFirstStep`` is true (used by ``Sort``), the first step of each stage pairs each lane with its
  //! mirror across the group using ``xor_mask = 2 * stride - 1`` instead of ``stride``. This merges two identically
  //! ordered halves directly into a single monotonic group, so every sub-group at every stage stays sorted in the same
  //! ``Reverse`` direction. That eliminates per-group direction predicates and ensures out-of-bound lanes beyond
  //! ``valid_items`` remain untouched without ``popcount`` parity adjustments. ``Merge`` receives an already-bitonic
  //! input and therefore keeps ``SymmetricFirstStep == false`` (``xor_mask = stride``).
  //!
  //! @tparam Full If true, all items are valid (no boundary checks: ``valid_items`` is not used)
  //! @tparam SymmetricFirstStep If true, the opening step of the stage uses the symmetric mirror mask ``2 * stride -
  //! 1``
  //! @tparam AllowMinMax If true, 32-bit integral keys with standard comparators may lower to hardware min/max
  //! @tparam Stage Stage index in ``[0, num_stages)``
  template <typename CompareOp, bool Reverse, bool Full, bool SymmetricFirstStep, bool AllowMinMax, int Stage>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void merge_stage(
    KeyT* keys, ValueT* values, [[maybe_unused]] CompareOp compare_op, [[maybe_unused]] int valid_items = -1) const
  {
    constexpr bool use_std_integral = keys_only && is_std_integral_order_v<CompareOp>;
    constexpr bool use_minmax32     = use_std_integral && AllowMinMax && Full && (sizeof(KeyT) == 4);

    _CCCL_PRAGMA_UNROLL_FULL()
    for (int stride = (1 << Stage); stride > 0; stride /= 2)
    {
      const bool is_sym_step = SymmetricFirstStep && (stride == (1 << Stage));
      const int xor_mask     = is_sym_step ? ((stride << 1) - 1) : stride;
      // Both `lane ^ stride` and `lane ^ (2 * stride - 1)` flip bit `stride` without altering bits above `Stage`, so
      // `(lane & stride) != 0` always identifies the larger lane ID in the pair.
      const bool reverse = Reverse ? ((lane & stride) == 0) : ((lane & stride) != 0);

      KeyT& key            = *keys;
      const KeyT other_key = ::cuda::device::warp_shuffle_xor<LogicalWarpThreads>(key, xor_mask, member_mask);

      [[maybe_unused]] ValueT other_value;
      if constexpr (!keys_only)
      {
        other_value = ::cuda::device::warp_shuffle_xor<LogicalWarpThreads>(*values, xor_mask, member_mask);
      }

      if constexpr (use_minmax32)
      {
        const bool take_max = is_std_greater_v<CompareOp> ? !reverse : reverse;
        key                 = take_max ? (::cuda::std::max) (key, other_key) : (::cuda::std::min) (key, other_key);
      }
      else
      {
        bool valid = true;
        if constexpr (!Full)
        {
          // Comparing the larger lane in the pair avoids splitting `lane < valid_items` above the warp shuffle.
          const int max_lane = is_sym_step ? (::cuda::std::max) (lane, lane ^ xor_mask) : (lane | stride);
          valid              = max_lane < valid_items;
        }

        if constexpr (use_std_integral)
        {
          // Integral keys under standard ordering have a unique representation per equivalence class, so a single
          // comparison suffices without risking duplicating or dropping distinct representations of equivalent keys.
          if (valid && (compare_op(key, other_key) == reverse))
          {
            key = other_key;
          }
        }
        else
        {
          const bool key_precede_other = compare_op(key, other_key);
          const bool other_precede_key = compare_op(other_key, key);
          if (valid
              // Using a ternary operator, "reverse ? compare_op(key, other_key) :
              // compare_op(other_key, key)", degrades perf
              && (key_precede_other || other_precede_key) && reverse == key_precede_other)
          {
            key = other_key;
            if constexpr (!keys_only)
            {
              *values = other_value;
            }
          }
        }
      }
    }
  }
};

//! @rst
//! The WarpBitonicSort class provides methods for sorting items partitioned across a CUDA warp
//! using a bitonic sorting network.
//!
//! Overview
//! ++++++++++++++++
//!
//!   WarpBitonicSort arranges items into ascending order using a comparison functor with less-than
//!   semantics.
//!
//!   Sorting can also be performed by a "logical" warp of ``LogicalWarpThreads`` lanes, in which case each logical
//!   warp sorts its own items independently of the other logical warps sharing the architectural warp.
//!
//! A Simple Example
//! ++++++++++++++++
//!
//! The code snippet below illustrates a sort of 64 integer keys that are partitioned across
//! 32 threads where each thread owns 2 items in a striped arrangement.
//!
//! .. code-block:: c++
//!
//!    #include <cub/cub.cuh>  // or equivalently <cub/warp/warp_bitonic_sort.cuh>
//!
//!    struct CustomLess
//!    {
//!      template <typename DataType>
//!      __device__ bool operator()(const DataType &lhs, const DataType &rhs) const
//!      {
//!        return lhs < rhs;
//!      }
//!    };
//!
//!    __global__ void ExampleKernel(...)
//!    {
//!        constexpr int items_per_thread = 2;
//!        constexpr int threads_per_block = 256;
//!        constexpr int warps_per_block = threads_per_block / warp_threads;
//!        const int warp_id = static_cast<int>(threadIdx.x) / warp_threads;
//!
//!        using WarpBitonicSortT = cub::detail::WarpBitonicSort<int, items_per_thread>;
//!
//!        // Allocate shared memory
//!        __shared__ typename WarpBitonicSortT::TempStorage temp_storage[warps_per_block];
//!
//!        // Obtain items and put them in thread_keys
//!        int thread_keys[items_per_thread];
//!        // ...
//!
//!        WarpBitonicSortT{temp_storage[warp_id]}.Sort(thread_keys, CustomLess());
//!    }
//!
//! Suppose the set of input ``thread_keys`` across a logical warp of threads is
//! ``{ [0,63], [1,62], [2,61], ..., [31,32] }``.
//! The corresponding output ``thread_keys`` in those threads will be
//! ``{ [0,32], [1,33], [2,34], ..., [31,63] }``.
//! Note keys are in a :ref:`striped arrangement <flexible-data-arrangement>` across logical warp lanes.
//!
//! @endrst
//!
//! @tparam KeyT
//!   Key type. Should be default constructible and trivially copyable.
//!
//! @tparam ItemsPerThread
//!   The number of items per thread.
//!
//! @tparam LogicalWarpThreads
//!   <b>[optional]</b> The number of threads per "logical" warp. Must be a power of two no greater than the
//!   architectural warp size. A logical warp sorts ``ItemsPerThread * LogicalWarpThreads`` items independently of the
//!   other logical warps sharing the same architectural warp.
//!
//! @tparam ValueT
//!   <b>[optional]</b> Value type (default: cub::NullType, which indicates a keys-only sort).
//!   Should be default constructible and trivially copyable.
//!
template <typename KeyT, int ItemsPerThread, int LogicalWarpThreads = detail::warp_threads, typename ValueT = NullType>
class WarpBitonicSort
{
  // Repeated from WarpBitonicSortNetwork, so that a violation is reported for WarpBitonicSort itself
  static_assert(::cuda::std::is_default_constructible_v<KeyT> && ::cuda::is_trivially_copyable_v<KeyT>);
  static_assert(::cuda::std::is_default_constructible_v<ValueT> && ::cuda::is_trivially_copyable_v<ValueT>);
  static_assert(detail::is_valid_logical_warp_size_v<LogicalWarpThreads>,
                "LogicalWarpThreads must not exceed the architectural warp size");
  static_assert(::cuda::is_power_of_two(LogicalWarpThreads), "LogicalWarpThreads must be a power of two");

  using _TempStorage _CCCL_NODEBUG = cub::NullType;
  using NetworkT                   = WarpBitonicSortNetwork<KeyT, ItemsPerThread, LogicalWarpThreads, ValueT>;

public:
  using TempStorage = Uninitialized<_TempStorage>;

  explicit _CCCL_DEVICE_API _CCCL_FORCEINLINE WarpBitonicSort(TempStorage&) {}

  //! @brief Sorts keys across a logical warp of threads using bitonic sorting network.
  //!
  //! @par
  //! - Sort is not guaranteed to be stable. That is, suppose that `i` and `j` are equivalent: neither one is less than
  //!   the other. It is not guaranteed that the relative order of these two elements will be preserved by sort.
  //! - All threads in the calling logical warp must invoke this collective.
  //!
  //! @tparam CompareOp Comparison functor type
  //!
  //! @param[in,out] keys Keys to sort, in striped arrangement
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Sort(KeyT (&keys)[ItemsPerThread], CompareOp compare_op) const
  {
    network.template Sort<CompareOp, false>(keys, nullptr, compare_op);
  }

  //! @brief Sorts keys across a logical warp of threads using bitonic sorting network.
  //!
  //! @par
  //! - Sort is not guaranteed to be stable. That is, suppose that `i` and `j` are equivalent: neither one is less than
  //!   the other. It is not guaranteed that the relative order of these two elements will be preserved by sort.
  //! - All threads in the calling logical warp must invoke this collective.
  //! - All threads in the calling logical warp must agree on the same value for `valid_items`.
  //! - The value of `oob_default` is assigned to all keys that are out of `valid_items` boundaries. It's expected that
  //!   every key within the `valid_items` boundaries is ordered strictly before `oob_default`. If a key compares
  //!   equivalent to `oob_default`, the sort may place an out-of-bound key within the `valid_items` boundaries and
  //!   displace the equivalent key past them. This is observable whenever `compare_op` orders only part of the key's
  //!   state, for example a struct compared by a single member. Use the `Sort(keys, compare_op, valid_items)` overload
  //!   if keys may compare equivalent to `oob_default`.
  //!
  //! @tparam CompareOp Comparison functor type
  //!
  //! @param[in,out] keys Keys to sort, in striped arrangement
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  //! @param[in] valid_items Total number of valid items across the logical warp
  //! @param[in] oob_default Default value for out-of-bound items
  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  Sort(KeyT (&keys)[ItemsPerThread], CompareOp compare_op, int valid_items, KeyT oob_default) const
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      if ((i * LogicalWarpThreads) + network.lane >= valid_items)
      {
        keys[i] = oob_default;
      }
    }
    network.template Sort<CompareOp, false>(keys, nullptr, compare_op);
  }

  //! @brief Sorts keys across a logical warp of threads using bitonic sorting network.
  //!
  //! @par
  //! - Sort is not guaranteed to be stable. That is, suppose that `i` and `j` are equivalent: neither one is less than
  //!   the other. It is not guaranteed that the relative order of these two elements will be preserved by sort.
  //! - All threads in the calling logical warp must invoke this collective.
  //! - All threads in the calling logical warp must agree on the same value for `valid_items`.
  //! - Keys out of `valid_items` boundary may get overwritten.
  //!
  //! @tparam CompareOp Comparison functor type
  //!
  //! @param[in,out] keys Keys to sort, in striped arrangement
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  //! @param[in] valid_items Total number of valid items across the logical warp
  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void Sort(KeyT (&keys)[ItemsPerThread], CompareOp compare_op, int valid_items) const
  {
    // Padding keys beyond valid_items ensures no uninitialized data is read.
    // Faster than guarding reads with valid_items check.
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      if ((i * LogicalWarpThreads) + network.lane >= valid_items)
      {
        keys[i] = KeyT{};
      }
    }
    network.template Sort<CompareOp, false>(keys, nullptr, compare_op, valid_items);
  }

  //! @brief Sorts key-value pairs across a logical warp of threads using bitonic sorting network.
  //!
  //! @par
  //! - Sort is not guaranteed to be stable. That is, suppose that `i` and `j` are equivalent: neither one is less than
  //!   the other. It is not guaranteed that the relative order of these two elements will be preserved by sort.
  //! - All threads in the calling logical warp must invoke this collective.
  //!
  //! @tparam CompareOp Comparison functor type
  //!
  //! @param[in,out] keys Keys to sort, in striped arrangement
  //! @param[in,out] values Values to sort (reordered to match key order)
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  Sort(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], CompareOp compare_op) const
  {
    network.template Sort<CompareOp, false>(keys, values, compare_op);
  }

  //! @brief Sorts key-value pairs across a logical warp of threads using bitonic sorting network.
  //!
  //! @par
  //! - Sort is not guaranteed to be stable. That is, suppose that `i` and `j` are equivalent: neither one is less than
  //!   the other. It is not guaranteed that the relative order of these two elements will be preserved by sort.
  //! - All threads in the calling logical warp must invoke this collective.
  //! - All threads in the calling logical warp must agree on the same value for `valid_items`.
  //! - The value of `oob_default` is assigned to all keys that are out of `valid_items` boundaries. It's expected that
  //!   every key within the `valid_items` boundaries is ordered strictly before `oob_default`. If a key compares
  //!   equivalent to `oob_default`, the sort may place an out-of-bound key, along with its default-constructed value,
  //!   within the `valid_items` boundaries and displace the equivalent key past them. Use the
  //!   `Sort(keys, values, compare_op, valid_items)` overload if keys may compare equivalent to `oob_default`.
  //! - Values out of `valid_items` boundary may get overwritten.
  //!
  //! @tparam CompareOp Comparison functor type
  //!
  //! @param[in,out] keys Keys to sort, in striped arrangement
  //! @param[in,out] values Values to sort (reordered to match key order)
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  //! @param[in] valid_items Total number of valid items across the logical warp
  //! @param[in] oob_default Default value for out-of-bound keys
  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  Sort(KeyT (&keys)[ItemsPerThread],
       ValueT (&values)[ItemsPerThread],
       CompareOp compare_op,
       int valid_items,
       KeyT oob_default) const
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      if ((i * LogicalWarpThreads) + network.lane >= valid_items)
      {
        keys[i]   = oob_default;
        values[i] = ValueT{};
      }
    }
    network.template Sort<CompareOp, false>(keys, values, compare_op);
  }

  //! @brief Sorts key-value pairs across a logical warp of threads using bitonic sorting network.
  //!
  //! @par
  //! - Sort is not guaranteed to be stable. That is, suppose that `i` and `j` are equivalent: neither one is less than
  //!   the other. It is not guaranteed that the relative order of these two elements will be preserved by sort.
  //! - All threads in the calling logical warp must invoke this collective.
  //! - All threads in the calling logical warp must agree on the same value for `valid_items`.
  //! - Keys and values out of `valid_items` boundary may get overwritten.
  //!
  //! @tparam CompareOp Comparison functor type
  //!
  //! @param[in,out] keys Keys to sort, in striped arrangement
  //! @param[in,out] values Values to sort (reordered to match key order)
  //! @param[in] compare_op Comparison functor which returns true if the first argument is ordered before the second
  //! @param[in] valid_items Total number of valid items across the logical warp
  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  Sort(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], CompareOp compare_op, int valid_items) const
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      if ((i * LogicalWarpThreads) + network.lane >= valid_items)
      {
        keys[i]   = KeyT{};
        values[i] = ValueT{};
      }
    }
    network.template Sort<CompareOp, false>(keys, values, compare_op, valid_items);
  }

private:
  // The partial overloads use the lane index of this network instead of a second one of their own
  NetworkT network;
};
} // namespace detail

CUB_NAMESPACE_END
