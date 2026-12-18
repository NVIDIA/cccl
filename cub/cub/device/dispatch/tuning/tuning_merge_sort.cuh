// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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

#include <cub/block/block_load.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/chained_policy.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/policy_selector_concept.cuh>
#include <cub/device/dispatch/tuning/common.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/thread/thread_sort.cuh>
#include <cub/util_math.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__device/compute_capability.h>
#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__type_traits/is_same.h>

CUB_NAMESPACE_BEGIN

namespace detail
{
template <int ThreadsPerBlock,
          int ItemsPerThread                      = 1,
          cub::BlockLoadAlgorithm LoadAlgorithm   = cub::BLOCK_LOAD_DIRECT,
          cub::CacheLoadModifier LoadModifier     = cub::LOAD_LDG,
          cub::BlockStoreAlgorithm StoreAlgorithm = cub::BLOCK_STORE_DIRECT>
struct agent_merge_sort_policy
{
  static constexpr int BLOCK_THREADS    = ThreadsPerBlock;
  static constexpr int ITEMS_PER_THREAD = ItemsPerThread;
  static constexpr int ITEMS_PER_TILE   = BLOCK_THREADS * ITEMS_PER_THREAD;

  static constexpr cub::BlockLoadAlgorithm LOAD_ALGORITHM   = LoadAlgorithm;
  static constexpr cub::CacheLoadModifier LOAD_MODIFIER     = LoadModifier;
  static constexpr cub::BlockStoreAlgorithm STORE_ALGORITHM = StoreAlgorithm;
};
} // namespace detail

//! Deprecated [Since 3.5]
template <int ThreadsPerBlock,
          int ItemsPerThread                      = 1,
          cub::BlockLoadAlgorithm LoadAlgorithm   = cub::BLOCK_LOAD_DIRECT,
          cub::CacheLoadModifier LoadModifier     = cub::LOAD_LDG,
          cub::BlockStoreAlgorithm StoreAlgorithm = cub::BLOCK_STORE_DIRECT>
using AgentMergeSortPolicy CCCL_DEPRECATED_BECAUSE("Use the tuning API for DeviceMergeSort") =
  detail::agent_merge_sort_policy<ThreadsPerBlock, ItemsPerThread, LoadAlgorithm, LoadModifier, StoreAlgorithm>;

//! The tuning policy for all algorithms in @ref DeviceMergeSort.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct MergeSortPolicy
{
  int threads_per_block; //!< Number of threads in a CUDA block. Must be a power of two in the range [1; 1024], and a
                         //!< multiple of the warp size if a @c WARP_TRANSPOSE load or store algorithm is used
  int items_per_thread; //!< Number of items processed per thread. Must be at least 1
  BlockLoadAlgorithm load_algorithm; //!< The @ref BlockLoadAlgorithm used for loading items from global memory
  CacheLoadModifier load_modifier; //!< The @ref CacheLoadModifier used for loading items from global memory
  BlockStoreAlgorithm store_algorithm; //!< The @ref BlockStoreAlgorithm used for storing items to global memory

  //! Whether to unroll the loops inside the block merge sort and serial merge implementation
  // RAPIDS cuDF needs to avoid unrolling some loops in sort to prevent compile time issues
  bool unroll = detail::sort_unroll_default;

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const MergeSortPolicy& lhs, const MergeSortPolicy& rhs)
  {
    return lhs.threads_per_block == rhs.threads_per_block && lhs.items_per_thread == rhs.items_per_thread
        && lhs.load_algorithm == rhs.load_algorithm && lhs.load_modifier == rhs.load_modifier
        && lhs.store_algorithm == rhs.store_algorithm && lhs.unroll == rhs.unroll;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const MergeSortPolicy& lhs, const MergeSortPolicy& rhs)
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const MergeSortPolicy& p)
  {
    return os
        << "MergeSortPolicy { .threads_per_block = " << p.threads_per_block << ", .items_per_thread = "
        << p.items_per_thread << ", .load_algorithm = " << p.load_algorithm << ", .load_modifier = " << p.load_modifier
        << ", .store_algorithm = " << p.store_algorithm << ", .unroll = " << p.unroll << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail::merge_sort
{
// TODO(bgruber): drop in CCCL 4.0 when we remove all public CUB dispatchers
template <typename KeyIteratorT>
struct policy_hub
{
  using KeyT = it_value_t<KeyIteratorT>;

  struct Policy500 : detail::chained_policy<500, Policy500, Policy500>
  {
    using MergeSortPolicy =
      agent_merge_sort_policy<256,
                              _CUB::Nominal4BItemsToItems<KeyT>(11),
                              BLOCK_LOAD_WARP_TRANSPOSE,
                              LOAD_LDG,
                              BLOCK_STORE_WARP_TRANSPOSE>;
  };

  // NVBug 3384810
#ifdef _NVHPC_CUDA
  using Policy520 = Policy500;
#else
  struct Policy520 : detail::chained_policy<520, Policy520, Policy500>
  {
    using MergeSortPolicy =
      agent_merge_sort_policy<512,
                              _CUB::Nominal4BItemsToItems<KeyT>(15),
                              BLOCK_LOAD_WARP_TRANSPOSE,
                              LOAD_LDG,
                              BLOCK_STORE_WARP_TRANSPOSE>;
  };
#endif

  struct Policy600 : detail::chained_policy<600, Policy600, Policy520>
  {
    using MergeSortPolicy =
      agent_merge_sort_policy<256,
                              _CUB::Nominal4BItemsToItems<KeyT>(17),
                              BLOCK_LOAD_WARP_TRANSPOSE,
                              LOAD_DEFAULT,
                              BLOCK_STORE_WARP_TRANSPOSE>;
  };

  using MaxPolicy = Policy600;
};

#if _CCCL_HAS_CONCEPTS()
template <typename T>
concept merge_sort_policy_selector = policy_selector<T, MergeSortPolicy>;
#endif // _CCCL_HAS_CONCEPTS()

struct policy_selector
{
  int key_size;
  type_t key_type = type_t::other;
  int value_size  = 0; // zero when sorting keys only

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> MergeSortPolicy
  {
    // tuning from cub/benchmarks/bench/merge_sort/pairs.cu on H100, with int64 keys and int32 values and offsets. It
    // also holds for float64 keys, but complex32 keys get up to 17% slower with it, so other key types are left out.
    if (cc >= ::cuda::compute_capability{9, 0} && cc < ::cuda::compute_capability{10, 0} && key_size == 8
        && key_type != type_t::other)
    {
      // trp_1.ld_0.ipt_19.tpb_8  1.136790  1.022392  1.124996  1.286706
      return MergeSortPolicy{256, 9, BLOCK_LOAD_WARP_TRANSPOSE, LOAD_DEFAULT, BLOCK_STORE_WARP_TRANSPOSE};
    }

    // tunings from cub/benchmarks/bench/merge_sort/pairs.cu on GB200, with int32 values and offsets. They make sorting
    // keys only up to 22% slower, so they are limited to sorting pairs.
    if (cc >= ::cuda::compute_capability{10, 0} && cc < ::cuda::compute_capability{11, 0} && value_size != 0)
    {
      if (key_size == 1)
      {
        // trp_1.ld_0.ipt_9.tpb_7  1.092588  1.029420  1.086342  1.130450
        return MergeSortPolicy{128, 9, BLOCK_LOAD_WARP_TRANSPOSE, LOAD_DEFAULT, BLOCK_STORE_WARP_TRANSPOSE};
      }
      if (key_size == 2)
      {
        // trp_1.ld_0.ipt_10.tpb_7  1.068315  0.999758  1.063750  1.113402
        return MergeSortPolicy{128, 10, BLOCK_LOAD_WARP_TRANSPOSE, LOAD_DEFAULT, BLOCK_STORE_WARP_TRANSPOSE};
      }
      if (key_size == 8 && key_type != type_t::other)
      {
        // trp_1.ld_0.ipt_20.tpb_8  1.191492  1.010562  1.174341  1.353645 (20 nominal items are 10 for 8-byte keys)
        return MergeSortPolicy{256, 10, BLOCK_LOAD_WARP_TRANSPOSE, LOAD_DEFAULT, BLOCK_STORE_WARP_TRANSPOSE};
      }
    }

    // from SM60
    return MergeSortPolicy{
      256,
      _CUB::detail::nominal_4B_items_to_items(17, key_size),
      BLOCK_LOAD_WARP_TRANSPOSE,
      LOAD_DEFAULT,
      BLOCK_STORE_WARP_TRANSPOSE};
  }
};

#if _CCCL_HAS_CONCEPTS()
static_assert(merge_sort_policy_selector<policy_selector>);
#endif // _CCCL_HAS_CONCEPTS()

template <typename KeyIteratorT, typename ValueIteratorT = NullType*>
struct policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> MergeSortPolicy
  {
    using key_t          = it_value_t<KeyIteratorT>;
    using value_t        = it_value_t<ValueIteratorT>;
    const int value_size = ::cuda::std::is_same_v<value_t, NullType> ? 0 : int{sizeof(value_t)};
    return policy_selector{int{sizeof(key_t)}, classify_type<key_t>, value_size}(cc);
  }
};

// TODO(bgruber): remove in CCCL 4.0
template <typename PolicyHub>
struct policy_selector_from_hub
{
  // this is only called in device code, so we can ignore the cc parameter
  _CCCL_DEVICE_API constexpr auto operator()(::cuda::compute_capability /*cc*/) const -> MergeSortPolicy
  {
    using ap = typename PolicyHub::MaxPolicy::ActivePolicy;
    using mp = typename ap::MergeSortPolicy;
    return MergeSortPolicy{
      mp::BLOCK_THREADS, mp::ITEMS_PER_THREAD, mp::LOAD_ALGORITHM, mp::LOAD_MODIFIER, mp::STORE_ALGORITHM};
  }
};
} // namespace detail::merge_sort

CUB_NAMESPACE_END
