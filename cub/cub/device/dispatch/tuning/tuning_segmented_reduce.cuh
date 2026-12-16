// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cub/agent/agent_reduce.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/detail/chained_policy.cuh>
#include <cub/detail/policy_selector_concept.cuh>
#include <cub/device/dispatch/tuning/common.cuh>
#include <cub/device/dispatch/tuning/tuning_reduce.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__device/arch_traits.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__type_traits/is_signed.h>

CUB_NAMESPACE_BEGIN

//! The tuning policy for small/medium segments in @ref DeviceSegmentedReduce.
struct SegmentedReduceWarpReducePolicy
{
  int threads_per_block; //!< Number of threads in a CUDA block
  int threads_per_warp; //!< Number of threads per warp
  int items_per_thread; //!< Number of items processed per thread
  int vec_size; //!< Number of items per vectorized load
  CacheLoadModifier load_modifier; //!< The @ref CacheLoadModifier used for loading items from global memory

  _CCCL_HOST_DEVICE_API constexpr int items_per_tile() const
  {
    return threads_per_warp * items_per_thread;
  }

  _CCCL_HOST_DEVICE_API constexpr int segments_per_block() const
  {
    return threads_per_block / threads_per_warp;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const SegmentedReduceWarpReducePolicy& lhs, const SegmentedReduceWarpReducePolicy& rhs) noexcept
  {
    return lhs.threads_per_block == rhs.threads_per_block && lhs.threads_per_warp == rhs.threads_per_warp
        && lhs.items_per_thread == rhs.items_per_thread && lhs.vec_size == rhs.vec_size
        && lhs.load_modifier == rhs.load_modifier;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const SegmentedReduceWarpReducePolicy& lhs, const SegmentedReduceWarpReducePolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const SegmentedReduceWarpReducePolicy& p)
  {
    return os << "SegmentedReduceWarpReducePolicy { .threads_per_block = " << p.threads_per_block
              << ", .threads_per_warp = " << p.threads_per_warp << ", .items_per_thread = " << p.items_per_thread
              << ", .vec_size = " << p.vec_size << ", .load_modifier = " << p.load_modifier << " }";
  }
#endif // _CCCL_HOSTED()
};

//! The tuning policy for all algorithms in @ref DeviceSegmentedReduce.
struct SegmentedReducePolicy
{
  ReducePassPolicy large_reduce; //!< Policy used for large segments (one block per segment)
  SegmentedReduceWarpReducePolicy medium_reduce; //!< Policy used for medium segments (one warp per segment)
  SegmentedReduceWarpReducePolicy small_reduce; //!< Policy used for small segments (one thread per segment)

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const SegmentedReducePolicy& lhs, const SegmentedReducePolicy& rhs) noexcept
  {
    return lhs.large_reduce == rhs.large_reduce && lhs.medium_reduce == rhs.medium_reduce
        && lhs.small_reduce == rhs.small_reduce;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const SegmentedReducePolicy& lhs, const SegmentedReducePolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const SegmentedReducePolicy& p)
  {
    return os << "SegmentedReducePolicy { .large_reduce = " << p.large_reduce
              << ", .medium_reduce = " << p.medium_reduce << ", .small_reduce = " << p.small_reduce << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail::segmented_reduce
{
#if _CCCL_HAS_CONCEPTS()
template <typename T>
concept segmented_reduce_policy_selector = policy_selector<T, SegmentedReducePolicy>;
#endif // _CCCL_HAS_CONCEPTS()

struct policy_selector
{
  type_t accum_t;
  op_kind_t operation_t;
  int offset_size;
  int accum_size;

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const
    -> SegmentedReducePolicy
  {
    constexpr int small_threads_per_warp  = 1;
    constexpr int medium_threads_per_warp = 32;

    const auto rp = reduce::policy_selector{accum_t, operation_t, offset_size, accum_size}(cc).multi_tile;

    return SegmentedReducePolicy{
      rp,
      SegmentedReduceWarpReducePolicy{
        rp.threads_per_block, medium_threads_per_warp, rp.items_per_thread, rp.vec_size, rp.load_modifier},
      SegmentedReduceWarpReducePolicy{
        rp.threads_per_block, small_threads_per_warp, rp.items_per_thread, rp.vec_size, rp.load_modifier}};
  }
};

#if _CCCL_HAS_CONCEPTS()
static_assert(segmented_reduce_policy_selector<policy_selector>);
#endif // _CCCL_HAS_CONCEPTS()

// stateless version which can be passed to kernels
template <typename AccumT, typename OffsetT, typename ReductionOpT>
struct policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const
    -> SegmentedReducePolicy
  {
    constexpr auto policies =
      policy_selector{classify_type<AccumT>, classify_op<ReductionOpT>, int{sizeof(OffsetT)}, int{sizeof(AccumT)}};
    return policies(cc);
  }
};

template <typename AccumT, typename OffsetT, typename ReductionOpT>
struct policy_hub
{
  struct Policy500 : detail::chained_policy<500, Policy500, Policy500>
  {
  private:
    static constexpr int items_per_vec_load = 4;

    static constexpr int small_threads_per_warp  = 1;
    static constexpr int medium_threads_per_warp = 32;

    static constexpr int nominal_4b_large_threads_per_block = 256;

    static constexpr int nominal_4b_small_items_per_thread  = 16;
    static constexpr int nominal_4b_medium_items_per_thread = 16;
    static constexpr int nominal_4b_large_items_per_thread  = 16;

  public:
    using ReducePolicy =
      agent_reduce_policy<nominal_4b_large_threads_per_block,
                          nominal_4b_large_items_per_thread,
                          AccumT,
                          items_per_vec_load,
                          cub::BLOCK_REDUCE_WARP_REDUCTIONS,
                          cub::LOAD_LDG>;

    using SmallReducePolicy =
      agent_warp_reduce_policy<ReducePolicy::BLOCK_THREADS,
                               small_threads_per_warp,
                               nominal_4b_small_items_per_thread,
                               AccumT,
                               items_per_vec_load,
                               cub::LOAD_LDG>;

    using MediumReducePolicy =
      agent_warp_reduce_policy<ReducePolicy::BLOCK_THREADS,
                               medium_threads_per_warp,
                               nominal_4b_medium_items_per_thread,
                               AccumT,
                               items_per_vec_load,
                               cub::LOAD_LDG>;
  };

  using MaxPolicy = Policy500;
};

struct variable_size_segmented_reduce_policy
{
  int threads_per_block;
  int items_per_thread; // vector loads issued per lane per loop iteration
  int vec_size; // items per vectorized load (a power of two)
  int small_segment_size; // <= this many elements: summed serially by one thread
  int medium_segment_size; // >= this many elements: drained cooperatively by the warp
  int init_threads_per_block; // the threads of the block that initializes the tile states
  int min_split_size; // a segment of at most this many elements is not split between warps
  int min_blocks_per_multiprocessor; // the blocks per multiprocessor that the compiler is asked to fit
                                     // (__launch_bounds__)
};

// The variable-size kernel was only benchmarked on and tuned for sm_90.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool use_variable_size_segmented_reduce(::cuda::compute_capability cc)
{
  return cc >= ::cuda::compute_capability{9, 0} && cc < ::cuda::compute_capability{10, 0};
}

struct variable_size_segmented_reduce_policy_selector
{
  int value_size; // sizeof the value type being reduced
  bool wide_offsets; // the offsets are not signed 32-bit integers: the kernel computes the work in 64 bits

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const
    -> variable_size_segmented_reduce_policy
  {
    constexpr int threads_per_block = 256;
    // The blocks that the kernel asks the compiler to fit in a multiprocessor, which limits the registers of a thread.
    // The kernel for 32-bit offsets fits as many as the multiprocessor can have resident (8 blocks of 256 threads on
    // sm_90: 32 registers). With 64-bit values for the offsets and the work it spills at that size, so the other
    // kernel fits 5 blocks (48 registers): fewer than 4 blocks are better for few segments, and more than 5 for
    // millions of them.
    // (The host pass evaluates the launch bounds with an empty compute capability, which has no traits. It does not use
    // them.)
    int max_blocks = 1;
    if (cc >= ::cuda::compute_capability{5, 0})
    {
      const auto traits = ::cuda::arch_traits_for(cc);
      max_blocks        = (::cuda::std::min) (traits.max_blocks_per_multiprocessor,
                                              traits.max_warps_per_multiprocessor
                                                / ::cuda::ceil_div(threads_per_block, traits.warp_size));
    }
    const int min_blocks = wide_offsets ? 5 : max_blocks;

    // Use up to 16-byte vector loads, of at most 4 elements (the kernel loads a vector only from a pointer to a type
    // that is naturally aligned, which is a power of two bytes long)
    const int vec_size =
      (value_size & (value_size - 1)) == 0 && value_size <= 16 ? (16 / value_size < 4 ? 16 / value_size : 4) : 1;
    return {threads_per_block, 4, vec_size, 4, 112, 128, 32, min_blocks};
  }
};

// stateless version which can be passed to kernels
template <typename T, typename OffsetT>
struct variable_size_segmented_reduce_policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const
    -> variable_size_segmented_reduce_policy
  {
    constexpr auto policies = variable_size_segmented_reduce_policy_selector{
      int{sizeof(T)}, !(sizeof(OffsetT) == 4 && ::cuda::std::is_signed_v<OffsetT>) };
    return policies(cc);
  }
};
} // namespace detail::segmented_reduce

CUB_NAMESPACE_END
