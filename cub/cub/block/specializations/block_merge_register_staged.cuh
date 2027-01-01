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

#include <cub/block/block_load.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cub/warp/warp_utils.cuh>

#include <cuda/__cmath/ilog.h>
#include <cuda/__cmath/min_max.h>
#include <cuda/__utility/in_range.h>
#include <cuda/__warp/warp_shuffle.h>

CUB_NAMESPACE_BEGIN
namespace detail
{
template <typename MergePolicy>
class block_merge_register_staged
{
  using key_t _CCCL_NODEBUG    = typename MergePolicy::key_t;
  using layout_t _CCCL_NODEBUG = typename MergePolicy::layout_t;
  using window_t _CCCL_NODEBUG = typename MergePolicy::window_t;

  template <typename CompareOp>
  using cursor_t _CCCL_NODEBUG = typename MergePolicy::template cursor_t<CompareOp>;

  static constexpr int items_per_thread = MergePolicy::items_per_thread;
  static constexpr int pair_capacity    = items_per_thread + 2;
  const int linear_tid;

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned
  pair_fit_mask(const int* offsets, const int runs, const int effective, const int log_runs)
  {
    if (!layout_t::use_pairs(effective))
    {
      return 0;
    }

    using warp_reduce_t _CCCL_NODEBUG  = _CUB::WarpReduce<int>;
    using warp_storage_t _CCCL_NODEBUG = warp_reduce_t::TempStorage;
    constexpr int storage_warps        = (::cuda::max) (layout_t::warps, 1);
    __shared__ warp_storage_t warp_storage[storage_warps];
    const int warp_id = linear_tid / warp_threads;

    const int lane   = _CUB::detail::logical_lane_id();
    const int offset = offsets[(::cuda::min) (lane, runs)];
    unsigned mask    = 0;
    // The final round always produces blocked register output instead.
    for (int round = 0; round < log_runs - 1; ++round)
    {
      const int group_size   = 1 << (round + 1);
      const int pairs        = effective / group_size;
      const int begin_lane   = lane * group_size;
      const int end_lane     = (lane + 1) * group_size;
      const int begin        = ::cuda::device::warp_shuffle_idx(offset, begin_lane % warp_threads).data;
      const int shuffled_end = ::cuda::device::warp_shuffle_idx(offset, end_lane % warp_threads).data;
      const int end          = end_lane >= warp_threads ? offsets[runs] : shuffled_end;
      const int length       = lane < pairs ? end - begin : 0;
      const int warp_max     = warp_reduce_t{warp_storage[warp_id]}.Max(length);
      const int max_length   = ::cuda::device::warp_shuffle_idx(warp_max, 0).data;

      const int threads = 1 << layout_t::pair_thread_log(log_runs, round);
      mask |= max_length <= (items_per_thread + 1) * threads ? 1u << round : 0u;
    }
    return mask;
  }

  template <typename CompareOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE window_t stage_pair(
    const key_t* keys,
    const int* offsets,
    const int runs,
    const int span,
    const int round,
    const int log_runs,
    key_t (&staged)[pair_capacity],
    CompareOp compare_op)
  {
    const int log_threads = layout_t::pair_thread_log(log_runs, round);
    const int threads     = 1 << log_threads;
    const int pair_id     = linear_tid / threads;
    const int lane        = linear_tid % threads;
    const auto pair       = layout_t::pair_bounds(offsets, runs, pair_id, span);
    const auto window     = layout_t::pair_window(pair.end - pair.begin, log_threads, lane);
    const int count       = window.end - window.begin;

    if (count > 0)
    {
      cursor_t<CompareOp> cursor{keys, pair, window.begin, compare_op};

      _CCCL_PRAGMA_UNROLL_FULL()
      for (int item = 0; item < pair_capacity; ++item)
      {
        if (item < count)
        {
          const key_t key = cursor.next();
          staged[item]    = key;
        }
      }
    }
    return {pair.begin + window.begin, pair.begin + window.end};
  }

  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void merge_thread(
    const key_t* keys,
    const int* offsets,
    const int runs,
    const int span,
    const window_t window,
    key_t (&out)[items_per_thread],
    CompareOp compare_op)
  {
    int position = window.begin;

    while (position < window.end)
    {
      const auto pair = layout_t::find_pair(position, offsets, runs, span);
      const int stop  = (::cuda::min) (window.end, pair.end);
      cursor_t<CompareOp> cursor{keys, pair, position - pair.begin, compare_op};

      _CCCL_PRAGMA_UNROLL_FULL()
      for (int item = 0; item < items_per_thread; ++item)
      {
        const int rank = window.begin + item;
        if (::cuda::in_range(rank, position, stop - 1))
        {
          const key_t key = cursor.next();
          out[item]       = key;
        }
      }
      position = stop;
    }
  }

public:
  using storage_t _CCCL_NODEBUG = _CUB::NullType;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE block_merge_register_staged(storage_t&, const int tid)
      : linear_tid{tid}
  {}

  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  merge(key_t* keys, const int* offsets, const int runs, key_t (&out)[items_per_thread], CompareOp compare_op)
  {
    const int total = offsets[runs];

    if (runs == 1)
    {
      const key_t* input = keys;
      _CUB::LoadDirectBlocked(linear_tid, input, out, total, key_t{});
      return;
    }
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int item = 0; item < items_per_thread; ++item)
    {
      const key_t empty{};
      out[item] = empty;
    }

    const int effective      = layout_t::effective_runs(runs);
    const int log_runs       = ::cuda::ilog2(effective);
    const unsigned fit       = pair_fit_mask(offsets, runs, effective, log_runs);
    const auto thread_window = layout_t::thread_window(linear_tid, total);

    for (int span = 1, round = 0; span < effective; span *= 2, ++round)
    {
      const bool last   = 2 * span >= effective;
      const bool paired = !last && ((fit >> round) & 1u) != 0;
      // Keep paired-round staging separate from the blocked register output.
      key_t staged[pair_capacity];
      window_t pair_window{0, 0};
      if (paired)
      {
        pair_window = stage_pair(keys, offsets, runs, span, round, log_runs, staged, compare_op);
      }
      else
      {
        merge_thread(keys, offsets, runs, span, thread_window, out, compare_op);
      }
      if (last)
      {
        return;
      }
      ::__syncthreads(); // Finish all reads before overwriting the shared input.
      if (paired)
      {
        if (pair_window.begin < pair_window.end)
        {
          _CUB::StoreDirectBlocked(0, keys + pair_window.begin, staged, pair_window.end - pair_window.begin);
        }
      }
      else if (thread_window.begin < thread_window.end)
      {
        _CUB::StoreDirectBlocked(linear_tid, keys, out, total);
      }
      ::__syncthreads(); // Publish this round before the next one reads it.
    }
  }

  template <typename CompareOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE const key_t*
  merge_to_shared(key_t* keys, const int* offsets, const int runs, CompareOp compare_op)
  {
    key_t out[items_per_thread];
    merge(keys, offsets, runs, out, compare_op);
    ::__syncthreads();
    const int total = offsets[runs];
    if (linear_tid * items_per_thread < total)
    {
      _CUB::StoreDirectBlocked(linear_tid, keys, out, total);
    }
    ::__syncthreads();
    return keys;
  }
};
} // namespace detail
CUB_NAMESPACE_END
