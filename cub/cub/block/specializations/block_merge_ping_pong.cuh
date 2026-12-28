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
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/ilog.h>
#include <cuda/__cmath/min_max.h>
#include <cuda/std/__host_stdlib/new> // IWYU pragma: keep
#include <cuda/std/__utility/swap.h>

CUB_NAMESPACE_BEGIN
namespace detail
{
template <typename MergePolicy>
class block_merge_ping_pong
{
  using key_t _CCCL_NODEBUG    = typename MergePolicy::key_t;
  using layout_t _CCCL_NODEBUG = typename MergePolicy::layout_t;
  using window_t _CCCL_NODEBUG = typename MergePolicy::window_t;

  template <typename CompareOp>
  using cursor_t _CCCL_NODEBUG = typename MergePolicy::template cursor_t<CompareOp>;

  static constexpr int items_per_thread = MergePolicy::items_per_thread;

public:
  using storage_t _CCCL_NODEBUG = typename MergePolicy::template storage_t<layout_t::tile_size + 1>;

private:
  storage_t& temp_storage;
  const int linear_tid;

  // Only the first merge round writes into raw scratch; all subsequent destinations already contain live keys.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE static void
  store_key(key_t* destination, const key_t& value, const bool initialize_output)
  {
    if (initialize_output)
    {
      ::new (static_cast<void*>(destination)) key_t(value);
    }
    else
    {
      *destination = value;
    }
  }

  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void merge_pair(
    const key_t* input,
    key_t* output,
    const int* offsets,
    const int runs,
    const int span,
    const int round,
    const int log_runs,
    const bool initialize_output,
    CompareOp compare_op)
  {
    const int log_threads = layout_t::pair_thread_log(log_runs, round);
    const int threads     = 1 << log_threads;
    const int pair_id     = linear_tid / threads;
    const int lane        = linear_tid % threads;
    const auto pair       = layout_t::pair_bounds(offsets, runs, pair_id, span);
    const auto window     = layout_t::pair_window(pair.end - pair.begin, log_threads, lane);
    const int count       = window.end - window.begin;

    if (count == 0)
    {
      return;
    }

    cursor_t<CompareOp> cursor{input, pair, window.begin, compare_op};
    constexpr int capacity = items_per_thread + 2;

    _CCCL_PRAGMA_UNROLL_FULL()
    for (int item = 0; item < capacity; ++item)
    {
      if (item < count)
      {
        store_key(output + pair.begin + window.begin + item, cursor.next(), initialize_output);
      }
    }
    // An oversized pair can exceed the small unrolled prefix.
    for (int item = capacity; item < count; ++item)
    {
      store_key(output + pair.begin + window.begin + item, cursor.next(), initialize_output);
    }
  }

  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void merge_thread(
    const key_t* input,
    key_t* output,
    const int* offsets,
    const int runs,
    const int span,
    const window_t window,
    const bool initialize_output,
    CompareOp compare_op)
  {
    int position = window.begin;

    while (position < window.end)
    {
      const auto pair = layout_t::find_pair(position, offsets, runs, span);
      const int count = (::cuda::min) (window.end, pair.end) - position;
      cursor_t<CompareOp> cursor{input, pair, position - pair.begin, compare_op};

      _CCCL_PRAGMA_UNROLL_FULL()
      for (int item = 0; item < items_per_thread; ++item)
      {
        if (item < count)
        {
          store_key(output + position + item, cursor.next(), initialize_output);
        }
      }
      position += count;
    }
  }

public:
  _CCCL_DEVICE_API _CCCL_FORCEINLINE block_merge_ping_pong(storage_t& temp_storage, const int tid)
      : temp_storage{temp_storage}
      , linear_tid{tid}
  {}

  template <typename CompareOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE const key_t*
  merge_to_shared(key_t* keys, const int* offsets, const int runs, CompareOp compare_op)
  {
    const int total     = offsets[runs];
    const int effective = layout_t::effective_runs(runs);
    const int log_runs  = ::cuda::ilog2(effective);
    const bool paired   = layout_t::use_pairs(effective);
    const auto window   = layout_t::thread_window(linear_tid, total);
    key_t* input        = keys;
    key_t* output       = temp_storage.keys;

    if (effective > 1 && linear_tid == 0)
    {
      ::new (static_cast<void*>(output + total)) key_t{};
    }
    for (int span = 1, round = 0; span < effective; span *= 2, ++round)
    {
      if (paired)
      {
        merge_pair(input, output, offsets, runs, span, round, log_runs, round == 0, compare_op);
      }
      else
      {
        merge_thread(input, output, offsets, runs, span, window, round == 0, compare_op);
      }
      // All reads from input and writes to output finish before exchanging them.
      ::__syncthreads();
      ::cuda::std::swap(input, output);
    }
    return input;
  }

  template <typename CompareOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  merge(key_t* keys, const int* offsets, const int runs, key_t (&out)[items_per_thread], CompareOp compare_op)
  {
    const key_t* result = merge_to_shared(keys, offsets, runs, compare_op);

    _CUB::LoadDirectBlocked(linear_tid, result, out, offsets[runs], key_t{});
  }
};
} // namespace detail
CUB_NAMESPACE_END
