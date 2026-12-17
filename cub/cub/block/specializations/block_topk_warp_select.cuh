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

#include <cub/block/block_merge_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/numeric_traits.cuh>
#include <cub/detail/topk_helpers.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/specializations/warp_redux.cuh>
#include <cub/warp/warp_shuffle_sort.cuh>
#include <cub/warp/warp_utils.cuh>

#include <cuda/__functional/maximum.h>
#include <cuda/__ptx/instructions/get_sreg.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/__warp/warp_shuffle.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__bit/bit_cast.h>
#include <cuda/std/__bit/integral.h>
#include <cuda/std/__bit/popcount.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__numeric/gcd_lcm.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_move_assignable.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN
namespace detail
{
//! Sort ranks within each logical warp, then merge the warp runs while retaining at most k candidates per run.
//! Only ranks go through the network. Compact the original keys and payloads using the selected cutoff.
template <typename KeyT, int BlockThreads, int ItemsPerThread, typename ValueT>
class block_topk_warp_select
{
  // Partition the block into complete logical warps. All shuffle masks cover exactly their participating lanes.
  static constexpr int logical_warp_threads = ::cuda::std::gcd(warp_threads, BlockThreads);
  static constexpr int run_items            = logical_warp_threads * ItemsPerThread;
  static constexpr int tile_items           = BlockThreads * ItemsPerThread;
  using rank_t                              = typename Traits<KeyT>::UnsignedBits;

  // Trivial storage lets the union switch phases even for payloads with a deleted default constructor.
  struct alignas(ValueT) value_bits_t
  {
    unsigned char bytes[sizeof(ValueT)];
  };

  static constexpr int count_bits = ::cuda::std::bit_width(static_cast<unsigned>(tile_items));
  using count_t =
    ::cuda::std::conditional_t<2 * count_bits <= ::cuda::std::numeric_limits<::cuda::std::uint32_t>::digits,
                               ::cuda::std::uint32_t,
                               ::cuda::std::uint64_t>;
  using scan_t = BlockScan<count_t, BlockThreads>;
  template <int Size>
  struct pairs
  {
    rank_t keys[Size];
    value_bits_t values[::cuda::std::is_same_v<ValueT, NullType> ? 1 : Size];
  };

  struct storage_t
  {
    union
    {
      rank_t runs[tile_items];
      typename scan_t::TempStorage scan;
      pairs<tile_items> output;
      struct
      {
        rank_t sorted[logical_warp_threads];
        pairs<(BlockThreads > logical_warp_threads ? run_items : 1)> other;
        pairs<logical_warp_threads> output;
      } one_column;
    };
    rank_t cutoff;
  };

  storage_t& storage;

  template <topk::select Direction>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static rank_t rank_of(KeyT key)
  {
    const auto rank = _CUB::detail::topk::twiddle_in_bits<KeyT, true>(::cuda::std::bit_cast<rank_t>(key));
    if constexpr (Direction == topk::select::max)
    {
      return static_cast<rank_t>(~rank);
    }
    else
    {
      return rank;
    }
  }

  // Match an ascending column against a descending column. The lane minima form a bitonic sequence
  // containing the best logical warp's worth of ranks; merge it back into ascending order.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static rank_t
  merge_best(rank_t ascending, rank_t descending, int lane, unsigned mask)
  {
    rank_t kept = (::cuda::std::min) (ascending, descending);
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int stride = logical_warp_threads / 2; stride > 0; stride /= 2)
    {
      const rank_t peer = ::cuda::device::warp_shuffle_xor<logical_warp_threads>(kept, stride, mask);
      kept              = (lane & stride) == 0 ? (::cuda::std::min) (kept, peer) : (::cuda::std::max) (kept, peer);
    }
    return kept;
  }

  template <typename Compare>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static rank_t sort_column(rank_t rank, Compare compare)
  {
    rank_t column[1] = {rank};
    WarpShuffleSort<rank_t, 1, logical_warp_threads, BlockThreads % warp_threads == 0>{}.Sort(column, compare);
    return column[0];
  }

  template <bool IsFullTile>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static rank_t
  best_column(const rank_t (&ranks)[ItemsPerThread], int valid_in_run, int lane, unsigned mask)
  {
    constexpr rank_t last = ::cuda::std::numeric_limits<rank_t>::max();
    if (!IsFullTile && valid_in_run <= 0)
    {
      return last;
    }
    if (!IsFullTile && ItemsPerThread > 1 && valid_in_run <= logical_warp_threads)
    {
      // Gather the final partial run into one column when one lane per valid item suffices.
      rank_t kept = last;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        const rank_t rank =
          ::cuda::device::warp_shuffle_idx<logical_warp_threads>(ranks[i], lane / ItemsPerThread, mask);
        if (lane % ItemsPerThread == i)
        {
          kept = rank;
        }
      }
      return sort_column(kept, ::cuda::std::less<>{});
    }

    rank_t kept = sort_column(ranks[0], ::cuda::std::less<>{});
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 1; i < ItemsPerThread; ++i)
    {
      kept = merge_best(kept, sort_column(ranks[i], ::cuda::std::greater<>{}), lane, mask);
    }
    return kept;
  }

  template <bool KeysOnly, topk::select Direction, bool IsFullTile, typename PayloadT>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void select_one_column(
    KeyT (&keys)[ItemsPerThread],
    PayloadT (&values)[ItemsPerThread],
    const rank_t (&ranks)[ItemsPerThread],
    int k,
    int valid_items)
  {
    constexpr int num_warps = BlockThreads / logical_warp_threads;
    constexpr int columns   = (::cuda::std::min) (num_warps, 2) * ItemsPerThread;
    constexpr rank_t last   = ::cuda::std::numeric_limits<rank_t>::max();
    const bool two_runs     = valid_items > run_items;
    const int tid           = static_cast<int>(threadIdx.x);
    const int lane          = tid % logical_warp_threads;
    const int warp          = tid / logical_warp_threads;
    const unsigned mask     = _CUB::detail::warp_mask<logical_warp_threads>();
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      const int pos = (tid * ItemsPerThread) + i;
      if (warp == 1 && (IsFullTile || pos < valid_items))
      {
        storage.one_column.other.keys[pos - run_items] = ::cuda::std::bit_cast<rank_t>(keys[i]);
        if constexpr (!KeysOnly)
        {
          storage.one_column.other.values[pos - run_items] = ::cuda::std::bit_cast<value_bits_t>(values[i]);
        }
      }
    }

    rank_t kept = best_column<IsFullTile>(ranks, valid_items - (warp * run_items), lane, mask);
    if (two_runs)
    {
      if (warp == 1)
      {
        storage.one_column.sorted[lane] = kept;
      }
      __syncthreads();
    }
    if (warp == 0)
    {
      if (two_runs)
      {
        // For two ascending runs A and B, min(A[i], B[k-1-i]) for 0 <= i < k yields the k winners.
        const int other = (k - 1 - lane + logical_warp_threads) % logical_warp_threads;
        kept            = (::cuda::std::min) (kept, storage.one_column.sorted[other]);
      }
      rank_t cutoff = lane < k ? kept : rank_t{};
      if (const auto reduced = _CUB::detail::warp_redux(cutoff, mask, ::cuda::maximum<>{}))
      {
        cutoff = *reduced;
      }
      else
      {
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int step = logical_warp_threads / 2; step > 0; step /= 2)
        {
          const rank_t peer = ::cuda::device::warp_shuffle_xor<logical_warp_threads>(cutoff, step, mask);
          cutoff            = (::cuda::std::max) (cutoff, peer);
        }
      }

      // Gather the cutoff ties only after assigning every strict winner its slot.
      const auto prior = ::cuda::ptx::get_sreg_lanemask_lt();
      unsigned better[columns];
      unsigned equal[columns];
      int num_better = 0;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int col = 0; col < columns; ++col)
      {
        const int pos    = col < ItemsPerThread ? (lane * ItemsPerThread) + col : (col * logical_warp_threads) + lane;
        const bool valid = IsFullTile || pos < valid_items;
        const rank_t rank =
          col < ItemsPerThread ? ranks[col]
          : valid ? rank_of<Direction>(::cuda::std::bit_cast<KeyT>(storage.one_column.other.keys[pos - run_items]))
                  : last;
        better[col] = ::__ballot_sync(mask, valid && rank < cutoff);
        equal[col]  = ::__ballot_sync(mask, valid && rank == cutoff);
        num_better += ::cuda::std::popcount(better[col]);
      }
      int better_base         = 0;
      int equal_base          = num_better;
      const unsigned lane_bit = 1u << lane;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int col = 0; col < columns; ++col)
      {
        const bool strict = (better[col] & lane_bit) != 0;
        const int slot =
          (strict ? better_base : equal_base) + ::cuda::std::popcount(prior & (strict ? better[col] : equal[col]));
        if (strict || ((equal[col] & lane_bit) != 0 && slot < k))
        {
          const int pos = (col * logical_warp_threads) + lane;
          storage.one_column.output.keys[slot] =
            col < ItemsPerThread
              ? ::cuda::std::bit_cast<rank_t>(keys[col])
              : storage.one_column.other.keys[pos - run_items];
          if constexpr (!KeysOnly)
          {
            storage.one_column.output.values[slot] =
              col < ItemsPerThread
                ? ::cuda::std::bit_cast<value_bits_t>(values[col])
                : storage.one_column.other.values[pos - run_items];
          }
        }
        better_base += ::cuda::std::popcount(better[col]);
        equal_base += ::cuda::std::popcount(equal[col]);
      }
      ::__syncwarp(mask);
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        const int pos = (lane * ItemsPerThread) + i;
        if (pos < k)
        {
          keys[i] = ::cuda::std::bit_cast<KeyT>(storage.one_column.output.keys[pos]);
          if constexpr (!KeysOnly)
          {
            values[i] = ::cuda::std::bit_cast<PayloadT>(storage.one_column.output.values[pos]);
          }
        }
      }
    }
  }

  // Each logical warp publishes a sorted run. Pad the register array to the next network size;
  // only ranks participate, so padding equal to the worst valid rank cannot change the cutoff.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void get_cutoff(const rank_t (&ranks)[ItemsPerThread], int k, int valid_items)
  {
    constexpr int padded_items = ::cuda::std::bit_ceil(static_cast<unsigned>(ItemsPerThread));
    const int tid              = static_cast<int>(threadIdx.x);
    const int first            = tid * ItemsPerThread;
    const int run_base         = (tid / logical_warp_threads) * run_items;
    const int lane             = tid % logical_warp_threads;
    rank_t sorted[padded_items];
    if (run_base < valid_items)
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < padded_items; ++i)
      {
        sorted[i] = i < ItemsPerThread ? ranks[i] : ::cuda::std::numeric_limits<rank_t>::max();
      }
      WarpShuffleSort<rank_t, padded_items, logical_warp_threads, BlockThreads % warp_threads == 0>{}.Sort(
        sorted, ::cuda::std::less<>{});
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < padded_items; ++i)
      {
        const int pos = (lane * padded_items) + i;
        if (pos < run_items)
        {
          storage.runs[run_base + pos] = sorted[i];
        }
      }
    }
    __syncthreads();

    int width = run_items;
    for (; width < valid_items - width; width *= 2)
    {
      const int group = (first / (2 * width)) * (2 * width);
      const int pos   = first - group;
      const int left  = (::cuda::std::min) (k, width);
      const int right = (::cuda::std::min) (left, valid_items - group - width);
      const int count = right > 0 ? (::cuda::std::min) (k, left + right) : 0;
      if (pos < count)
      {
        const rank_t* a = storage.runs + group;
        const rank_t* b = a + width;
        int ai          = _CUB::MergePath(a, b, left, right, pos, ::cuda::std::less<>{});
        int bi          = pos - ai;
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int i = 0; i < ItemsPerThread; ++i)
        {
          if (pos + i < count)
          {
            sorted[i] = (bi == right || (ai < left && a[ai] <= b[bi])) ? a[ai++] : b[bi++];
          }
        }
      }
      __syncthreads();
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < ItemsPerThread; ++i)
      {
        if (pos + i < count)
        {
          storage.runs[first + i] = sorted[i];
        }
      }
      __syncthreads();
    }

    // Only the split at k - 1 is needed from the final merge.
    if (tid == 0)
    {
      if (valid_items <= width)
      {
        storage.cutoff = storage.runs[k - 1];
      }
      else
      {
        const rank_t* a = storage.runs;
        const rank_t* b = a + width;
        const int left  = (::cuda::std::min) (k, width);
        const int right = (::cuda::std::min) (k, valid_items - width);
        const int ai    = _CUB::MergePath(a, b, left, right, k - 1, ::cuda::std::less<>{});
        const int bi    = (k - 1) - ai;
        storage.cutoff  = (bi == right || (ai < left && a[ai] < b[bi])) ? a[ai] : b[bi];
      }
    }
    __syncthreads();
  }

  template <bool KeysOnly, bool IsFullTile, typename PayloadT>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  compact(KeyT (&keys)[ItemsPerThread],
          PayloadT (&values)[ItemsPerThread],
          const rank_t (&ranks)[ItemsPerThread],
          int k,
          int valid_items)
  {
    const int first     = static_cast<int>(threadIdx.x) * ItemsPerThread;
    const rank_t cutoff = storage.cutoff;
    // Sum strict-winner counts and tie counts in separate bit fields with a single additive scan.
    constexpr count_t unit = count_t{1} << count_bits;
    count_t counts         = 0;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      if (IsFullTile || first + i < valid_items)
      {
        counts += ranks[i] < cutoff ? unit : static_cast<count_t>(ranks[i] == cutoff);
      }
    }
    count_t prefix;
    count_t total;
    scan_t{storage.scan}.ExclusiveSum(counts, prefix, total);
    int better = static_cast<int>(prefix >> count_bits);
    int equal  = static_cast<int>((total >> count_bits) + (prefix & (unit - 1)));
    __syncthreads();

    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      const bool strict = ranks[i] < cutoff;
      if ((IsFullTile || first + i < valid_items) && (strict || (ranks[i] == cutoff && equal < k)))
      {
        const int slot            = strict ? better++ : equal++;
        storage.output.keys[slot] = ::cuda::std::bit_cast<rank_t>(keys[i]);
        if constexpr (!KeysOnly)
        {
          storage.output.values[slot] = ::cuda::std::bit_cast<value_bits_t>(values[i]);
        }
      }
    }
    __syncthreads();
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      if (first + i < k)
      {
        keys[i] = ::cuda::std::bit_cast<KeyT>(storage.output.keys[first + i]);
        if constexpr (!KeysOnly)
        {
          values[i] = ::cuda::std::bit_cast<PayloadT>(storage.output.values[first + i]);
        }
      }
    }
  }

  template <bool KeysOnly, topk::select Direction, bool IsFullTile, typename PayloadT>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  select(KeyT (&keys)[ItemsPerThread], PayloadT (&values)[ItemsPerThread], int k, int valid_items)
  {
    if constexpr (IsFullTile)
    {
      valid_items = tile_items;
    }
    else
    {
      _CCCL_ASSERT(valid_items > 0 && valid_items <= tile_items, "valid_items must be in [1, tile_items]");
    }
    if (k <= 0 || k >= valid_items)
    {
      return;
    }

    const int first = static_cast<int>(threadIdx.x) * ItemsPerThread;
    rank_t ranks[ItemsPerThread];
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < ItemsPerThread; ++i)
    {
      ranks[i] = IsFullTile || first + i < valid_items
                 ? rank_of<Direction>(keys[i])
                 : ::cuda::std::numeric_limits<rank_t>::max();
    }

    // Two warp runs can finish directly: their best columns contain the winners when k fits in one column.
    if (k <= logical_warp_threads && valid_items - run_items <= run_items)
    {
      select_one_column<KeysOnly, Direction, IsFullTile>(keys, values, ranks, k, valid_items);
      return;
    }
    get_cutoff(ranks, k, valid_items);
    compact<KeysOnly, IsFullTile>(keys, values, ranks, k, valid_items);
  }

public:
  using TempStorage = Uninitialized<storage_t>;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE block_topk_warp_select(TempStorage& storage)
      : storage(storage.Alias())
  {}

  template <topk::select Direction, bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void select_keys(KeyT (&keys)[ItemsPerThread], int k, int valid_items)
  {
    NullType values[ItemsPerThread];
    select<true, Direction, IsFullTile>(keys, values, k, valid_items);
  }

  template <topk::select Direction, bool IsFullTile>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  select_pairs(KeyT (&keys)[ItemsPerThread], ValueT (&values)[ItemsPerThread], int k, int valid_items)
  {
    static_assert(::cuda::is_trivially_copyable_v<ValueT>, "warp selection requires trivially copyable payloads");
    static_assert(::cuda::std::is_move_assignable_v<ValueT>,
                  "warp selection requires payloads assignable from an rvalue");
    select<::cuda::std::is_same_v<ValueT, NullType>, Direction, IsFullTile>(keys, values, k, valid_items);
  }
};
} // namespace detail
CUB_NAMESPACE_END
