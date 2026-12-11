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
#include <cub/block/block_merge_sort.cuh>
#include <cub/block/block_store.cuh>
#include <cub/block/specializations/block_merge_ping_pong.cuh>
#include <cub/block/specializations/block_merge_register_staged.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/detail/uninitialized_copy.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>
#include <cub/util_ptx.cuh>

#include <cuda/__cmath/ilog.h>
#include <cuda/__cmath/min_max.h>
#include <cuda/__cmath/pow2.h>
#include <cuda/__memory/address_space.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__numeric/midpoint.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_const.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_copy_assignable.h>
#include <cuda/std/__type_traits/is_default_constructible.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_trivially_destructible.h>
#include <cuda/std/__type_traits/remove_const.h>

CUB_NAMESPACE_BEGIN

//! @brief Shared-memory strategies for BlockMerge.
enum class BlockMergeAlgorithm
{
  //! @rst
  //! Merge between the input tile and a second shared-memory tile. Each merge round uses one block barrier, and the
  //! final shared-memory result can be consumed without an additional copy.
  //!
  //! This is the default strategy. It uses a second shared-memory tile instead of staging intermediate results in
  //! registers. Its lower barrier count can improve throughput when the extra shared memory does not reduce occupancy.
  //! @endrst
  PING_PONG,

  //! @rst
  //! Stage each merge round in per-thread registers before writing back into the single shared memory tile.
  //! Intermediate rounds use two block barriers to separate reads from writes. The final round can return register
  //! output directly; shared output requires a final write-back and synchronization. TempStorage contains the input
  //! staging tile and one unused key slot, without a second tile for merge rounds.
  //!
  //! This strategy is useful when shared memory limits occupancy or tile size. It uses additional registers and
  //! barriers, which can reduce throughput.
  //! @endrst
  REGISTER_STAGED
};

// Shared implementation helpers used by both merge strategies.
namespace detail
{
// The storage type depends only on the keys and the number of scratch slots.
template <typename KeyT, int NumKeys>
struct block_merge_storage
{
  KeyT keys[NumKeys];
};

struct block_merge_window
{
  int begin;
  int end;
};

struct block_merge_pair
{
  int begin;
  int middle;
  int end;
};

// Reusable scheduling helpers do not depend on the key type or storage strategy.
template <int BlockThreads, int ItemsPerThread, bool UseWarpPairs = false>
struct block_merge_layout
{
  static_assert(BlockThreads > 0 && BlockThreads <= 1024);
  static_assert(ItemsPerThread > 0 && ItemsPerThread <= (::cuda::std::numeric_limits<int>::max)() - 2,
                "Per-thread merge capacity must fit in int");
  static_assert(ItemsPerThread <= ((::cuda::std::numeric_limits<int>::max)() - 1) / BlockThreads,
                "Tile storage including the slack key must fit in int");

  static constexpr int tile_size   = BlockThreads * ItemsPerThread;
  static constexpr int warps       = BlockThreads / warp_threads;
  static constexpr bool full_warps = BlockThreads % warp_threads == 0 && ::cuda::is_power_of_two(warps);
  static constexpr int log_warps   = ::cuda::ilog2(warps > 0 ? warps : 1);

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static block_merge_window
  thread_window(const unsigned tid, const int total)
  {
    _CCCL_ASSERT(tid < BlockThreads && total >= 0 && total <= tile_size,
                 "Thread and live count must be within the tile");

    const int begin = static_cast<int>(tid * ItemsPerThread);
    const int end   = ::cuda::min(begin + ItemsPerThread, total);

    return {begin, ::cuda::max(begin, end)};
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static bool use_pairs(const int runs)
  {
    return UseWarpPairs && full_warps && ::cuda::is_power_of_two(runs) && runs <= 2 * warps;
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static int effective_runs(const int runs)
  {
    _CCCL_ASSERT(runs >= 1 && runs <= 32, "Run count must be between 1 and 32");

    if (runs <= 2)
    {
      return runs;
    }

    const int padded = ::cuda::next_power_of_two(runs);
    // A lone unmatched run does not benefit from padding.
    const bool pad = UseWarpPairs && full_warps && !::cuda::is_power_of_two(runs) && !::cuda::is_power_of_two(runs - 1)
                  && padded <= 2 * warps;
    return pad ? padded : runs;
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static int pair_thread_log(const int log_runs, const int round)
  {
    return log_warps - (log_runs - round - 1) + 5;
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static block_merge_pair
  pair_bounds(const int* offsets, const int runs, const int pair, const int span)
  {
    const int begin = 2 * pair * span;

    return {offsets[::cuda::min(begin, runs)],
            offsets[::cuda::min(begin + span, runs)],
            offsets[::cuda::min(begin + (2 * span), runs)]};
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static block_merge_pair
  find_pair(const int position, const int* offsets, const int runs, const int span)
  {
    const int live = (runs + span - 1) / span;
    int lo         = 0;
    int hi         = static_cast<int>((live + 1) / 2u);

    while (hi - lo > 1)
    {
      _CCCL_ASSERT(lo <= hi, "Pair search bounds must be ordered");
      const int mid = ::cuda::std::midpoint(lo, hi);
      if (offsets[mid * 2 * span] <= position)
      {
        lo = mid;
      }
      else
      {
        hi = mid;
      }
    }
    return block_merge_layout::pair_bounds(offsets, runs, lo, span);
  }

  // Returns the merge window for a single thread, using log of the number of threads cooperating as an input. Merge
  // windows are determined by forcing an odd IPT to minimize bank conflicts. Tail end of threads may receive less or 0
  // items to force this odd-alignment.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static block_merge_window
  pair_window(const int count, const int log_threads, const int lane)
  {
    _CCCL_ASSERT(count >= 0 && count <= tile_size, "Pair count must fit within the tile");
    _CCCL_ASSERT(log_threads >= 0 && log_threads <= log_warps + 5, "Pair thread count must fit within the block");
    const int threads = 1 << log_threads;
    _CCCL_ASSERT(lane >= 0 && lane < threads, "Lane must be within the pair thread group");

    constexpr int items = ItemsPerThread;

    if (count <= items * threads)
    {
      const int begin = ::cuda::min(items * lane, count);

      return {begin, ::cuda::min(begin + items, count)};
    }

    const int quotient   = count >> log_threads;
    const int odd_stride = (quotient - 1) | 1;
    const int stride     = items % 2 == 0 && count <= (items + 1) * threads ? items : odd_stride;
    const int remainder  = count - (stride * threads);
    const int pairs      = remainder / 2;
    const int odd        = static_cast<int>(static_cast<unsigned>(remainder) % 2u);
    const int begin      = (stride * lane) + (2 * ::cuda::min(lane, pairs)) + (lane > pairs ? odd : 0);

    return {begin, begin + stride + (lane < pairs ? 2 : (lane == pairs ? odd : 0))};
  }
};

// One serial merge cursor, shared by both strategies. The one-past-run refills are readable because callers initialize
// a slack key after the tile's live prefix.
template <typename KeyT, typename CompareOp>
class block_merge_cursor
{
  const KeyT* keys;
  int index1;
  int index2;
  const int end1;
  const int end2;
  KeyT key1;
  KeyT key2;
  CompareOp compare_op;

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static int
  first_run_index(const KeyT* tile, const block_merge_pair pair, const int diagonal, CompareOp compare)
  {
    const int index = _CUB::MergePath(
      tile + pair.begin, tile + pair.middle, pair.middle - pair.begin, pair.end - pair.middle, diagonal, compare);

    return pair.begin + index;
  }

public:
  // Parentheses preserve copy construction for keys and comparators with initializer-list constructors.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE
  block_merge_cursor(const KeyT* tile, const block_merge_pair pair, const int diagonal, CompareOp compare)
      : keys{tile}
      , index1{block_merge_cursor::first_run_index(tile, pair, diagonal, compare)}
      , index2{pair.middle + (diagonal - (index1 - pair.begin))}
      , end1{pair.middle}
      , end2{pair.end}
      , key1(tile[index1])
      , key2(tile[index2])
      , compare_op(compare)
  {}

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE KeyT next()
  {
    const bool take2  = index2 < end2 && (index1 >= end1 || compare_op(key2, key1));
    const KeyT result = take2 ? key2 : key1;

    if (take2)
    {
      key2 = keys[++index2];
    }
    else
    {
      key1 = keys[++index1];
    }
    return result;
  }
};

// Supplies shared helpers without making the algorithm headers include this header. Device-wide callers may opt into
// pair-warps scheduling for suitably balanced runs.
template <typename KeyT, int BlockThreads, int ItemsPerThread, bool UseWarpPairs = false>
struct block_merge_policy
{
  static_assert(::cuda::std::is_default_constructible_v<KeyT>, "BlockMerge keys must be default-constructible");
  static_assert(::cuda::std::is_convertible_v<const KeyT&, KeyT>,
                "BlockMerge keys must be implicitly copy-constructible");
  static_assert(::cuda::std::is_copy_assignable_v<KeyT>, "BlockMerge keys must be copy-assignable");
  static_assert(::cuda::std::is_trivially_destructible_v<KeyT>, "BlockMerge keys must be trivially destructible");

  using key_t _CCCL_NODEBUG    = KeyT;
  using layout_t _CCCL_NODEBUG = _CUB::detail::block_merge_layout<BlockThreads, ItemsPerThread, UseWarpPairs>;
  using window_t _CCCL_NODEBUG = _CUB::detail::block_merge_window;

  static constexpr int items_per_thread = ItemsPerThread;

  template <int Slots>
  using storage_t _CCCL_NODEBUG = _CUB::detail::block_merge_storage<KeyT, Slots>;

  template <typename CompareOp>
  using cursor_t _CCCL_NODEBUG = _CUB::detail::block_merge_cursor<KeyT, CompareOp>;

  template <typename CompareOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static bool is_sorted(
    const KeyT* keys, const int* offsets, const int runs, const int total, const unsigned tid, CompareOp compare_op)
  {
    const auto window = layout_t::thread_window(tid, total);
    for (int index = window.begin; index < window.end; ++index)
    {
      bool run_start = index == 0;
      for (int run = 1; run < runs; ++run)
      {
        run_start = run_start || index == offsets[run];
      }
      if (!run_start && compare_op(keys[index], keys[index - 1]))
      {
        return false;
      }
    }
    return true;
  }

  template <int Items>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE static void
  load(const KeyT* keys, const unsigned tid, const int total, KeyT (&out)[Items])
  {
    _CUB::LoadDirectBlocked(static_cast<int>(tid), keys, out, total, KeyT{});
  }

  template <int Items>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE static void store(KeyT* keys, const block_merge_window window, KeyT (&out)[Items])
  {
    if (window.begin < window.end)
    {
      _CUB::StoreDirectBlocked(0, keys + window.begin, out, window.end - window.begin);
    }
  }
};
} // namespace detail

//! @brief Cooperatively merges up to MaxRuns sorted runs from shared or global memory.
//!
//! Runs occupy consecutive ranges [offsets[r], offsets[r + 1]) of the input buffer. For example, merging [0, 1, 4, 5]
//! with [2, 3] uses keys = [0, 1, 4, 5, 2, 3] and offsets = [0, 4, 6]. Equal keys from an earlier run precede equal
//! keys from a later run.
//!
//! @rst
//! Input handling depends on its address space and const qualification. Mutable shared input is merged in place and
//! needs one extra initialized key at ``keys[offsets[num_runs]]`` for cursor refills. Global input and const shared
//! input are copied into ``TempStorage`` before merging and remain unchanged; those inputs need only the valid keys. A
//! null input pointer is permitted only when the valid key count is zero. The offsets may be in shared or global memory
//! and remain unchanged. Input keys, offsets, per-thread output arrays, and TempStorage must occupy disjoint storage.
//!
//! All threads participate with identical pointers, offsets, run count, and comparator. The caller initializes input
//! and offsets and synchronizes any writes performed by the block before calling the collective. Offsets contain
//! ``num_runs + 1`` nondecreasing entries, start at zero, and end at the valid key count. Each run is sorted by the
//! comparator, the valid key count fits in ``BlockDimX * BlockDimY * BlockDimZ * ItemsPerThread`` keys, and ``1 <=
//! num_runs <= MaxRuns``.
//!
//! Both output APIs use the selected merge strategy. ``Merge`` returns consecutive keys in each thread's array and
//! value-initializes unused entries. ``MergeToShared`` always returns a pointer in shared memory, even for global
//! input. Its valid prefix contains the merged keys; the remaining entries are unspecified. The result remains valid
//! until the input or temporary storage containing it is reused. A block barrier is required before reusing either.
//!
//! TempStorage includes one input staging tile for both strategies. The ping-pong strategy also includes a second tile
//! for merge output. Keys must be default-constructible, implicitly copy-constructible, copy-assignable, trivially
//! destructible, and comparable by a strict weak ordering. Temporary keys need no destructor cleanup before storage
//! reuse. Assertions validate the run boundaries and sorted order before merging.
//!
//! Examples
//! ++++++++
//!
//! Global input is staged internally:
//!
//! .. literalinclude:: ../../../cub/test/catch2_test_block_merge_api.cu
//!    :language: c++
//!    :start-after: [block-merge-global-example]
//!    :end-before: [block-merge-global-example]
//!
//! Mutable shared input can be merged without an initial copy:
//!
//! .. literalinclude:: ../../../cub/test/catch2_test_block_merge_api.cu
//!    :language: c++
//!    :start-after: [block-merge-example]
//!    :end-before: [block-merge-example]
//! @endrst
//!
//! @tparam KeyT Key type.
//! @tparam BlockDimX X dimension of the block.
//! @tparam ItemsPerThread Maximum number of output keys per thread.
//! @tparam MaxRuns Maximum number of sorted runs (1 through 32).
//! @tparam Algorithm Shared-memory strategy.
//! @tparam BlockDimY Y dimension of the block.
//! @tparam BlockDimZ Z dimension of the block.
template <typename KeyT,
          int BlockDimX,
          int ItemsPerThread,
          int MaxRuns                   = 32,
          BlockMergeAlgorithm Algorithm = BlockMergeAlgorithm::PING_PONG,
          int BlockDimY                 = 1,
          int BlockDimZ                 = 1>
class BlockMerge
{
  static_assert(BlockDimX > 0 && BlockDimX <= 1024 && BlockDimY > 0 && BlockDimY <= 1024 && BlockDimZ > 0
                && BlockDimZ <= 64);
  static constexpr int block_threads = BlockDimX * BlockDimY * BlockDimZ;
  static_assert(block_threads <= 1024);
  static_assert(ItemsPerThread > 0);
  static_assert(MaxRuns >= 1 && MaxRuns <= 32);
  static_assert(ItemsPerThread <= (::cuda::std::numeric_limits<int>::max)() / ::cuda::max(1, block_threads),
                "Tile size must fit in the int run offsets");

  using merge_policy_t _CCCL_NODEBUG    = _CUB::detail::block_merge_policy<KeyT, block_threads, ItemsPerThread>;
  using ping_pong_t _CCCL_NODEBUG       = _CUB::detail::block_merge_ping_pong<merge_policy_t>;
  using register_staged_t _CCCL_NODEBUG = _CUB::detail::block_merge_register_staged<merge_policy_t>;

  // Delegate type for the selected algorithm.
  using internal_block_merge_t _CCCL_NODEBUG =
    ::cuda::std::conditional_t<Algorithm == BlockMergeAlgorithm::PING_PONG, ping_pong_t, register_staged_t>;
  using algorithm_storage_t _CCCL_NODEBUG = typename internal_block_merge_t::storage_t;
  using input_storage_t _CCCL_NODEBUG =
    _CUB::detail::block_merge_storage<KeyT, merge_policy_t::layout_t::tile_size + 1>;

  struct temp_storage_t
  {
    input_storage_t input;
    algorithm_storage_t merge;
  };

  // Shared storage reference and linear thread ID.
  temp_storage_t& temp_storage;
  const unsigned linear_tid = _CUB::RowMajorTid(BlockDimX, BlockDimY, BlockDimZ);

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static temp_storage_t& private_storage()
  {
    __shared__ _CUB::Uninitialized<temp_storage_t> storage;
    return storage.Alias();
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE int validate_offsets(const int* offsets, const int num_runs)
  {
    _CCCL_ASSERT(num_runs >= 1 && num_runs <= MaxRuns, "Run count must be between 1 and MaxRuns");
    const int total = offsets[num_runs];
    _CCCL_ASSERT(offsets[0] == 0 && total >= 0 && total <= merge_policy_t::layout_t::tile_size,
                 "Run offsets must describe a live prefix within the tile");
#ifdef CCCL_ENABLE_DEVICE_ASSERTIONS
    for (int run = 0; run < num_runs; ++run)
    {
      _CCCL_ASSERT(offsets[run] >= 0 && offsets[run] <= offsets[run + 1] && offsets[run + 1] <= total,
                   "Run boundaries must be nondecreasing and within the live prefix");
    }
#endif // CCCL_ENABLE_DEVICE_ASSERTIONS
    return total;
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE KeyT* stage_input(const KeyT* keys, const int total)
  {
    KeyT items[ItemsPerThread];
    _CUB::LoadDirectStriped<block_threads>(static_cast<int>(linear_tid), keys, items, total, KeyT{});

    _CCCL_PRAGMA_UNROLL_FULL()
    for (int item = 0; item < ItemsPerThread; ++item)
    {
      const int rank = static_cast<int>(linear_tid) + (item * block_threads);
      if (rank < total)
      {
        _CUB::detail::uninitialized_copy_single(temp_storage.input.keys + rank, items[item]);
      }
    }
    if (linear_tid == 0)
    {
      const KeyT slack{};
      _CUB::detail::uninitialized_copy_single(temp_storage.input.keys + total, slack);
    }
    ::__syncthreads();

    return temp_storage.input.keys;
  }

  template <typename InputT>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE KeyT* prepare_input(InputT* keys, const int total)
  {
    static_assert(::cuda::std::is_same_v<::cuda::std::remove_const_t<InputT>, KeyT>);
    // Keep shared and global paths separate so pointer-space assumptions only apply to the matching loads.
    if (keys != nullptr && ::cuda::device::is_address_from(keys, ::cuda::device::address_space::shared))
    {
      if constexpr (::cuda::std::is_const_v<InputT>)
      {
        return stage_input(keys, total);
      }
      else
      {
        return keys;
      }
    }

    _CCCL_ASSERT(
      total == 0 || (keys != nullptr && ::cuda::device::is_address_from(keys, ::cuda::device::address_space::global)),
      "Input keys must be in shared or global memory");
    return stage_input(keys, total);
  }

public:
  //! @brief Opaque shared temporary storage; may be aliased with other block primitives after a barrier.
  using TempStorage = Uninitialized<temp_storage_t>;

  //! @name Collective constructors
  //! @{

  //! @brief Constructs the collective with internally allocated shared storage.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE BlockMerge()
      : temp_storage{BlockMerge::private_storage()}
  {}

  //! @brief Constructs the collective using caller-provided shared storage.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE explicit BlockMerge(TempStorage& temp_storage)
      : temp_storage{temp_storage.Alias()}
  {}

  //! @}
  //! @name Collective merge operations
  //! @{

  //! @brief Returns consecutive output keys per thread, value-initializing unused register entries.
  //! @param[in,out] keys Shared or global input keys; only mutable shared input is overwritten.
  //! @param[in] offsets Run boundaries in shared or global memory, disjoint from keys, output, and TempStorage.
  //! @param[in] num_runs Number of sorted runs.
  //! @param[out] out Per-thread blocked output.
  //! @param[in] compare_op Strict weak ordering used to sort every input run; defaults to ascending order.
  template <typename CompareOp = ::cuda::std::less<>, typename InputT>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  Merge(InputT* keys,
        const int* offsets,
        const int num_runs,
        KeyT (&out)[ItemsPerThread],
        CompareOp compare_op = CompareOp{})
  {
    const int total = validate_offsets(offsets, num_runs);
    KeyT* input     = prepare_input(keys, total);
#ifdef CCCL_ENABLE_DEVICE_ASSERTIONS
    _CCCL_ASSERT(merge_policy_t::is_sorted(input, offsets, num_runs, total, linear_tid, compare_op),
                 "Each input run must be sorted by the comparator");
    // Finish validation reads before any thread starts overwriting the input.
    ::__syncthreads();
#endif // CCCL_ENABLE_DEVICE_ASSERTIONS
    internal_block_merge_t{temp_storage.merge, linear_tid}.merge(input, offsets, num_runs, out, compare_op);
  }

  //! @brief Returns the shared buffer containing the merged live prefix.
  //! @param[in,out] keys Shared or global input keys; only mutable shared input is overwritten.
  //! @param[in] offsets Run boundaries in shared or global memory, disjoint from keys, output, and TempStorage.
  //! @param[in] num_runs Number of sorted runs.
  //! @param[in] compare_op Strict weak ordering used to sort every input run; defaults to ascending order.
  //! @return A pointer into keys or TempStorage, valid until those allocations are reused.
  template <typename CompareOp = ::cuda::std::less<>, typename InputT>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE const KeyT*
  MergeToShared(InputT* keys, const int* offsets, const int num_runs, CompareOp compare_op = CompareOp{})
  {
    const int total = validate_offsets(offsets, num_runs);
    KeyT* input     = prepare_input(keys, total);
#ifdef CCCL_ENABLE_DEVICE_ASSERTIONS
    _CCCL_ASSERT(merge_policy_t::is_sorted(input, offsets, num_runs, total, linear_tid, compare_op),
                 "Each input run must be sorted by the comparator");
    // Finish validation reads before any thread starts overwriting the input.
    ::__syncthreads();
#endif // CCCL_ENABLE_DEVICE_ASSERTIONS
    return internal_block_merge_t{temp_storage.merge, linear_tid}.merge_to_shared(input, offsets, num_runs, compare_op);
  }
  //! @}
};
CUB_NAMESPACE_END
