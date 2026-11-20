// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! Implement kernel for DeviceSegmentedScan with block-wide workers processing
//! individual segments.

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
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/detail/segmented_scan_helpers.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/iterator/cache_modified_input_iterator.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_macro.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__functional/minimum.h>
#include <cuda/__iterator/counting_iterator.h>
#include <cuda/__iterator/strided_iterator.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_pointer.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/span>

#if _CCCL_HAS_CONCEPTS()
#  include <cub/device/dispatch/tuning/tuning_segmented_scan.cuh>
#endif // _CCCL_HAS_CONCEPTS()

CUB_NAMESPACE_BEGIN

namespace detail::segmented_scan
{
//! @brief agent_segmented_scan implements CTAs independently processing one or more segments
//!        of a device-wide segmented prefix scan.
//!
//! @tparam SegmentedScanPolicyGetterT
//!   Nullary callable type for getting SegmentedScanPolicy
//!
//! @tparam InputIteratorT
//!   Random-access input iterator type
//!
//! @tparam OutputIteratorT
//!   Random-access output iterator type
//!
//! @tparam OffsetT
//!   Integer type for global offsets
//!
//! @tparam ScanOpT
//!   Scan functor type
//!
//! @tparam InitValueT
//!   The init_value element for ScanOpT type (cub::NullType for inclusive scan)
//!
//! @tparam AccumT
//!   The type of intermediate accumulator (according to P2322R6)
//!
//! @tparam FixedSize
//!   Whether all segments have the same, known size, so that no cumulative segment sizes are stored
//!
template <typename SegmentedScanPolicyGetterT,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename OffsetT,
          typename ScanOpT,
          typename InitValueT,
          typename AccumT,
          bool ForceInclusive = false,
          bool FixedSize      = false>
struct agent_segmented_scan
{
private:
  //---------------------------------------------------------------------
  // Types and constants
  //---------------------------------------------------------------------

  using input_t = cub::detail::it_value_t<InputIteratorT>;

  static constexpr auto agent_policy = SegmentedScanPolicyGetterT{}().block;

  // Input iterator wrapper type (for applying cache modifier)
  // Wrap the native input pointer with CacheModifiedInputIterator
  // or directly use the supplied input iterator type
  using wrapped_input_iterator_t =
    ::cuda::std::conditional_t<::cuda::std::is_pointer_v<InputIteratorT>,
                               detail::CacheModifiedInputIterator<agent_policy.load_modifier, input_t, OffsetT>,
                               InputIteratorT>;

  // Using cub::NullType means no initial value is provided
  static constexpr bool has_init = !::cuda::std::is_same_v<InitValueT, NullType>;
  // We are relying on either initial value being `NullType`
  // or the ForceInclusive tag to be true for inclusive scan
  // to get picked up.
  static constexpr bool is_inclusive     = ForceInclusive || !has_init;
  static constexpr int threads_per_block = agent_policy.threads_per_block;
  static constexpr int items_per_thread  = agent_policy.items_per_thread;
  static constexpr int tile_items        = threads_per_block * items_per_thread;
  static constexpr int max_segments      = agent_policy.max_segments;

  static constexpr bool multi_segment_enabled = (max_segments > 1);

  static constexpr auto load_algorithm  = agent_policy.load_algorithm;
  static constexpr auto store_algorithm = agent_policy.store_algorithm;
  static constexpr auto scan_algorithm  = agent_policy.scan_algorithm;

  // The block-wide scan requires the items in a blocked arrangement
  static_assert(load_algorithm != BLOCK_LOAD_STRIPED,
                "SegmentedScanBlockPolicy: load_algorithm must not be BLOCK_LOAD_STRIPED, since the scan requires a "
                "blocked arrangement");
  static_assert(store_algorithm != BLOCK_STORE_STRIPED,
                "SegmentedScanBlockPolicy: store_algorithm must not be BLOCK_STORE_STRIPED, since the scan produces a "
                "blocked arrangement");

  using block_load_t  = BlockLoad<AccumT, threads_per_block, items_per_thread, load_algorithm>;
  using block_store_t = BlockStore<AccumT, threads_per_block, items_per_thread, store_algorithm>;
  using block_scan_t  = BlockScan<AccumT, threads_per_block, scan_algorithm>;

  union _single_segment_algorithms_storage_t
  {
    typename block_load_t::TempStorage load;
    typename block_store_t::TempStorage store;
    typename block_scan_t::TempStorage scan;
  };

  struct _single_segment_temp_storage_t
  {
    _single_segment_algorithms_storage_t reused;
  };

  using augmented_accum_t = agent_segmented_scan_compute_t<AccumT, max_segments>;

  using block_load_aug_t    = BlockLoad<augmented_accum_t, threads_per_block, items_per_thread, load_algorithm>;
  using block_store_aug_t   = BlockStore<augmented_accum_t, threads_per_block, items_per_thread, store_algorithm>;
  using block_scan_aug_t    = BlockScan<augmented_accum_t, threads_per_block, scan_algorithm>;
  using block_offset_scan_t = BlockScan<OffsetT, threads_per_block, scan_algorithm>;
  using block_reduce_t      = BlockReduce<unsigned int, threads_per_block>;

  union _multiple_segment_algorithms_storage_t
  {
    typename block_load_t::TempStorage load;
    typename block_store_t::TempStorage store;
    typename block_scan_t::TempStorage scan;
    typename block_load_aug_t::TempStorage load_aug;
    typename block_store_aug_t::TempStorage store_aug;
    typename block_scan_aug_t::TempStorage scan_aug;
    typename block_offset_scan_t::TempStorage offset_scan;
    typename block_reduce_t::TempStorage min_reduce;
  };

  struct _multi_segment_temp_storage_t
  {
    OffsetT logical_segment_offsets[max_segments];
    unsigned int fixed_size_mask;
    _multiple_segment_algorithms_storage_t reused;
  };

  struct _fixed_size_multi_segment_temp_storage_t
  {
    _multiple_segment_algorithms_storage_t reused;
  };

  using _TempStorage _CCCL_NODEBUG = ::cuda::std::conditional_t<
    multi_segment_enabled,
    ::cuda::std::conditional_t<FixedSize, _fixed_size_multi_segment_temp_storage_t, _multi_segment_temp_storage_t>,
    _single_segment_temp_storage_t>;

  _TempStorage& temp_storage; ///< Reference to temp_storage
  wrapped_input_iterator_t d_in; ///< Input data
  OutputIteratorT d_out; ///< Output data
  ScanOpT scan_op; ///< Binary associative scan operator
  InitValueT initial_value; ///< The initial value element for ScanOpT

public:
  // Alias wrapper allowing storage to be unioned
  using TempStorage = Uninitialized<_TempStorage>;

  //---------------------------------------------------------------------
  // Constructor
  //---------------------------------------------------------------------

  _CCCL_DEVICE_API _CCCL_FORCEINLINE agent_segmented_scan(
    TempStorage& temp_storage, InputIteratorT d_in, OutputIteratorT d_out, ScanOpT scan_op, InitValueT initial_value)
      : temp_storage(temp_storage.Alias())
      , d_in(d_in)
      , d_out(d_out)
      , scan_op(scan_op)
      , initial_value(initial_value)
  {}

  //! @brief Scan one segment of values
  //!
  //! @param input_begin_idx
  //!   Index of start of the segment in input array
  //!
  //! @param input_end_idx
  //!  Index of end of the segment in input array
  //!
  //! @param output_begin_idx
  //!  Index of start of the segment's prefix scan result in the output array
  //!
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  scan_one_segment(OffsetT input_begin_idx, OffsetT input_end_idx, OffsetT output_begin_idx)
  {
    const OffsetT segment_items = (::cuda::std::max) (input_end_idx, input_begin_idx) - input_begin_idx;
    const OffsetT n_chunks      = ::cuda::ceil_div(segment_items, tile_items);

    AccumT exclusive_prefix{};
    worker_prefix_callback_t prefix_op{exclusive_prefix, scan_op};

    for (OffsetT chunk_id = 0; chunk_id < n_chunks;)
    {
      const OffsetT chunk_begin = input_begin_idx + (chunk_id * tile_items);
      // Subtract first in the fixed-size path to avoid overflow for segments ending close to the maximum of OffsetT
      const OffsetT chunk_end =
        FixedSize ? chunk_begin + (::cuda::std::min) (static_cast<OffsetT>(tile_items), input_end_idx - chunk_begin)
                  : (::cuda::std::min) (chunk_begin + tile_items, input_end_idx);

      // chunk_size <= TILE_ITEMS, casting to int is safe
      const int chunk_size = static_cast<int>(chunk_end - chunk_begin);

      AccumT thread_values[items_per_thread];
      {
        block_load_t loader(temp_storage.reused.load);
        if (chunk_size == tile_items)
        {
          loader.Load(d_in + chunk_begin, thread_values);
        }
        else
        {
          loader.Load(d_in + chunk_begin, thread_values, chunk_size, AccumT{});
        }
      }
      __syncthreads();

      {
        block_scan_t scanner(temp_storage.reused.scan);
        if (chunk_id == 0)
        {
          // Initialize exclusive_prefix, referenced from prefix_op
          scan_first_tile(scanner, thread_values, initial_value, scan_op, exclusive_prefix);
        }
        else
        {
          scan_later_tile(scanner, thread_values, scan_op, prefix_op);
        }
      }
      __syncthreads();

      {
        block_store_t storer(temp_storage.reused.store);
        if (chunk_size == tile_items)
        {
          storer.Store(d_out + output_begin_idx + (chunk_id * tile_items), // NOLINT(bugprone-misplaced-widening-cast)
                       thread_values);
        }
        else
        {
          storer.Store(d_out + output_begin_idx + (chunk_id * tile_items), // NOLINT(bugprone-misplaced-widening-cast)
                       thread_values,
                       chunk_size);
        }
      }
      if (++chunk_id < n_chunks)
      {
        __syncthreads();
      }
    }
  };

  //! @brief Scan dynamically specified number of segments of values
  template <typename InputBeginOffsetIteratorT,
            typename InputEndOffsetIteratorT,
            typename OutputBeginOffsetIteratorT,
            ::cuda::std::size_t NumSegments                  = max_segments,
            ::cuda::std::enable_if_t<(NumSegments > 1), int> = 0>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void scan_segments(
    InputBeginOffsetIteratorT input_begin_idx_it,
    InputEndOffsetIteratorT input_end_idx_it,
    OutputBeginOffsetIteratorT output_begin_idx_it,
    int n_segments)
  {
    static_assert(::cuda::std::is_convertible_v<::cuda::std::iter_reference_t<InputBeginOffsetIteratorT>, OffsetT>,
                  "Unexpected iterator type");
    static_assert(::cuda::std::is_convertible_v<::cuda::std::iter_reference_t<InputEndOffsetIteratorT>, OffsetT>,
                  "Unexpected iterator type");
    static_assert(::cuda::std::is_convertible_v<::cuda::std::iter_reference_t<OutputBeginOffsetIteratorT>, OffsetT>,
                  "Unexpected iterator type");

    static_assert(NumSegments <= max_segments,
                  "Template value NumSegments of consume_ranges method must not exceed class template value "
                  "controlling size of shared memory array");

    _CCCL_ASSERT(n_segments > 0, "Number of segments per worker should be positive");
    _CCCL_ASSERT(n_segments <= NumSegments, "Number of segments per worker exceeds statically provisioned storage");

    // cooperatively compute inclusive scan of sizes of segments to be processed by this block
    {
      const auto tid = threadIdx.x;

      // assume all segments have the same size
      if (tid == 0)
      {
        temp_storage.fixed_size_mask = 1u;
      }

      n_segments               = (::cuda::std::min) (n_segments, static_cast<int>(NumSegments));
      const unsigned n_chunks  = ::cuda::ceil_div(n_segments, threads_per_block);
      OffsetT exclusive_prefix = 0;
      using plus_t             = ::cuda::std::plus<>;
      const plus_t offsets_scan_op{};
      worker_prefix_callback_t prefix_callback_op{exclusive_prefix, offsets_scan_op};

      for (unsigned chunk_id = 0; chunk_id < n_chunks; ++chunk_id)
      {
        const unsigned work_id = (chunk_id * threads_per_block) + tid;

        // TODO: use BlockLoad to load
        const OffsetT input_segment_begin = (work_id < n_segments) ? input_begin_idx_it[work_id] : 0;
        const OffsetT input_segment_end   = (work_id < n_segments) ? input_end_idx_it[work_id] : 0;
        const OffsetT segment_size = (::cuda::std::max) (input_segment_end, input_segment_begin) - input_segment_begin;

        block_offset_scan_t offset_scanner(temp_storage.reused.offset_scan);

        OffsetT prefix;
        offset_scanner.InclusiveSum(segment_size, prefix, prefix_callback_op);

        if (work_id < n_segments)
        {
          temp_storage.logical_segment_offsets[work_id] = prefix;
        }
        __syncthreads();

        block_reduce_t min_reducer(temp_storage.reused.min_reduce);
        ::cuda::minimum<unsigned int> min_op;

        const unsigned int fixed_size_check =
          ((work_id >= n_segments) || (prefix == (work_id + 1) * temp_storage.logical_segment_offsets[0])) ? 1u : 0u;
        const unsigned int block_fixed_size_check = min_reducer.Reduce(fixed_size_check, min_op);
        if (tid == 0)
        {
          temp_storage.fixed_size_mask = min_op(temp_storage.fixed_size_mask, block_fixed_size_check);
        }
        __syncthreads();
      }
    }

    const ::cuda::std::span<OffsetT> cum_sizes{
      temp_storage.logical_segment_offsets, static_cast<::cuda::std::size_t>(n_segments)};

    const OffsetT items_per_block = cum_sizes[n_segments - 1];

    if (temp_storage.fixed_size_mask && (items_per_block > 0))
    {
      // fast path: assumes all segments have identical size (checked via fixed_size_mask)
      // fixed-size searcher can cheaply identify which segment an element belongs to
      // using segment_id = elem_id / segment_size;
      const auto segment_size = cum_sizes[0];
      _CCCL_ASSERT((segment_size > 0) && ((items_per_block % segment_size) == 0),
                   "Precondition violated, likely due to a race condition");

      const bag_of_fixed_size_segments searcher{segment_size};
      scan_segments_chunked(searcher, input_begin_idx_it, output_begin_idx_it, items_per_block);
    }
    else
    {
      // Branchless search is faster
      constexpr bool use_branchless = true;

      if constexpr (use_branchless)
      {
        /*
## varying_size_segments

### [0] NVIDIA RTX A6000

| T{ct} | OffsetT{ct} | Elements{io} | #Seg{io} | $Seg/Worker{io} | Worker{io} | Samples | BWUtil |
|-------|-------------|--------------|----------|-----------------|------------|---------|--------|
|   I32 |         I32 |    2^27      |       57 |             216 |      block |    672x | 51.97% |
|   I32 |         I32 |    2^27      |       57 |              18 |       warp |   2832x | 86.45% |
|   I64 |         I32 |    2^27      |       57 |             216 |      block |    720x | 76.07% |
|   I64 |         I32 |    2^27      |       57 |              18 |       warp |    784x | 86.95% |
         */
        // searcher locates segment_id using branchless linear/binary search in cum_sizes
        const auto searcher =
          _CUB::detail::segmented_scan::make_statically_bound_bag_of_segments<NumSegments>(cum_sizes);
        scan_segments_chunked(searcher, input_begin_idx_it, output_begin_idx_it, items_per_block);
      }
      else
      {
        /*
## varying_size_segments

### [0] NVIDIA RTX A6000

| T{ct} | OffsetT{ct} | Elements{io} | #Seg{io} | #Seg/Worker{io} | Worker{io} | Samples | BWUtil |
|-------|-------------|--------------|----------|-----------------|------------|---------|--------|
|   I32 |         I32 |     2^27     |       57 |             117 |      block |    944x | 39.85% |
|   I32 |         I32 |     2^27     |       57 |              18 |       warp |   2821x | 86.41% |
|   I64 |         I32 |     2^27     |       57 |             117 |      block |    544x | 53.11% |
|   I64 |         I32 |     2^27     |       57 |              18 |       warp |    752x | 86.90% |
         */

        // searcher locates segment_id using linear/binary search in cum_sizes
        // binary search is using while-loop based cub::std::upper_bound
        bag_of_segments searcher{cum_sizes};
        scan_segments_chunked(searcher, input_begin_idx_it, output_begin_idx_it, items_per_block);
      }
    }
  }

  //! @brief Scan contiguous segments of segment_size items each
  template <::cuda::std::size_t NumSegments = max_segments, ::cuda::std::enable_if_t<(NumSegments > 1), int> = 0>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void scan_fixed_size_segments(OffsetT segment_size, int n_segments)
  {
    _CCCL_ASSERT(segment_size > 0, "Segment size should be positive");
    _CCCL_ASSERT(n_segments > 0 && n_segments <= NumSegments, "Number of segments per worker is out of range");

    const bag_of_fixed_size_segments searcher{segment_size};
    const auto begin_idx_it = ::cuda::make_strided_iterator(::cuda::counting_iterator<OffsetT>{0}, segment_size);
    scan_segments_chunked(searcher, begin_idx_it, begin_idx_it, static_cast<OffsetT>(segment_size * n_segments));
  }

private:
  template <typename SearcherT, typename InputBeginOffsetIteratorT, typename OutputBeginOffsetIteratorT>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void scan_segments_chunked(
    const SearcherT& searcher,
    InputBeginOffsetIteratorT input_begin_idx_it,
    OutputBeginOffsetIteratorT output_begin_idx_it,
    OffsetT items_per_block)
  {
    const OffsetT n_chunks = ::cuda::ceil_div(items_per_block, tile_items);

    using augmented_scan_op_t = schwarz_scan_op<ScanOpT, AccumT>;

    augmented_scan_op_t augmented_scan_op{scan_op};

    augmented_accum_t exclusive_prefix{};
    worker_prefix_callback_t prefix_op{exclusive_prefix, augmented_scan_op};

    augmented_accum_t thread_flag_values[items_per_thread];
    for (OffsetT chunk_id = 0; chunk_id < n_chunks;)
    {
      const OffsetT chunk_begin = chunk_id * tile_items;
      const OffsetT chunk_end   = (::cuda::std::min) (chunk_begin + tile_items, items_per_block);

      // chunk_size <= TILE_ITEMS, casting to int is safe
      const int chunk_size = static_cast<int>(chunk_end - chunk_begin);

      // load values, and pack them into head_flag-value pairs
      {
        constexpr auto oob_default = augmented_value_t{AccumT{}, false};

        block_load_aug_t loader(temp_storage.reused.load_aug);
        if constexpr (has_init)
        {
          const packer_iv<ScanOpT, AccumT> packer_op{scan_op, initial_value};
          const multi_segmented_input_iterator it_in{d_in, chunk_begin, searcher, input_begin_idx_it, packer_op};

          if (chunk_size == tile_items)
          {
            loader.Load(it_in, thread_flag_values);
          }
          else
          {
            loader.Load(it_in, thread_flag_values, chunk_size, oob_default);
          }
        }
        else
        {
          constexpr packer<AccumT> packer_op{};
          const multi_segmented_input_iterator it_in{d_in, chunk_begin, searcher, input_begin_idx_it, packer_op};

          if (chunk_size == tile_items)
          {
            loader.Load(it_in, thread_flag_values);
          }
          else
          {
            loader.Load(it_in, thread_flag_values, chunk_size, oob_default);
          }
        }
      }
      __syncthreads();

      {
        block_scan_aug_t scanner(temp_storage.reused.scan_aug);
        if (chunk_id == 0)
        {
          const auto augmented_init_value = [&]() {
            if constexpr (has_init)
            {
              return augmented_value_t{initial_value, false};
            }
            else
            {
              return augmented_value_t{AccumT{}, false};
            }
          }();
          // Initialize exclusive_prefix, referenced from prefix_op
          scan_first_tile(scanner, thread_flag_values, augmented_init_value, augmented_scan_op, exclusive_prefix);
        }
        else
        {
          scan_later_tile(scanner, thread_flag_values, augmented_scan_op, prefix_op);
        }
      }
      __syncthreads();

      // store prefix-scan values, discarding head flags
      {
        const OffsetT out_offset = chunk_id * tile_items;

        block_store_aug_t storer(temp_storage.reused.store_aug);
        if constexpr (is_inclusive)
        {
          constexpr projector<AccumT> projector_op{};
          const multi_segmented_output_iterator it_out{d_out, out_offset, searcher, output_begin_idx_it, projector_op};

          if (chunk_size == tile_items)
          {
            storer.Store(it_out, thread_flag_values);
          }
          else
          {
            storer.Store(it_out, thread_flag_values, chunk_size);
          }
        }
        else
        {
          const projector_iv<AccumT> projector_op{initial_value};
          const multi_segmented_output_iterator it_out{d_out, out_offset, searcher, output_begin_idx_it, projector_op};
          if (chunk_size == tile_items)
          {
            storer.Store(it_out, thread_flag_values);
          }
          else
          {
            storer.Store(it_out, thread_flag_values, chunk_size);
          }
        }
      }
      // Avoiding synchronization at the end of last chunk
      // could save up to 10% of performance for very short segments
      if (++chunk_id < n_chunks)
      {
        __syncthreads();
      }
    }
  }

  template <typename ScannerT,
            typename ItemTy,
            typename InitValueTy,
            typename ScanOpTy,
            bool IsInclusive = is_inclusive,
            bool HasInit     = has_init>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void scan_first_tile(
    ScannerT& scanner,
    ItemTy (&items)[items_per_thread],
    InitValueTy init_value,
    ScanOpTy scan_op,
    ItemTy& block_aggregate)
  {
    if constexpr (HasInit)
    {
      const ItemTy converted_init_value = _CUB::detail::segmented_scan::convert_initial_value<ItemTy>(init_value);
      if constexpr (IsInclusive)
      {
        scanner.InclusiveScan(items, items, converted_init_value, scan_op, block_aggregate);
      }
      else
      {
        scanner.ExclusiveScan(items, items, converted_init_value, scan_op, block_aggregate);
      }
      block_aggregate = scan_op(converted_init_value, block_aggregate);
    }
    else
    {
      static_assert(IsInclusive, "Unexpected ExclusiveScan without initial value call");
      scanner.InclusiveScan(items, items, scan_op, block_aggregate);
    }
  }

  template <typename ScannerT, typename ItemTy, typename ScanOpTy, typename PrefixCallback, bool IsInclusive = is_inclusive>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  scan_later_tile(ScannerT& scanner, ItemTy (&items)[items_per_thread], ScanOpTy scan_op, PrefixCallback& prefix_op)
  {
    if constexpr (IsInclusive)
    {
      scanner.InclusiveScan(items, items, scan_op, prefix_op);
    }
    else
    {
      scanner.ExclusiveScan(items, items, scan_op, prefix_op);
    }
  }
};

template <typename PolicySelector,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename BeginOffsetIteratorInputT,
          typename EndOffsetIteratorInputT,
          typename BeginOffsetIteratorOutputT,
          typename OffsetT,
          typename ScanOpT,
          typename InitValueT,
          typename AccumT,
          bool ForceInclusive,
          typename ActualInitValueT = typename InitValueT::value_type>
#if _CCCL_HAS_CONCEPTS()
  requires segmented_scan_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
__launch_bounds__(_CUB::detail::current_policy<PolicySelector>().block.threads_per_block)
  _CCCL_KERNEL_ATTRIBUTES void device_segmented_scan_kernel(
    const InputIteratorT d_in,
    const OutputIteratorT d_out,
    const BeginOffsetIteratorInputT begin_offset_d_in,
    const EndOffsetIteratorInputT end_offset_d_in,
    const BeginOffsetIteratorOutputT begin_offset_d_out,
    const OffsetT n_segments,
    const ScanOpT scan_op,
    const InitValueT init_value,
    const int num_segments_per_worker)
{
  static constexpr auto policy = _CUB::detail::current_policy<PolicySelector>();
  static_assert(policy.block.load_modifier != CacheLoadModifier::LOAD_LDG,
                "The memory consistency model does not apply to texture accesses");

  struct policy_getter
  {
    _CCCL_HOST_DEVICE_API constexpr auto operator()() const
    {
      return policy;
    }
  };

  using agent_t =
    agent_segmented_scan<policy_getter,
                         InputIteratorT,
                         OutputIteratorT,
                         OffsetT,
                         ScanOpT,
                         ActualInitValueT,
                         AccumT,
                         ForceInclusive>;

  __shared__ typename agent_t::TempStorage temp_storage;

  const ActualInitValueT _init_value = init_value;

  _CCCL_ASSERT(num_segments_per_worker > 0, "Number of segments to be processed by block must be positive");
  _CCCL_ASSERT(num_segments_per_worker <= policy.block.max_segments,
               "Requested number of segments to be processed by block exceeds compile-time maximum");

  const auto work_id = num_segments_per_worker * blockIdx.x;

  agent_t agent(temp_storage, d_in, d_out, scan_op, _init_value);

  if constexpr (policy.block.max_segments == 1)
  {
    _CCCL_ASSERT(num_segments_per_worker == 1, "Inconsistent parameters in device_segmented_scan_kernel");
    _CCCL_ASSERT(work_id < n_segments, "device_segmented_scan_kernel launch configuration results in access violation");

    const OffsetT input_begin_idx  = begin_offset_d_in[work_id];
    const OffsetT input_end_idx    = end_offset_d_in[work_id];
    const OffsetT output_begin_idx = begin_offset_d_out[work_id];

    agent.scan_one_segment(input_begin_idx, input_end_idx, output_begin_idx);
  }
  else
  {
    if (work_id >= n_segments)
    {
      return;
    }

    const auto start_offset         = work_id;
    const auto suggested_end_offset = start_offset + num_segments_per_worker;

    using IdT             = decltype(work_id);
    const auto end_offset = ::cuda::std::min<IdT>(suggested_end_offset, n_segments);
    const int size        = end_offset - start_offset;

    auto worker_input_begin_idx_it  = begin_offset_d_in + start_offset;
    auto worker_input_end_idx_it    = end_offset_d_in + start_offset;
    auto worker_output_begin_idx_it = begin_offset_d_out + start_offset;

    if (size == 1)
    {
      agent.scan_one_segment(worker_input_begin_idx_it[0], worker_input_end_idx_it[0], worker_output_begin_idx_it[0]);
    }
    else
    {
      agent.scan_segments(worker_input_begin_idx_it, worker_input_end_idx_it, worker_output_begin_idx_it, size);
    }
  }
}

//! Each block scans up to segments_per_block consecutive segments. Several segments share a block only when they
//! fit into one tile, so they are always scanned with 32-bit offsets, which avoids 64-bit divisions when locating
//! segments.
template <typename PolicySelector,
          typename InputIteratorT,
          typename OutputIteratorT,
          typename OffsetT,
          typename ScanOpT,
          typename InitValueT,
          typename AccumT,
          bool ForceInclusive,
          typename ActualInitValueT = typename InitValueT::value_type>
#if _CCCL_HAS_CONCEPTS()
  requires segmented_scan_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
__launch_bounds__(_CUB::detail::current_policy<PolicySelector>().block.threads_per_block)
  _CCCL_KERNEL_ATTRIBUTES void device_fixed_size_segmented_scan_kernel(
    const InputIteratorT d_in,
    const OutputIteratorT d_out,
    const int n_segments,
    const OffsetT segment_size,
    const ScanOpT scan_op,
    const InitValueT init_value,
    const int segments_per_block)
{
  static constexpr auto policy = _CUB::detail::current_policy<PolicySelector>();
  static_assert(policy.block.load_modifier != CacheLoadModifier::LOAD_LDG,
                "The memory consistency model does not apply to texture accesses");

  struct policy_getter
  {
    _CCCL_HOST_DEVICE_API constexpr auto operator()() const
    {
      return policy;
    }
  };

  using agent_t = agent_segmented_scan<
    policy_getter,
    InputIteratorT,
    OutputIteratorT,
    OffsetT,
    ScanOpT,
    ActualInitValueT,
    AccumT,
    ForceInclusive,
    /* FixedSize */ true>;
  using multi_segment_agent_t = agent_segmented_scan<
    policy_getter,
    InputIteratorT,
    OutputIteratorT,
    int,
    ScanOpT,
    ActualInitValueT,
    AccumT,
    ForceInclusive,
    /* FixedSize */ true>;

  union temp_storage_t
  {
    typename agent_t::TempStorage one_segment;
    typename multi_segment_agent_t::TempStorage multi_segment;
  };
  __shared__ temp_storage_t temp_storage;

  _CCCL_ASSERT(segments_per_block > 0 && segments_per_block <= policy.block.max_segments,
               "Number of segments per block is out of range");

  // first_segment < n_segments, so it fits into int
  const int first_segment = static_cast<int>(blockIdx.x) * segments_per_block;
  const auto first_item   = static_cast<::cuda::std::int64_t>(first_segment) * segment_size;

  agent_t agent(temp_storage.one_segment, d_in + first_item, d_out + first_item, scan_op, init_value);

  if constexpr (policy.block.max_segments == 1)
  {
    agent.scan_one_segment(0, segment_size, 0);
  }
  else
  {
    const int size = (::cuda::std::min) (segments_per_block, n_segments - first_segment);
    if (size == 1)
    {
      agent.scan_one_segment(0, segment_size, 0);
    }
    else if constexpr (::cuda::std::is_same_v<OffsetT, int>)
    {
      agent.scan_fixed_size_segments(segment_size, size);
    }
    else
    {
      multi_segment_agent_t multi_segment_agent(
        temp_storage.multi_segment, d_in + first_item, d_out + first_item, scan_op, init_value);
      multi_segment_agent.scan_fixed_size_segments(static_cast<int>(segment_size), size);
    }
  }
}
} // namespace detail::segmented_scan

CUB_NAMESPACE_END
