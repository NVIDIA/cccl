// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

/**
 * @file
 * cub::BlockScanWarpscans provides warpscan-based variants of parallel prefix scan across a CUDA thread block.
 */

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
#include <cub/detail/constant.cuh>
#include <cub/detail/row_major_tid.cuh>
#include <cub/detail/uninitialized_copy.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/warp_scan.cuh>

#include <cuda/__cmath/ceil_div.h>
#include <cuda/__ptx/instructions/get_sreg.h>
#include <cuda/std/__utility/move.h>

CUB_NAMESPACE_BEGIN
namespace detail
{
/**
 * @brief BlockScanWarpScans provides warpscan-based variants of parallel prefix scan across a CUDA
 *        thread block.
 *
 * @tparam BlockDimX
 *   The thread block length in threads along the X dimension
 *
 * @tparam BlockDimY
 *   The thread block length in threads along the Y dimension
 *
 * @tparam BlockDimZ
 *   The thread block length in threads along the Z dimension
 */
template <typename T, int BlockDimX, int BlockDimY, int BlockDimZ>
struct BlockScanWarpScans
{
  //---------------------------------------------------------------------
  // Types and constants
  //---------------------------------------------------------------------

  /// Constants
  /// Number of warp threads
  static constexpr int WARP_THREADS = warp_threads;

  /// The thread block size in threads
  static constexpr int BLOCK_THREADS = BlockDimX * BlockDimY * BlockDimZ;

  static_assert(BLOCK_THREADS % WARP_THREADS == 0,
                "BlockScanWarpScans requires a thread block size that is a multiple of the warp size, since every warp "
                "is scanned with a full-warp WarpScan and publishes its aggregate from its last lane");

  /// Number of active warps
  static constexpr int WARPS = ::cuda::ceil_div(BLOCK_THREADS, WARP_THREADS);

  ///  WarpScan utility type
  using WarpScanT = WarpScan<T, WARP_THREADS>;

  ///  WarpScan utility type
  using WarpAggregateScan = WarpScan<T, WARPS>;

  /// Shared memory storage layout type

  struct __align__(32) _TempStorage
  {
    T warp_aggregates[WARPS];

    /// Buffer for warp-synchronous scans
    typename WarpScanT::TempStorage warp_scan[WARPS];

    /// Shared prefix for the entire thread block
    T block_prefix;
  };

  /// Alias wrapper allowing storage to be unioned
  // FIXME(bgruber): _TempStorage requests an alignment of 32, but that was never actually honored due to a bug in
  // cub::Uninitialized<T> (fixed in https://github.com/NVIDIA/cccl/pull/11670). However, correctly respecting the
  // actual alignment causes regressions in several algorithms (e.g. DevicePartition::If, DeviceSelect::Flagged), so
  // this wrapper deliberately only aligns to 16 bytes as a workaround. THIS IS A BUG, and should be fixed.
  struct TempStorage
  {
    alignas(16) char storage[sizeof(_TempStorage)];

    _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE _TempStorage& Alias()
    {
      return reinterpret_cast<_TempStorage&>(*this);
    }
  };

  //---------------------------------------------------------------------
  // Per-thread fields
  //---------------------------------------------------------------------

  // Thread fields
  _TempStorage& temp_storage;
  unsigned int linear_tid;
  unsigned int warp_id;
  unsigned int lane_id;

  //---------------------------------------------------------------------
  // Constructors
  //---------------------------------------------------------------------

  /// Constructor
  _CCCL_DEVICE_API _CCCL_FORCEINLINE BlockScanWarpScans(TempStorage& temp_storage)
      : temp_storage(temp_storage.Alias())
      , linear_tid(_CUB::RowMajorTid(BlockDimX, BlockDimY, BlockDimZ))
      , warp_id((WARPS == 1) ? 0 : linear_tid / WARP_THREADS)
      , lane_id(::cuda::ptx::get_sreg_laneid())
  {}

  //---------------------------------------------------------------------
  // Utility methods
  //---------------------------------------------------------------------

  /**
   * @param[out] warp_prefix
   *   The calling thread's partial reduction
   *
   * @param[in] scan_op
   *   Binary scan operator
   *
   * @param[out] block_aggregate
   *   Threadblock-wide aggregate reduction of input items
   */
  template <typename ScanOp, int WARP>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  ApplyWarpAggregates(T& warp_prefix, ScanOp scan_op, T& block_aggregate, constant_t<WARP> /*addend_warp*/)
  {
    if (warp_id == WARP)
    {
      warp_prefix = block_aggregate;
    }

    T addend        = temp_storage.warp_aggregates[WARP];
    block_aggregate = scan_op(block_aggregate, addend);

    ApplyWarpAggregates(warp_prefix, scan_op, block_aggregate, constant_v<WARP + 1>);
  }

  /**
   * @param[out] warp_prefix
   *   The calling thread's partial reduction
   *
   * @param[in] scan_op
   *   Binary scan operator
   *
   * @param[out] block_aggregat
   *   Threadblock-wide aggregate reduction of input items
   */
  template <typename ScanOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  ApplyWarpAggregates(T& /*warp_prefix*/, ScanOp /*scan_op*/, T& /*block_aggregate*/, constant_t<WARPS> /*addend_warp*/)
  {}

  /**
   * @brief Use the warp-wide aggregates to compute the calling warp's prefix.  Also returns
   *        block-wide aggregate in all threads.
   *
   * @param[in] scan_op
   *   Binary scan operator
   *
   * @param[in] warp_aggregate
   *   <b>[<em>lane</em><sub>WARP_THREADS - 1</sub> only]</b> Warp-wide aggregate reduction of
   *   input items
   *
   * @param[out] block_aggregate
   *   Threadblock-wide aggregate reduction of input items
   */
  template <typename ScanOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T ComputeWarpPrefix(ScanOp scan_op, T warp_aggregate, T& block_aggregate)
  {
    // Last lane in each warp shares its warp-aggregate
    if (lane_id == WARP_THREADS - 1)
    {
      _CUB::detail::uninitialized_copy_single(temp_storage.warp_aggregates + warp_id, warp_aggregate);
    }

    __syncthreads();

    // Accumulate block aggregates and save the one that is our warp's prefix
    T warp_prefix; // NOLINT(cppcoreguidelines-pro-type-member-init), filled by ApplyWarpAggregates
    block_aggregate = temp_storage.warp_aggregates[0];

    // Use template unrolling (since the PTX backend can't handle unrolling it for SM1x)
    // TODO(bgruber): does that still hold today? This is creating a lot of template instantiations
    ApplyWarpAggregates(warp_prefix, scan_op, block_aggregate, constant_v<1>);
    /*
            _CCCL_PRAGMA_UNROLL_FULL()
            for (int WARP = 1; WARP < WARPS; ++WARP)
            {
                if (warp_id == WARP)
                    warp_prefix = block_aggregate;

                T addend = temp_storage.warp_aggregates[WARP];
                block_aggregate = scan_op(block_aggregate, addend);
            }
    */

    return warp_prefix;
  }

  /**
   * @brief Use the warp-wide aggregates and initial-value to compute the calling warp's prefix.
   *        Also returns block-wide aggregate in all threads.
   *
   * @param[in] scan_op
   *   Binary scan operator
   *
   * @param[in] warp_aggregate
   *   <b>[<em>lane</em><sub>WARP_THREADS - 1</sub> only]</b> Warp-wide aggregate reduction of
   * input items
   *
   * @param[out] block_aggregate
   *   Threadblock-wide aggregate reduction of input items
   *
   * @param[in] initial_value
   *   Initial value to seed the exclusive scan
   */
  template <typename ScanOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE T
  ComputeWarpPrefix(ScanOp scan_op, T warp_aggregate, T& block_aggregate, const T& initial_value)
  {
    T warp_prefix = ComputeWarpPrefix(scan_op, warp_aggregate, block_aggregate);

    warp_prefix = scan_op(initial_value, warp_prefix);

    if (warp_id == 0)
    {
      warp_prefix = initial_value;
    }

    return warp_prefix;
  }

  //---------------------------------------------------------------------
  // Exclusive scans
  //---------------------------------------------------------------------

  /**
   * @brief Computes an exclusive thread block-wide prefix scan using the specified binary \p
   *        scan_op functor.  Each thread contributes one input element.  With no initial value,
   *        the output computed for <em>thread</em><sub>0</sub> is undefined.
   *
   * @param[in] input
   *   Calling thread's input item
   *
   * @param[out] exclusive_output
   *   Calling thread's output item (may be aliased to \p input)
   *
   * @param[in] scan_op
   *   Binary scan operator
   */
  template <typename ScanOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void ExclusiveScan(T input, T& exclusive_output, ScanOp scan_op)
  {
    // Compute block-wide exclusive scan.  The exclusive output from tid0 is invalid.
    T block_aggregate;
    ExclusiveScan(input, exclusive_output, scan_op, block_aggregate);
  }

  /**
   * @brief Computes an exclusive thread block-wide prefix scan using the specified binary \p
   *        scan_op functor.  Each thread contributes one input element.
   *
   * @param[in] input
   *   Calling thread's input items
   *
   * @param[out] exclusive_output
   *   Calling thread's output items (may be aliased to \p input)
   *
   * @param[in] initial_value
   *   Initial value to seed the exclusive scan
   *
   * @param[in] scan_op
   *   Binary scan operator
   */
  template <typename ScanOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  ExclusiveScan(T input, T& exclusive_output, const T& initial_value, ScanOp scan_op)
  {
    // ExclusiveScan fills the aggregate before it is read.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    T block_aggregate;
    ExclusiveScan(input, exclusive_output, initial_value, scan_op, block_aggregate);
  }

  /**
   * @brief Computes an exclusive thread block-wide prefix scan using the specified binary \p
   *        scan_op functor. Each thread contributes one input element.  Also provides every
   *        thread with the block-wide \p block_aggregate of all inputs. With no initial value,
   *        the output computed for <em>thread</em><sub>0</sub> is undefined.
   *
   * @param[in] input
   *   Calling thread's input item
   *
   * @param[out] exclusive_output
   *   Calling thread's output item (may be aliased to \p input)
   *
   * @param[in] scan_op
   *   Binary scan operator
   *
   * @param[out] block_aggregate
   *   Threadblock-wide aggregate reduction of input items
   */
  template <typename ScanOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void ExclusiveScan(T input, T& exclusive_output, ScanOp scan_op, T& block_aggregate)
  {
    // Compute warp scan in each warp.  The exclusive output from each lane0 is invalid.
    // WarpScan fills the output before it is read.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    T inclusive_output;
    WarpScanT(temp_storage.warp_scan[warp_id]).Scan(input, inclusive_output, exclusive_output, scan_op);

    // Compute the warp-wide prefix and block-wide aggregate for each warp.  Warp prefix for warp0 is invalid.
    T warp_prefix = ComputeWarpPrefix(scan_op, inclusive_output, block_aggregate);

    // Apply warp prefix to our lane's partial
    if (warp_id != 0)
    {
      exclusive_output = scan_op(warp_prefix, exclusive_output);
      if (lane_id == 0)
      {
        exclusive_output = ::cuda::std::move(warp_prefix);
      }
    }
  }

  /**
   * @brief Computes an exclusive thread block-wide prefix scan using the specified binary \p
   *        scan_op functor.  Each thread contributes one input element.  Also provides every
   *        thread with the block-wide \p block_aggregate of all inputs.
   *
   * @param[in] input
   *   Calling thread's input items
   *
   * @param[out] exclusive_output
   *   Calling thread's output items (may be aliased to \p input)
   *
   * @param[in] initial_value
   *   Initial value to seed the exclusive scan
   *
   * @param[in] scan_op
   *   Binary scan operator
   *
   * @param[out] block_aggregate
   *   Threadblock-wide aggregate reduction of input items
   */
  template <typename ScanOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  ExclusiveScan(T input, T& exclusive_output, const T& initial_value, ScanOp scan_op, T& block_aggregate)
  {
    // Compute warp scan in each warp.  The exclusive output from each lane0 is invalid.
    // WarpScan fills the output before it is read.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    T inclusive_output;
    WarpScanT(temp_storage.warp_scan[warp_id]).Scan(input, inclusive_output, exclusive_output, scan_op);

    // Compute the warp-wide prefix and block-wide aggregate for each warp
    T warp_prefix = ComputeWarpPrefix(scan_op, inclusive_output, block_aggregate, initial_value);

    // Apply warp prefix to our lane's partial
    exclusive_output = scan_op(warp_prefix, exclusive_output);
    if (lane_id == 0)
    {
      exclusive_output = warp_prefix;
    }
  }

  /**
   * @brief Computes an exclusive thread block-wide prefix scan using the specified binary \p
   *        scan_op functor.  Each thread contributes one input element.  the call-back functor \p
   *        block_prefix_callback_op is invoked by the first warp in the block, and the value
   *        returned by <em>lane</em><sub>0</sub> in that warp is used as the "seed" value that
   *        logically prefixes the thread block's scan inputs.  Also provides every thread with
   *        the block-wide \p block_aggregate of all inputs.
   *
   * @param[in] input
   *   Calling thread's input item
   *
   * @param[out] exclusive_output
   *   Calling thread's output item (may be aliased to \p input)
   *
   * @param[in] scan_op
   *   Binary scan operator
   *
   * @param[in-out] block_prefix_callback_op
   *   <b>[<em>warp</em><sub>0</sub> only]</b> Call-back functor for specifying a thread
   *   block-wide prefix to be applied to all inputs.
   */
  template <typename ScanOp, typename BlockPrefixCallbackOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  ExclusiveScan(T input, T& exclusive_output, ScanOp scan_op, BlockPrefixCallbackOp& block_prefix_callback_op)
  {
    // Compute block-wide exclusive scan.  The exclusive output from tid0 is invalid.
    // ExclusiveScan fills the aggregate before it is read.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    T block_aggregate;
    ExclusiveScan(input, exclusive_output, scan_op, block_aggregate);

    // Use the first warp to determine the thread block prefix, returning the result in lane0
    if (warp_id == 0)
    {
      T block_prefix = block_prefix_callback_op(block_aggregate);
      if (lane_id == 0)
      {
        // Share the prefix with all threads
        _CUB::detail::uninitialized_copy_single(&temp_storage.block_prefix, block_prefix);

        exclusive_output = ::cuda::std::move(block_prefix); // The block prefix is the exclusive output for tid0
      }
    }

    __syncthreads();

    // Incorporate thread block prefix into outputs
    T block_prefix = temp_storage.block_prefix;
    if (linear_tid > 0)
    {
      exclusive_output = scan_op(block_prefix, exclusive_output);
    }
  }

  //---------------------------------------------------------------------
  // Inclusive scans
  //---------------------------------------------------------------------

  /**
   * @brief Computes an inclusive thread block-wide prefix scan using the specified binary \p
   *        scan_op functor.  Each thread contributes one input element.
   *
   * @param[in] input
   *   Calling thread's input item
   *
   * @param[out] inclusive_output
   *   Calling thread's output item (may be aliased to \p input)
   *
   * @param[in] scan_op
   *   Binary scan operator
   */
  template <typename ScanOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void InclusiveScan(T input, T& inclusive_output, ScanOp scan_op)
  {
    T block_aggregate;
    InclusiveScan(input, inclusive_output, scan_op, block_aggregate);
  }

  /**
   * @brief Computes an inclusive thread block-wide prefix scan using the specified binary \p
   *        scan_op functor. Each thread contributes one input element. Also provides every
   *        thread with the block-wide \p block_aggregate of all inputs.
   *
   * @param[in] input
   *   Calling thread's input item
   *
   * @param[out] inclusive_output
   *   Calling thread's output item (may be aliased to \p input)
   *
   * @param[in] scan_op
   *   Binary scan operator
   *
   * @param[out] block_aggregate
   *   Threadblock-wide aggregate reduction of input items
   */
  template <typename ScanOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void InclusiveScan(T input, T& inclusive_output, ScanOp scan_op, T& block_aggregate)
  {
    WarpScanT(temp_storage.warp_scan[warp_id]).InclusiveScan(input, inclusive_output, scan_op);

    // Compute the warp-wide prefix and block-wide aggregate for each warp.  Warp prefix for warp0 is invalid.
    T warp_prefix = ComputeWarpPrefix(scan_op, inclusive_output, block_aggregate);

    // Apply warp prefix to our lane's partial
    if (warp_id != 0)
    {
      inclusive_output = scan_op(warp_prefix, inclusive_output);
    }
  }

  /**
   * @brief Computes an inclusive thread block-wide prefix scan using the specified binary \p
   *        scan_op functor. Each thread contributes one input element. the call-back functor \p
   *        block_prefix_callback_op is invoked by the first warp in the block, and the value
   *        returned by <em>lane</em><sub>0</sub> in that warp is used as the "seed" value that
   *        logically prefixes the thread block's scan inputs. Also provides every thread with
   *        the block-wide \p block_aggregate of all inputs.
   *
   * @param[in] input
   *   Calling thread's input item
   *
   * @param[out] exclusive_output
   *   Calling thread's output item (may be aliased to \p input)
   *
   * @param[in] scan_op
   *   Binary scan operator
   *
   * @param[in-out] block_prefix_callback_op
   *   <b>[<em>warp</em><sub>0</sub> only]</b> Call-back functor for specifying a thread
   * block-wide prefix to be applied to all inputs.
   */
  template <typename ScanOp, typename BlockPrefixCallbackOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  InclusiveScan(T input, T& exclusive_output, ScanOp scan_op, BlockPrefixCallbackOp& block_prefix_callback_op)
  {
    // InclusiveScan fills the aggregate before it is read.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    T block_aggregate;
    InclusiveScan(input, exclusive_output, scan_op, block_aggregate);

    // Use the first warp to determine the thread block prefix, returning the result in lane0
    if (warp_id == 0)
    {
      T block_prefix = block_prefix_callback_op(block_aggregate);
      if (lane_id == 0)
      {
        // Share the prefix with all threads
        _CUB::detail::uninitialized_copy_single(&temp_storage.block_prefix, block_prefix);
      }
    }

    __syncthreads();

    // Incorporate thread block prefix into outputs
    T block_prefix   = temp_storage.block_prefix;
    exclusive_output = scan_op(block_prefix, exclusive_output);
  }
};
} // namespace detail

CUB_NAMESPACE_END
