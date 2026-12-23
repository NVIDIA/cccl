// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

//! @file
//! @rst
//! The ``cub::WarpReduce`` class provides :ref:`collective <collective-primitives>` methods for computing a parallel
//! reduction of items partitioned across a CUDA thread warp.
//! @endrst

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
#include <cub/detail/type_traits.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/thread/thread_reduce.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/specializations/warp_reduce_shfl.cuh>

#include <cuda/__functional/maximum.h>
#include <cuda/__functional/minimum.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__type_traits/integral_constant.h>

CUB_NAMESPACE_BEGIN

//! @rst
//! The ``WarpReduce`` class provides :ref:`collective <collective-primitives>` methods for computing a parallel
//! reduction of items partitioned across a CUDA thread warp.
//!
//! .. image:: ../../img/warp_reduce_logo.png
//!     :align: center
//!
//! Overview
//! ++++++++
//!
//! - A `reduction <http://en.wikipedia.org/wiki/Reduce_(higher-order_function)>`__ (or *fold*) uses a binary combining
//!   operator to compute a single aggregate from a list of input elements.
//! - Supports "logical" warps smaller than the physical warp size (e.g., logical warps of 8 threads)
//! - Power-of-two logical warps partition each hardware warp into independent groups. For other sizes, only physical
//!   lanes ``[0, LogicalWarpThreads)`` participate in each hardware warp.
//! - For floating-point types, ``cuda::minimum`` and ``cuda::maximum`` ignore NaN inputs. If all inputs are NaN, the
//!   result is NaN, except for partial reductions that include an identity value (see below).
//!
//! Performance Considerations
//! ++++++++++++++++++++++++++
//!
//! The implementation uses warp-level shuffle, warp redux, vote instructions, and specialized paths, without relying on
//! shared memory.
//!
//! Physical Warp Synchronization
//! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
//!
//! When several logical warps share a physical warp, ``SyncPhysicalWarp = true`` can improve performance.
//!
//! This option can be used only if all lanes in the physical warp have not exited call the same warp collective.
//!
//! Hardware Warp Redux Optimizations
//! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
//!
//! For non-segmented reductions in 32-thread logical warps, ``WarpReduce`` uses PTX ``redux.sync`` for the combinations
//! below. With a run-time item count, this path requires an identity value for the operator and type. Lanes outside the
//! valid range contribute the identity value.
//!
//! - On SM80 and later:
//!
//!   - ``cuda::std::plus``:
//!
//!     - 8-bit, 16-bit, 32-bit integers: A single ``redux.sync.add``
//!     - 64-bit integers: 3x ``redux.sync.add``
//!     - 128-bit integers: 5x ``redux.sync.add``
//!
//!   - ``cuda::minimum`` and ``cuda::maximum``:
//!
//!     - 8-bit, 16-bit, 32-bit integers: A single ``redux.sync.min/max``
//!     - 64-bit integers: 2x ``redux.sync.min/max``
//!     - 128-bit integers: 4x ``redux.sync.min/max``
//!     - ``__half``, ``__nv_bfloat16``, ``float``, ``double``, and ``__float128``: the values are mapped to integers
//!       and reduced as above.
//!
//!   - ``cuda::std::bit_and``, ``cuda::std::bit_or``, and ``cuda::std::bit_xor``: ``redux.sync.<bit_op>``, one
//!     instruction per 32-bit word (one for smaller integers).
//!
//! - On SM100a with PTX ISA 8.6 or 8.7, or targets with the SM100f feature set with PTX ISA 8.8 or later:
//!
//!   - ``cuda::minimum`` and ``cuda::maximum`` for ``float``, ``__half``, and ``__nv_bfloat16``.
//!
//! Warp Shuffle
//! ~~~~~~~~~~~~
//!
//! A single-lane warp returns its per-lane aggregate. For larger logical warps, the shuffle path uses
//! ``ceil(log2(LogicalWarpThreads))`` steps. A non-segmented reduction skips the lane bounds check when all lanes are
//! valid, the logical warp size is a power of two, and the input type is trivially copyable.
//!
//! PTX Shuffle + Predicate Optimizations
//! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
//!
//! When a shuffle reduction must check lane bounds, ``WarpReduce`` uses the predicate output of ``shfl.sync.down.b32``
//! to guard ``cuda::std::plus`` for ``unsigned``, ``long long``, ``unsigned long long``, ``float``, and ``double``.
//!
//! Clamped Shuffle Min/Max Optimization
//! ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
//!
//! ``cuda::minimum`` and ``cuda::maximum`` use a clamped shuffle operation followed by a reduction operation without
//! branches or predicates for all integers and extended floating-point types. The 8- and 16-bit integers are promoted
//! to 32 bits. On targets with slow FP64 operations, ``double`` is mapped to ordered integers.
//!
//! Warp Vote Optimizations
//! ~~~~~~~~~~~~~~~~~~~~~~~
//!
//! For non-segmented reductions of ``bool`` across two or more lanes, these operators use one warp vote.
//! This also applies when only a prefix of the lanes has valid input. By default, the operators use the instructions:
//!
//! - ``cuda::std::logical_or``: ``__any_sync``
//! - ``cuda::std::logical_and``: ``__all_sync``
//!
//! With ``SyncPhysicalWarp = true``, logical warps smaller than 32 lanes use ``__ballot_sync`` for both operators.
//! Each logical warp tests only its own bits in the ballot result.
//!
//! For multi-lane segmented reductions, a ballot identifies segment boundaries. For the two operators above, a
//! 32-thread logical warp uses a second ballot for the input values. Smaller multi-lane logical warps use shuffles.
//!
//! Simple Examples
//! +++++++++++++++
//!
//! @warpcollective{WarpReduce}
//!
//! The code snippet below illustrates four concurrent warp sum reductions within a block of 128 threads (one per each
//! of the 32-thread warps).
//!
//! .. code-block:: c++
//!
//!    #include <cub/warp/warp_reduce.cuh>
//!
//!    __global__ void ExampleKernel(...)
//!    {
//!        // Specialize WarpReduce for type int
//!        using WarpReduce = cub::WarpReduce<int>;
//!        // Allocate WarpReduce shared memory for 4 warps
//!        __shared__ typename WarpReduce::TempStorage temp_storage[4];
//!        // Obtain one input item per thread
//!        int thread_data = ...
//!        // Return the warp-wide sums to each lane0 (threads 0, 32, 64, and 96)
//!        int warp_id   = threadIdx.x / 32;
//!        int aggregate = WarpReduce(temp_storage[warp_id]).Sum(thread_data);
//!    }
//!
//! Suppose the set of input ``thread_data`` across the block of threads is ``{0, 1, 2, 3, ..., 127}``. The
//! corresponding output ``aggregate`` in threads 0, 32, 64, and 96 will be ``496``, ``1520``, ``2544``, and ``3568``,
//! respectively (and is undefined in other threads).
//!
//! The code snippet below illustrates a single warp sum reduction within a block of 128 threads.
//!
//! .. code-block:: c++
//!
//!    #include <cub/warp/warp_reduce.cuh>
//!
//!    __global__ void ExampleKernel(...)
//!    {
//!        // Specialize WarpReduce for type int
//!        using WarpReduce = cub::WarpReduce<int>;
//!        // Allocate WarpReduce shared memory for one warp
//!        __shared__ typename WarpReduce::TempStorage temp_storage;
//!        ...
//!        // Only the first warp performs a reduction
//!        if (threadIdx.x < 32)
//!        {
//!            // Obtain one input item per thread
//!            int thread_data = ...
//!            // Return the warp-wide sum to lane0
//!            int aggregate = WarpReduce(temp_storage).Sum(thread_data);
//!        }
//!    }
//!
//! Suppose the set of input ``thread_data`` across the warp of threads is ``{0, 1, 2, 3, ..., 31}``. The corresponding
//! output ``aggregate`` in thread0 will be ``496`` (and is undefined in other threads).
//! @endrst
//!
//! @tparam T
//!   The reduction input/output element type
//!
//! @tparam LogicalWarpThreads
//!   <b>[optional]</b> The number of threads per "logical" warp (may be less than the number of hardware warp threads).
//!   Default is the warp size of the targeted CUDA compute-capability (e.g., 32 threads for SM20).
//!
//! @tparam SyncPhysicalWarp
//!   **[optional]** If @c true, all lanes in the physical warp that have not exited must call the same warp collective.
//!   Each logical warp still reduces only its own inputs.
template <typename T, int LogicalWarpThreads = detail::warp_threads, bool SyncPhysicalWarp = false>
class WarpReduce
{
  static_assert(LogicalWarpThreads >= 1 && LogicalWarpThreads <= detail::warp_threads,
                "LogicalWarpThreads must be in the range [1, 32]");

  using warp_reduce_t _CCCL_NODEBUG         = detail::WarpReduceShfl<T, LogicalWarpThreads, false, SyncPhysicalWarp>;
  using all_lanes_valid_t _CCCL_NODEBUG     = ::cuda::std::true_type;
  using partial_lanes_valid_t _CCCL_NODEBUG = ::cuda::std::false_type;
  using head_segmented_t _CCCL_NODEBUG      = ::cuda::std::true_type;
  using tail_segmented_t _CCCL_NODEBUG      = ::cuda::std::false_type;

public:
  /// Storage type accepted by the constructor
  using TempStorage = Uninitialized<NullType>;

  //! @name Collective constructors
  //! @{

  //! @rst
  //! Constructor using the memory allocation as temporary storage
  //! @endrst
  _CCCL_DEVICE_API _CCCL_FORCEINLINE WarpReduce(TempStorage& /*temp_storage*/) {}

  //! @}
  //! @name Summation reductions
  //! @{

  //! @rst
  //! Computes a warp-wide sum in the calling warp. The output is valid in warp *lane*\ :sub:`0`.
  //!
  //! .. versionadded:: 2.2.0
  //!    First appears in CUDA Toolkit 12.3.
  //!
  //! Snippet
  //! +++++++
  //!
  //! The code snippet below illustrates four concurrent warp sum reductions within a block of 128 threads (one per each
  //! of the 32-thread warps).
  //!
  //! .. code-block:: c++
  //!
  //!    #include <cub/warp/warp_reduce.cuh>
  //!
  //!    __global__ void ExampleKernel(...)
  //!    {
  //!        // Specialize WarpReduce for type int
  //!        using WarpReduce = cub::WarpReduce<int>;
  //!        // Allocate WarpReduce shared memory for 4 warps
  //!        __shared__ typename WarpReduce::TempStorage temp_storage[4];
  //!        // Obtain one input item per thread
  //!        int thread_data = ...
  //!        // Return the warp-wide sums to each lane0
  //!        int warp_id = threadIdx.x / 32;
  //!        int aggregate = WarpReduce(temp_storage[warp_id]).Sum(thread_data);
  //!    }
  //!
  //! Suppose the set of input ``thread_data`` across the block of threads is ``{0, 1, 2, 3, ..., 127}``. The
  //! corresponding output ``aggregate`` in threads 0, 32, 64, and 96 will be ``496``, ``1520``, ``2544``, and ``3568``,
  //! respectively (and is undefined in other threads).
  //! @endrst
  //!
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Sum(T input)
  {
    return warp_reduce_t{}.Reduce(input, LogicalWarpThreads, ::cuda::std::plus<>{}, all_lanes_valid_t{});
  }

  _CCCL_TEMPLATE(typename InputType)
  _CCCL_REQUIRES(detail::is_fixed_size_random_access_range_v<InputType>)
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Sum(const InputType& input)
  {
    return Reduce(input, ::cuda::std::plus<>{});
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Max(T input)
  {
    return warp_reduce_t{}.Reduce(input, LogicalWarpThreads, ::cuda::maximum<>{}, all_lanes_valid_t{});
  }

  _CCCL_TEMPLATE(typename InputType)
  _CCCL_REQUIRES(detail::is_fixed_size_random_access_range_v<InputType>)
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Max(const InputType& input)
  {
    return Reduce(input, ::cuda::maximum<>{});
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Min(T input)
  {
    return warp_reduce_t{}.Reduce(input, LogicalWarpThreads, ::cuda::minimum<>{}, all_lanes_valid_t{});
  }

  _CCCL_TEMPLATE(typename InputType)
  _CCCL_REQUIRES(detail::is_fixed_size_random_access_range_v<InputType>)
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Min(const InputType& input)
  {
    return Reduce(input, ::cuda::minimum<>{});
  }

  //! @rst
  //! Computes a partially-full warp-wide sum in the calling warp. The output is valid in warp *lane*\ :sub:`0`.
  //!
  //! Only the first ``valid_items`` lanes contribute input. All lanes in the logical warp must have the same value for
  //! ``valid_items``. Otherwise the result is undefined.
  //!
  //! .. versionadded:: 2.2.0
  //!    First appears in CUDA Toolkit 12.3.
  //!
  //! Snippet
  //! +++++++
  //!
  //! In this example, the block has one 32-thread logical warp. All lanes of the logical warp call ``Sum``, but only
  //! the first ``valid_items`` threads contribute to the sum.
  //!
  //! .. code-block:: c++
  //!
  //!    #include <cub/warp/warp_reduce.cuh>
  //!
  //!    __global__ void ExampleKernel(int *d_data, int valid_items)
  //!    {
  //!        // Specialize WarpReduce for type int
  //!        using WarpReduce = cub::WarpReduce<int>;
  //!
  //!        // Allocate WarpReduce shared memory for one warp
  //!        __shared__ typename WarpReduce::TempStorage temp_storage;
  //!
  //!        // Obtain one input item per thread if in range
  //!        int thread_data = (threadIdx.x < valid_items) ? d_data[threadIdx.x] : 0;
  //!
  //!        // Return the warp-wide sums to each lane0
  //!        int aggregate = WarpReduce(temp_storage).Sum(thread_data, valid_items);
  //!    }
  //!
  //! Suppose the input ``d_data`` is ``{0, 1, 2, 3, 4, ...}`` and ``valid_items`` is ``4``. The corresponding output
  //! ``aggregate`` in *lane*\ :sub:`0` is ``6`` (and is undefined in other threads).
  //! @endrst
  //!
  //! @param[in] input
  //!   Calling thread's input
  //!
  //! @param[in] valid_items
  //!   Total number of valid items in the calling thread's logical warp (may be less than ``LogicalWarpThreads``)
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Sum(T input, int valid_items)
  {
    return warp_reduce_t{}.Reduce(input, valid_items, ::cuda::std::plus<>{}, partial_lanes_valid_t{});
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Max(T input, int valid_items)
  {
    return warp_reduce_t{}.Reduce(input, valid_items, ::cuda::maximum<>{}, partial_lanes_valid_t{});
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Min(T input, int valid_items)
  {
    return warp_reduce_t{}.Reduce(input, valid_items, ::cuda::minimum<>{}, partial_lanes_valid_t{});
  }

  //! @rst
  //! Computes a segmented sum in the calling warp where segments are defined by head-flags. The first lane of each
  //! segment receives its result. Lane 0 starts the first segment.
  //!
  //! .. versionadded:: 2.2.0
  //!    First appears in CUDA Toolkit 12.3.
  //!
  //! Snippet
  //! +++++++
  //!
  //! The code snippet below illustrates a head-segmented warp sum reduction within a block of 32 threads (one warp).
  //!
  //! .. code-block:: c++
  //!
  //!    #include <cub/warp/warp_reduce.cuh>
  //!
  //!    __global__ void ExampleKernel(...)
  //!    {
  //!        // Specialize WarpReduce for type int
  //!        using WarpReduce = cub::WarpReduce<int>;
  //!
  //!        // Allocate WarpReduce shared memory for one warp
  //!        __shared__ typename WarpReduce::TempStorage temp_storage;
  //!
  //!        // Obtain one input item and flag per thread
  //!        int thread_data = ...
  //!        int head_flag = ...
  //!
  //!        // Return each segment result to its first lane
  //!        int aggregate = WarpReduce(temp_storage).HeadSegmentedSum(
  //!            thread_data, head_flag);
  //!    }
  //!
  //! Suppose the set of input ``thread_data`` and ``head_flag`` across the block of threads is ``{0, 1, 2, 3, ...,
  //! 31}`` and is ``{1, 0, 0, 0, 1, 0, 0, 0, ..., 1, 0, 0, 0}``, respectively. The corresponding output ``aggregate``
  //! in threads 0, 4, 8, etc. will be ``6``, ``22``, ``38``, etc. (and is undefined in other threads).
  //! @endrst
  //!
  //! @tparam FlagT
  //!   Segment head flag type
  //!
  //! @param[in] input
  //!   Calling thread's input
  //!
  //! @param[in] head_flag
  //!   This lane starts a segment if the flag is nonzero after conversion to ``int``.
  template <typename FlagT>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T HeadSegmentedSum(T input, FlagT head_flag)
  {
    return warp_reduce_t{}.SegmentedReduce(input, head_flag, ::cuda::std::plus<>{}, head_segmented_t{});
  }

  //! @rst
  //! Computes a segmented sum in the calling warp where segments are defined by tail-flags. The first lane of each
  //! segment receives its result. The last logical lane ends the last segment.
  //!
  //! .. versionadded:: 2.2.0
  //!    First appears in CUDA Toolkit 12.3.
  //!
  //! Snippet
  //! +++++++
  //!
  //! The code snippet below illustrates a tail-segmented warp sum reduction within a block of 32 threads (one warp).
  //!
  //! .. code-block:: c++
  //!
  //!    #include <cub/warp/warp_reduce.cuh>
  //!
  //!    __global__ void ExampleKernel(...)
  //!    {
  //!        // Specialize WarpReduce for type int
  //!        using WarpReduce = cub::WarpReduce<int>;
  //!
  //!        // Allocate WarpReduce shared memory for one warp
  //!        __shared__ typename WarpReduce::TempStorage temp_storage;
  //!
  //!        // Obtain one input item and flag per thread
  //!        int thread_data = ...
  //!        int tail_flag = ...
  //!
  //!        // Return each segment result to its first lane
  //!        int aggregate = WarpReduce(temp_storage).TailSegmentedSum(
  //!            thread_data, tail_flag);
  //!    }
  //!
  //! Suppose the set of input ``thread_data`` and ``tail_flag`` across the block of threads is ``{0, 1, 2, 3, ...,
  //! 31}`` and is ``{0, 0, 0, 1, 0, 0, 0, 1, ..., 0, 0, 0, 1}``, respectively. The corresponding output ``aggregate``
  //! in threads 0, 4, 8, etc. will be ``6``, ``22``, ``38``, etc. (and is undefined in other threads).
  //! @endrst
  //!
  //! @tparam FlagT
  //!   Segment tail flag type
  //!
  //! @param[in] input
  //!   Calling thread's input
  //!
  //! @param[in] tail_flag
  //!   This lane ends a segment if the flag is nonzero after conversion to ``int``.
  template <typename FlagT>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T TailSegmentedSum(T input, FlagT tail_flag)
  {
    return warp_reduce_t{}.SegmentedReduce(input, tail_flag, ::cuda::std::plus<>{}, tail_segmented_t{});
  }

  //! @}
  //! @name Generic reductions
  //! @{

  //! @rst
  //! Computes a warp-wide reduction in the calling warp using the specified binary reduction functor. The output is
  //! valid in warp *lane*\ :sub:`0`.
  //!
  //! Supports non-commutative reduction operators
  //!
  //! For floating-point types, ``cuda::minimum`` and ``cuda::maximum`` ignore NaN inputs. If all inputs are NaN, the
  //! result is NaN.
  //!
  //! .. versionadded:: 2.2.0
  //!    First appears in CUDA Toolkit 12.3.
  //!
  //! Snippet
  //! +++++++
  //!
  //! The code snippet below illustrates four concurrent warp max reductions within a block of 128 threads (one per each
  //! of the 32-thread warps).
  //!
  //! .. code-block:: c++
  //!
  //!    #include <cub/warp/warp_reduce.cuh>
  //!
  //!    __global__ void ExampleKernel(...)
  //!    {
  //!        // Specialize WarpReduce for type int
  //!        using WarpReduce = cub::WarpReduce<int>;
  //!
  //!        // Allocate WarpReduce shared memory for 4 warps
  //!        __shared__ typename WarpReduce::TempStorage temp_storage[4];
  //!
  //!        // Obtain one input item per thread
  //!        int thread_data = ...
  //!
  //!        // Return the warp-wide reductions to each lane0
  //!        int warp_id = threadIdx.x / 32;
  //!        int aggregate = WarpReduce(temp_storage[warp_id]).Reduce(
  //!            thread_data, cuda::maximum<>{});
  //!    }
  //!
  //! Suppose the set of input ``thread_data`` across the block of threads is ``{0, 1, 2, 3, ..., 127}``. The
  //! corresponding output ``aggregate`` in threads 0, 32, 64, and 96 will be ``31``, ``63``, ``95``, and ``127``,
  //! respectively (and is undefined in other threads).
  //! @endrst
  //!
  //! @tparam ReductionOp
  //!   **[inferred]** Binary reduction operator type having member `T operator()(const T &a, const T &b)`
  //!
  //! @param[in] input
  //!   Calling thread's input
  //!
  //! @param[in] reduction_op
  //!   Binary reduction operator
  template <typename ReductionOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Reduce(T input, ReductionOp reduction_op)
  {
    return warp_reduce_t{}.Reduce(input, LogicalWarpThreads, reduction_op, all_lanes_valid_t{});
  }

  _CCCL_TEMPLATE(typename InputType, typename ReductionOp)
  _CCCL_REQUIRES(detail::is_fixed_size_random_access_range_v<InputType>)
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Reduce(const InputType& input, ReductionOp reduction_op)
  {
    T thread_reduction = _CUB::ThreadReduce(input, reduction_op);
    return warp_reduce_t{}.Reduce(thread_reduction, LogicalWarpThreads, reduction_op, all_lanes_valid_t{});
  }
  //! @rst
  //! Computes a partially-full warp-wide reduction in the calling warp using the specified binary reduction functor.
  //! The output is valid in warp *lane*\ :sub:`0`.
  //!
  //! Only the first ``valid_items`` lanes contribute input. All lanes in the logical warp must agree on
  //! ``valid_items``. Otherwise the result is undefined.
  //!
  //! Supports non-commutative reduction operators
  //!
  //! For floating-point types, ``cuda::minimum`` and ``cuda::maximum`` ignore NaN inputs. If all valid inputs are NaN,
  //! the result is NaN unless the reduction pads unused lanes with the identity value. In that case, the result is the
  //! identity value. Unused lanes have unspecified values.
  //!
  //! .. versionadded:: 2.2.0
  //!    First appears in CUDA Toolkit 12.3.
  //!
  //! Snippet
  //! +++++++
  //!
  //! In this example, the block has one 32-thread logical warp. All lanes of the logical warp call ``Reduce``, but only
  //! the first ``valid_items`` threads contribute to the maximum.
  //!
  //! .. code-block:: c++
  //!
  //!    #include <cub/warp/warp_reduce.cuh>
  //!
  //!    __global__ void ExampleKernel(int *d_data, int valid_items)
  //!    {
  //!        // Specialize WarpReduce for type int
  //!        using WarpReduce = cub::WarpReduce<int>;
  //!
  //!        // Allocate WarpReduce shared memory for one warp
  //!        __shared__ typename WarpReduce::TempStorage temp_storage;
  //!
  //!        // Obtain one input item per thread if in range
  //!        int thread_data = (threadIdx.x < valid_items) ? d_data[threadIdx.x] : 0;
  //!
  //!        // Return the warp-wide reductions to each lane0
  //!        int aggregate = WarpReduce(temp_storage).Reduce(
  //!            thread_data, cuda::maximum<>{}, valid_items);
  //!    }
  //!
  //! Suppose the input ``d_data`` is ``{0, 1, 2, 3, 4, ... }`` and ``valid_items`` is ``4``. The corresponding output
  //! ``aggregate`` in thread0 is ``3`` (and is undefined in other threads).
  //! @endrst
  //!
  //! @tparam ReductionOp
  //!   **[inferred]** Binary reduction operator type having member `T operator()(const T &a, const T &b)`
  //!
  //! @param[in] input
  //!   Calling thread's input
  //!
  //! @param[in] reduction_op
  //!   Binary reduction operator
  //!
  //! @param[in] valid_items
  //!   Total number of valid items in the calling thread's logical warp (may be less than ``LogicalWarpThreads``)
  template <typename ReductionOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Reduce(T input, ReductionOp reduction_op, int valid_items)
  {
    return warp_reduce_t{}.Reduce(input, valid_items, reduction_op, partial_lanes_valid_t{});
  }

  //! @rst
  //! Computes a segmented reduction in the calling warp where segments are defined by head-flags. The first lane of
  //! each segment receives its result. Lane 0 starts the first segment.
  //!
  //! Supports non-commutative reduction operators
  //!
  //! For floating-point types, ``cuda::minimum`` and ``cuda::maximum`` ignore NaN inputs. If all inputs of a segment
  //! are NaN, the result of that segment is NaN.
  //!
  //! .. versionadded:: 2.2.0
  //!    First appears in CUDA Toolkit 12.3.
  //!
  //! Snippet
  //! +++++++
  //!
  //! The code snippet below illustrates a head-segmented warp max reduction within a block of 32 threads (one warp).
  //!
  //! .. code-block:: c++
  //!
  //!    #include <cub/warp/warp_reduce.cuh>
  //!
  //!    __global__ void ExampleKernel(...)
  //!    {
  //!        // Specialize WarpReduce for type int
  //!        using WarpReduce = cub::WarpReduce<int>;
  //!
  //!        // Allocate WarpReduce shared memory for one warp
  //!        __shared__ typename WarpReduce::TempStorage temp_storage;
  //!
  //!        // Obtain one input item and flag per thread
  //!        int thread_data = ...
  //!        int head_flag = ...
  //!
  //!        // Return each segment result to its first lane
  //!        int aggregate = WarpReduce(temp_storage).HeadSegmentedReduce(
  //!            thread_data, head_flag, cuda::maximum<>{});
  //!    }
  //!
  //! Suppose the set of input ``thread_data`` and ``head_flag`` across the block of threads is ``{0, 1, 2, 3, ...,
  //! 31}`` and is ``{1, 0, 0, 0, 1, 0, 0, 0, ..., 1, 0, 0, 0}``, respectively. The corresponding output ``aggregate``
  //! in threads 0, 4, 8, etc. will be ``3``, ``7``, ``11``, etc. (and is undefined in other threads).
  //! @endrst
  //!
  //! @tparam ReductionOp
  //!   **[inferred]** Binary reduction operator type having member `T operator()(const T &a, const T &b)`
  //!
  //! @tparam FlagT
  //!   Segment head flag type
  //!
  //! @param[in] input
  //!   Calling thread's input
  //!
  //! @param[in] head_flag
  //!   This lane starts a segment if the flag is nonzero after conversion to ``int``.
  //!
  //! @param[in] reduction_op
  //!   Reduction operator
  template <typename ReductionOp, typename FlagT>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T
  HeadSegmentedReduce(T input, FlagT head_flag, ReductionOp reduction_op)
  {
    return warp_reduce_t{}.SegmentedReduce(input, head_flag, reduction_op, head_segmented_t{});
  }

  //! @rst
  //! Computes a segmented reduction in the calling warp where segments are defined by tail-flags. The first lane of
  //! each segment receives its result. The last logical lane ends the last segment.
  //!
  //! Supports non-commutative reduction operators
  //!
  //! For floating-point types, ``cuda::minimum`` and ``cuda::maximum`` ignore NaN inputs. If all inputs of a segment
  //! are NaN, the result of that segment is NaN.
  //!
  //! .. versionadded:: 2.2.0
  //!    First appears in CUDA Toolkit 12.3.
  //!
  //! Snippet
  //! +++++++
  //!
  //! The code snippet below illustrates a tail-segmented warp max reduction within a block of 32 threads (one warp).
  //!
  //! .. code-block:: c++
  //!
  //!    #include <cub/warp/warp_reduce.cuh>
  //!
  //!    __global__ void ExampleKernel(...)
  //!    {
  //!        // Specialize WarpReduce for type int
  //!        using WarpReduce = cub::WarpReduce<int>;
  //!
  //!        // Allocate WarpReduce shared memory for one warp
  //!        __shared__ typename WarpReduce::TempStorage temp_storage;
  //!
  //!        // Obtain one input item and flag per thread
  //!        int thread_data = ...
  //!        int tail_flag = ...
  //!
  //!        // Return each segment result to its first lane
  //!        int aggregate = WarpReduce(temp_storage).TailSegmentedReduce(
  //!            thread_data, tail_flag, cuda::maximum<>{});
  //!    }
  //!
  //! Suppose the set of input ``thread_data`` and ``tail_flag`` across the block of threads is ``{0, 1, 2, 3, ...,
  //! 31}`` and is ``{0, 0, 0, 1, 0, 0, 0, 1, ..., 0, 0, 0, 1}``, respectively. The corresponding output ``aggregate``
  //! in threads 0, 4, 8, etc. will be ``3``, ``7``, ``11``, etc. (and is undefined in other threads).
  //! @endrst
  //!
  //! @tparam ReductionOp
  //!   **[inferred]** Binary reduction operator type having member `T operator()(const T &a, const T &b)`
  //!
  //! @tparam FlagT
  //!   Segment tail flag type
  //!
  //! @param[in] input
  //!   Calling thread's input
  //!
  //! @param[in] tail_flag
  //!   This lane ends a segment if the flag is nonzero after conversion to ``int``.
  //!
  //! @param[in] reduction_op
  //!   Reduction operator
  template <typename ReductionOp, typename FlagT>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T
  TailSegmentedReduce(T input, FlagT tail_flag, ReductionOp reduction_op)
  {
    return warp_reduce_t{}.SegmentedReduce(input, tail_flag, reduction_op, tail_segmented_t{});
  }

  //! @}
};

CUB_NAMESPACE_END
