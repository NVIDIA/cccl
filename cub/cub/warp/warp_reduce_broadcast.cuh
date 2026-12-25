// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! @rst
//! The ``cub::WarpReduceBroadcast`` class provides :ref:`collective <collective-primitives>` methods for computing
//! a parallel reduction and returning the result to every lane in a logical warp.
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

#include <cuda/__cmath/pow2.h>
#include <cuda/__functional/maximum.h>
#include <cuda/__functional/minimum.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__type_traits/integral_constant.h>

CUB_NAMESPACE_BEGIN

//! @rst
//! The ``WarpReduceBroadcast`` class provides :ref:`collective <collective-primitives>` methods for computing
//! a parallel reduction and returning the result to every lane in a logical warp.
//!
//! .. versionadded:: 3.7.0
//!
//! Overview
//! ++++++++
//!
//! - A reduction uses a binary operator to combine the input items into a single aggregate.
//! - ``LogicalWarpThreads`` partitions each hardware warp into independent groups of consecutive lanes.
//!   The logical warp size must be a power of two from 1 through 32.
//! - All lanes in a logical warp must call the collective. Each lane contributes one item or a fixed-size
//!   range of items. For a range, each lane first reduces its own items.
//! - For floating-point types, ``Min`` and ``Max`` ignore NaN inputs. If all inputs are NaN, the result is NaN.
//! - The reduction operator must be pseudo-associative. For non-commutative operators, the reduction preserves lane
//!   order and the order of items within each lane.
//!
//! Reduction Order and Determinism
//! +++++++++++++++++++++++++++++++
//!
//! For the same inputs and operator, every lane gets the same result on each run.
//!
//! The reduction can group operands differently from a sequential reduction. This can change the rounding of
//! floating-point sums. Results can also differ across GPU architectures or CCCL versions.
//!
//! Performance Considerations
//! ++++++++++++++++++++++++++
//!
//! See *Performance Considerations* in :cpp:class:`cub::WarpReduce` for the supported hardware reductions
//! and warp votes. These instructions already return the result to every participating lane.
//!
//! The performance of ``WarpReduceBroadcast`` differs from ``WarpReduce`` in the following ways:
//!
//! - **Commutative Operator**: The XOR shuffle path exchanges partial results between pairs of lanes. After
//!   ``log2(LogicalWarpThreads)`` steps, every lane has the result. It can be slightly slower than ``WarpReduce``.
//!   To enable this path for a custom commutative operator, specialize the trait as described in
//!   :ref:`libcudacxx-extended-api-functional-operator-properties`.
//! - **Non-Commutative Operator**: The reduction uses the same steps as ``WarpReduce``. An additional broadcast
//!   sends the result from lane 0 to the other lanes in the logical warp.
//!
//! Simple Example
//! ++++++++++++++
//!
//! @warpcollective{WarpReduceBroadcast}
//!
//! Launch this kernel with one block of 32 threads. Each group of eight lanes sums its thread indices.
//!
//! .. literalinclude:: ../../../cub/test/warp/catch2_test_warp_reduce_broadcast_api.cu
//!    :language: c++
//!    :start-after: example-begin warp-reduce-broadcast
//!    :end-before: example-end warp-reduce-broadcast
//!
//! Lanes 0 through 7 each write ``28``. The next three groups write ``92``, ``156``, and ``220``, respectively.
//!
//! @endrst
//!
//! @tparam T
//!   The input and output element type of the reduction.
//!
//! @tparam LogicalWarpThreads
//!   **[optional]** The number of lanes per logical warp. The default is 32.
//!
//! @tparam SyncPhysicalWarp
//!   **[optional]** If @c true, all lanes in the physical warp that have not exited must call the same warp collective.
//!   Each logical warp still reduces only its own inputs.
template <typename T, int LogicalWarpThreads = detail::warp_threads, bool SyncPhysicalWarp = false>
class WarpReduceBroadcast
{
  using warp_reduce_t _CCCL_NODEBUG     = detail::WarpReduceShfl<T, LogicalWarpThreads, true, SyncPhysicalWarp>;
  using all_lanes_valid_t _CCCL_NODEBUG = ::cuda::std::true_type;

public:
  static_assert(LogicalWarpThreads >= 1 && LogicalWarpThreads <= detail::warp_threads
                  && ::cuda::is_power_of_two(LogicalWarpThreads),
                "LogicalWarpThreads must be a power of two in the range [1, 32]");

  /// Storage type accepted by the constructor. The implementation does not access this storage.
  /// Consecutive WarpReduceBroadcast calls can reuse it without a barrier.
  using TempStorage = Uninitialized<NullType>;

  //! @name Collective constructors
  //! @{

  //! @rst
  //! Constructs the warp reduction object. The constructor accepts temporary storage for compatibility.
  //! @endrst
  _CCCL_DEVICE_API _CCCL_FORCEINLINE WarpReduceBroadcast(TempStorage&) {}

  //! @}
  //! @name Summation reductions
  //! @{

  //! @rst
  //! Computes a warp-wide sum. The result is valid in every lane of the logical warp.
  //! @endrst
  //!
  //! @param[in] input
  //!   The value contributed by the calling lane.
  //! @return
  //!   The sum for the logical warp, in every participating lane.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Sum(T input)
  {
    return Reduce(input, ::cuda::std::plus<>{});
  }

  //! @rst
  //! Computes a warp-wide sum. Each lane contributes a fixed-size range of items.
  //! @endrst
  //!
  //! @tparam InputRangeType
  //!   **[inferred]** A random-access range with a nonzero size known at compile time.
  //! @param[in] input
  //!   The items contributed by the calling lane.
  //! @return
  //!   The sum for the logical warp, in every participating lane.
  _CCCL_TEMPLATE(typename InputRangeType)
  _CCCL_REQUIRES(detail::is_fixed_size_random_access_range_v<InputRangeType>)
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Sum(const InputRangeType& input)
  {
    return Reduce(input, ::cuda::std::plus<>{});
  }

  //! @}
  //! @name Minimum reductions
  //! @{

  //! @rst
  //! Computes a warp-wide minimum. The result is valid in every lane of the logical warp.
  //! For floating-point inputs, the operation ignores NaNs if any input is a number.
  //! If all inputs are NaNs, the result is NaN.
  //! @endrst
  //!
  //! @param[in] input
  //!   The value contributed by the calling lane.
  //! @return
  //!   The minimum for the logical warp, in every participating lane.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Min(T input)
  {
    return Reduce(input, ::cuda::minimum<>{});
  }

  //! @rst
  //! Computes a warp-wide minimum. Each lane contributes a fixed-size range of items.
  //! For floating-point inputs, the operation ignores NaNs if any input is a number.
  //! If all inputs are NaNs, the result is NaN.
  //! @endrst
  //!
  //! @tparam InputRangeType
  //!   **[inferred]** A random-access range with a nonzero size known at compile time.
  //! @param[in] input
  //!   The items contributed by the calling lane.
  //! @return
  //!   The minimum for the logical warp, in every participating lane.
  _CCCL_TEMPLATE(typename InputRangeType)
  _CCCL_REQUIRES(detail::is_fixed_size_random_access_range_v<InputRangeType>)
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Min(const InputRangeType& input)
  {
    return Reduce(input, ::cuda::minimum<>{});
  }

  //! @}
  //! @name Maximum reductions
  //! @{

  //! @rst
  //! Computes a warp-wide maximum. The result is valid in every lane of the logical warp.
  //! For floating-point inputs, the operation ignores NaNs if any input is a number.
  //! If all inputs are NaNs, the result is NaN.
  //! @endrst
  //!
  //! @param[in] input
  //!   The value contributed by the calling lane.
  //! @return
  //!   The maximum for the logical warp, in every participating lane.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Max(T input)
  {
    return Reduce(input, ::cuda::maximum<>{});
  }

  //! @rst
  //! Computes a warp-wide maximum. Each lane contributes a fixed-size range of items.
  //! For floating-point inputs, the operation ignores NaNs if any input is a number.
  //! If all inputs are NaNs, the result is NaN.
  //! @endrst
  //!
  //! @tparam InputRangeType
  //!   **[inferred]** A random-access range with a nonzero size known at compile time.
  //! @param[in] input
  //!   The items contributed by the calling lane.
  //! @return
  //!   The maximum for the logical warp, in every participating lane.
  _CCCL_TEMPLATE(typename InputRangeType)
  _CCCL_REQUIRES(detail::is_fixed_size_random_access_range_v<InputRangeType>)
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Max(const InputRangeType& input)
  {
    return Reduce(input, ::cuda::maximum<>{});
  }

  //! @}
  //! @name Generic reductions
  //! @{

  //! @rst
  //! Computes a warp-wide reduction with the specified binary operator.
  //! The result is valid in every lane of the logical warp.
  //! @endrst
  //!
  //! @tparam ReductionOp
  //!   **[inferred]** The type of the binary reduction operator.
  //! @param[in] input
  //!   The value contributed by the calling lane.
  //! @param[in] reduction_op
  //!   The binary operator that combines two values.
  //! @return
  //!   The aggregate for the logical warp, in every participating lane.
  template <typename ReductionOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Reduce(T input, ReductionOp reduction_op)
  {
    return warp_reduce_t{}.Reduce(input, LogicalWarpThreads, reduction_op, all_lanes_valid_t{});
  }

  //! @rst
  //! Computes a warp-wide reduction with the specified binary operator.
  //! Each lane contributes a fixed-size range of items.
  //! @endrst
  //!
  //! @tparam InputRangeType
  //!   **[inferred]** A random-access range with a nonzero size known at compile time.
  //! @tparam ReductionOp
  //!   **[inferred]** The type of the binary reduction operator.
  //! @param[in] input
  //!   The items contributed by the calling lane.
  //! @param[in] reduction_op
  //!   The binary operator that combines two values.
  //! @return
  //!   The aggregate for the logical warp, in every participating lane.
  _CCCL_TEMPLATE(typename InputRangeType, typename ReductionOp)
  _CCCL_REQUIRES(detail::is_fixed_size_random_access_range_v<InputRangeType>)
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Reduce(const InputRangeType& input, ReductionOp reduction_op)
  {
    const T thread_aggregate = _CUB::ThreadReduce(input, reduction_op);
    return Reduce(thread_aggregate, reduction_op);
  }

  //! @}
};

CUB_NAMESPACE_END
