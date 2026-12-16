// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! Warp reduction with the result in every participating lane.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/type_traits.cuh>
#include <cub/detail/uninitialized.cuh>
#include <cub/thread/thread_reduce.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>
#include <cub/warp/specializations/warp_reduce_shfl.cuh>

#include <cuda/__functional/maximum.h>
#include <cuda/__functional/minimum.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__functional/operations.h>

CUB_NAMESPACE_BEGIN

//! @rst
//!
//! ``WarpReduceBroadcast`` provides :ref:`collective <collective-primitives>` methods that reduce the items
//! in each logical warp and return its result to every lane in that warp. Each lane contributes one value
//! or a fixed-size range of values.
//!
//! Constraints
//! +++++++++++
//!
//! - Each hardware warp is partitioned into groups of ``LogicalWarpThreads`` consecutive lanes.
//!   The group size must be a power of two from 1 through 32. All lanes in a group must call the collective.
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
//! Example
//! +++++++
//!
//! Launch this kernel with one block of 32 threads. Each group of eight lanes sums its thread indices.
//! Lanes 0 through 7 each write 28. The next three groups write 92, 156, and 220, respectively.
//!
//! .. literalinclude:: ../../../cub/test/warp/catch2_test_warp_reduce_broadcast_api.cu
//!    :language: c++
//!    :start-after: example-begin warp-reduce-broadcast
//!    :end-before: example-end warp-reduce-broadcast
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
//! @endrst
//!
//! @tparam T
//!   The value type of the reduction.
//! @tparam LogicalWarpThreads
//!   The number of lanes in each logical warp. The default is 32.
template <typename T, int LogicalWarpThreads = detail::warp_threads>
class WarpReduceBroadcast
{
  using backend = detail::WarpReduceShfl<T, LogicalWarpThreads, true>;

public:
  static_assert(LogicalWarpThreads >= 1 && LogicalWarpThreads <= detail::warp_threads
                  && ::cuda::is_power_of_two(LogicalWarpThreads),
                "LogicalWarpThreads must be a power of two in the range [1, 32]");

  using TempStorage = Uninitialized<NullType>;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE WarpReduceBroadcast(TempStorage&) {}

  //! @rst
  //! Compute the sum of the values contributed by all lanes in the logical warp.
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
  //! Compute the sum of the values contributed by all lanes in the logical warp.
  //! @endrst
  //!
  //! @tparam InputRangeType
  //!   A random-access range with a nonzero size known at compile time.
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

  //! @rst
  //! Compute the minimum of the values contributed by all lanes in the logical warp.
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
  //! Compute the minimum of the values contributed by all lanes in the logical warp.
  //! For floating-point inputs, the operation ignores NaNs if any input is a number.
  //! If all inputs are NaNs, the result is NaN.
  //! @endrst
  //!
  //! @tparam InputRangeType
  //!   A random-access range with a nonzero size known at compile time.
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

  //! @rst
  //! Compute the maximum of the values contributed by all lanes in the logical warp.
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
  //! Compute the maximum of the values contributed by all lanes in the logical warp.
  //! For floating-point inputs, the operation ignores NaNs if any input is a number.
  //! If all inputs are NaNs, the result is NaN.
  //! @endrst
  //!
  //! @tparam InputRangeType
  //!   A random-access range with a nonzero size known at compile time.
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

  //! @rst
  //! Compute the reduction of the values contributed by all lanes in the logical warp.
  //! @endrst
  //!
  //! @tparam ReductionOp
  //!   The type of the binary reduction operator.
  //! @param[in] input
  //!   The value contributed by the calling lane.
  //! @param[in] reduction_op
  //!   The binary operator that combines two values.
  //! @return
  //!   The aggregate for the logical warp, in every participating lane.
  template <typename ReductionOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Reduce(T input, ReductionOp reduction_op)
  {
    NullType temp_storage;
    return backend{temp_storage}.template Reduce<true>(input, LogicalWarpThreads, reduction_op);
  }

  //! @rst
  //! Compute the reduction of the values contributed by all lanes in the logical warp.
  //! @endrst
  //!
  //! @tparam InputRangeType
  //!   A random-access range with a nonzero size known at compile time.
  //! @tparam ReductionOp
  //!   The type of the binary reduction operator.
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
};

CUB_NAMESPACE_END
