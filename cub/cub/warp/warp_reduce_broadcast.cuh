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
//! The ``WarpReduceBroadcast`` class provides :ref:`collective <collective-primitives>` methods for computing a
//! parallel reduction of items partitioned across a warp. In contrast to `WarpReduce`, it returns the
//! result in every participating lane.
//!
//! The functionality requires a commutative operator. See
//! `https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/functional/operator_properties.html#commutativity`
//! for details on commutative operators. For a custom operator, specializing ``cuda::is_commutative_v<Op, T>``
//!
//! Constraints
//! +++++++++++
//!
//! - The number of participating threads in the warp must be a power of two in the range [1, 32].
//! - The operator must be commutative.
//!
//! Example
//! +++++++
//!
//! Each group of eight lanes sums its thread indices. Every lane in each group receives 28, 92, 156, or 220, respectively.
//!
//! .. literalinclude:: ../../../cub/test/warp/catch2_test_warp_reduce_broadcast.cu
//!    :language: c++
//!    :start-after: example-begin warp-reduce-broadcast
//!    :end-before: example-end warp-reduce-broadcast
//!
//! Performance Considerations
//! ++++++++++++++++++++++++++
//!
//! @endrst
template <typename T, int LogicalWarpThreads = detail::warp_threads>
class WarpReduceBroadcast
{
  using backend = detail::WarpReduceShfl<T, LogicalWarpThreads, true>;

public:
  static_assert(LogicalWarpThreads >= 1 && LogicalWarpThreads <= detail::warp_threads
                  && cuda::is_power_of_two(LogicalWarpThreads),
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
  //! Each lane first computes the sum of its own items. The logical warp then computes the
  //! sum of the per-lane results.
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
  //! Each lane first computes the minimum of its own items. The logical warp then computes the
  //! minimum of the per-lane results.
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
  //! Each lane first computes the maximum of its own items. The logical warp then computes the
  //! maximum of the per-lane results.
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
  //! Combine one value from each lane of the logical warp with ``reduction_op``.
  //! The operator must be associative. For a non-commutative operator, the warp combines
  //! the per-lane values in increasing lane order.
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
    static_assert(::cuda::is_commutative_v<ReductionOp, T>, "ReductionOp must be commutative for WarpReduceBroadcast");
    NullType temp_storage;
    return backend{temp_storage}.template Reduce<true>(input, LogicalWarpThreads, reduction_op);
  }

  //! @rst
  //! Each lane first combines its items with ``reduction_op``. The logical warp then combines the
  //! per-lane results with the same operator.
  //! The operator must be associative. For a non-commutative operator, the warp combines
  //! the per-lane values in increasing lane order.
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
