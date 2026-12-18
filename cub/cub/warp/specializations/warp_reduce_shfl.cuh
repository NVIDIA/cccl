// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3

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
#include <cub/detail/integer_utility.cuh>
#include <cub/detail/key_value_pair.cuh>
#include <cub/detail/ptx_intrinsics.cuh>
#include <cub/detail/warp_mask.cuh>
#include <cub/thread/thread_operators.cuh>
#include <cub/util_namespace.cuh>
#include <cub/util_type.cuh>
#include <cub/warp/specializations/warp_reduce_shfl_ptx.cuh>
#include <cub/warp/specializations/warp_redux.cuh>
#include <cub/warp/warp_utils.cuh>

#include <cuda/__cmath/ilog.h>
#include <cuda/__cmath/pow2.h>
#include <cuda/__functional/operator_properties.h>
#include <cuda/__ptx/instructions/get_sreg.h>
#include <cuda/__type_traits/is_floating_point.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/__utility/static_for.h>
#include <cuda/__warp/warp_shuffle.h>
#include <cuda/std/__bit/countr.h>
#include <cuda/std/__cccl/cuda_capabilities.h>
#include <cuda/std/__floating_point/comparable_int.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_extended_arithmetic.h>
#include <cuda/std/__type_traits/is_integer.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/__type_traits/is_void.h>
#include <cuda/std/__type_traits/make_nbit_int.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN
namespace detail
{
template <typename ReductionOp, typename T>
inline constexpr bool is_warp_vote_any_op =
  ::cuda::std::is_same_v<T, bool> && ::cuda::__is_cuda_std_logical_or_v<ReductionOp, T>;

template <typename ReductionOp, typename T>
inline constexpr bool is_warp_vote_all_op =
  ::cuda::std::is_same_v<T, bool> && ::cuda::__is_cuda_std_logical_and_v<ReductionOp, T>;

template <typename T>
inline constexpr bool is_16bit_integer_v = ::cuda::std::__cccl_is_integer_v<T> && sizeof(T) == 2;

template <typename T>
inline constexpr bool has_16bit_member_v = is_16bit_integer_v<T>;

template <typename K, typename V>
inline constexpr bool has_16bit_member_v<KeyValuePair<K, V>> = is_16bit_integer_v<K> || is_16bit_integer_v<V>;

// The value that a lane without a valid item contributes to a reduction, which must not change the result.
// cuda::minimum and cuda::maximum ignore NaN for floating-point types, so only NaN leaves a reduction of nothing but
// NaN items at NaN. cuda::identity_element returns an infinity for them, which would replace that result.
template <typename ReductionOp, typename T>
[[nodiscard]] _CCCL_API constexpr T warp_reduce_identity() noexcept
{
  if constexpr (::cuda::is_floating_point_v<T> && ::cuda::std::numeric_limits<T>::has_quiet_NaN
                && is_cuda_minimum_maximum_v<ReductionOp, T>)
  {
    return ::cuda::std::numeric_limits<T>::quiet_NaN();
  }
  else
  {
    return ::cuda::identity_element<ReductionOp, T>();
  }
}

// Whether Op is an operator like cuda::std::plus<U> or cuda::minimum<U> for a type U other than T. Such an operator
// converts its arguments to U, which can change the value of an item and of the identity of T.
template <typename Op, typename T>
inline constexpr bool is_operator_of_other_type_v = false;

template <template <typename> class Op, typename U, typename T>
inline constexpr bool is_operator_of_other_type_v<Op<U>, T> =
  !::cuda::std::is_void_v<U> && !::cuda::std::is_same_v<U, T>;

// Whether the lanes without a valid item can contribute warp_reduce_identity to a reduction
template <typename ReductionOp, typename T>
[[nodiscard]] _CCCL_API constexpr bool warp_reduce_has_identity() noexcept
{
  if constexpr (is_operator_of_other_type_v<ReductionOp, T>)
  {
    // Reducing a valid item with the identity must not convert either of them
    return false;
  }
  else if constexpr (is_cuda_minimum_maximum_v<ReductionOp, T> && ::cuda::is_floating_point_v<T>)
  {
    // cuda::identity_element is wrong for types without infinity (NVIDIA/cccl#13341), but NaN is an identity as well
    return ::cuda::std::numeric_limits<T>::has_quiet_NaN || ::cuda::std::numeric_limits<T>::has_infinity;
  }
  else
  {
    return ::cuda::has_identity_element_v<ReductionOp, T>;
  }
}

// Which lanes of a logical warp take part in a reduction
enum class warp_reduce_lanes
{
  // All lanes execute the reduction and contribute a valid item.
  all_valid,
  // All lanes execute the reduction, but only the first valid_items lanes contribute a valid item.
  all_active,
  // Only the first valid_items lanes contribute a valid item, and the other lanes may not exist. This is the case for
  // the last warp of a thread block whose size is not a multiple of the warp size. For example, BlockReduce with 100
  // threads reduces 4 warps of 32 lanes, but only 4 threads execute in the last warp.
  some_active,
};

template <warp_reduce_lanes Lanes>
using warp_reduce_lanes_t = ::cuda::std::integral_constant<warp_reduce_lanes, Lanes>;

// WarpReduceShfl provides SHFL-based reduction of items partitioned across a warp
template <typename T, int LogicalWarpThreads>
struct WarpReduceShfl
{
  static_assert(LogicalWarpThreads >= 1 && LogicalWarpThreads <= warp_threads,
                "LogicalWarpThreads must be in the range [1, 32]");

  static constexpr bool is_power_of_two = ::cuda::is_power_of_two(LogicalWarpThreads);
  // Non-power-of-two groups occupy the first LogicalWarpThreads physical lanes. Use the explicit last-lane clamp
  // rather than the shuffle segmentation mask to bound their peers.
  static constexpr int shuffle_threads = is_power_of_two ? LogicalWarpThreads : warp_threads;

  /// Whether the logical warp size and the PTX warp size coincide
  static constexpr bool is_full_warp = (LogicalWarpThreads == warp_threads);

  /// The number of warp reduction steps
  static constexpr int steps = ::cuda::ceil_ilog2(LogicalWarpThreads);

  /// Lane index in logical warp
  int lane_id = _CUB::detail::logical_lane_id<LogicalWarpThreads>();

  /// Logical warp index in 32-thread physical warp
  int warp_id = _CUB::detail::logical_warp_id<LogicalWarpThreads>();

  /// 32-thread physical warp member mask of logical warp
  ::cuda::std::uint32_t member_mask = _CUB::WarpMask<LogicalWarpThreads>(warp_id);

  /**
   * @brief Reduction (specialized for swizzled ReduceByKeyOp<::cuda::std::plus<>> across
   *        KeyValuePair<KeyT, ValueT> types)
   *
   * @param[in] input
   *   Calling thread's input item
   *
   * @param[in] reduction_op
   *   Binary reduction operator
   *
   * @param[in] last_lane
   *   Index of last lane in segment
   *
   * @param[in] offset
   *   Up-offset to pull from
   */
  template <typename ValueT, typename KeyT>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE KeyValuePair<KeyT, ValueT> ReduceStep(
    const KeyValuePair<KeyT, ValueT> input,
    const SwizzleScanOp<ReduceByKeyOp<::cuda::std::plus<>>> /*reduction_op*/,
    const int last_lane,
    const int offset)
  {
    KeyValuePair<KeyT, ValueT> output;

    KeyT other_key = _CUB::ShuffleDown<shuffle_threads>(input.key, offset, last_lane, member_mask);

    output.key   = input.key;
    output.value = ReduceStep(input.value, ::cuda::std::plus<>{}, last_lane, offset);

    if (input.key != other_key)
    {
      output.value = input.value;
    }

    return output;
  }

  /**
   * @brief Reduction (specialized for swizzled ReduceBySegmentOp<cuda::std::plus<>> across
   *        KeyValuePair<OffsetT, ValueT> types, and for ReduceBySegmentOp<cuda::std::plus<ValueT>> when the value
   *        can be reduced with a shuffle-add)
   *
   * @param[in] input
   *   Calling thread's input item.
   *
   * @param[in] reduction_op
   *   Binary reduction operator
   *
   * @param[in] last_lane
   *   Index of last lane in segment
   *
   * @param[in] offset
   *   Up-offset to pull from
   */
  template <typename ValueT,
            typename OffsetT,
            typename PlusT,
            ::cuda::std::enable_if_t<
              ::cuda::std::is_void_v<PlusT> || is_shfl_down_op_supported_v<::cuda::std::plus<PlusT>, ValueT>,
              int> = 0>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE KeyValuePair<OffsetT, ValueT> ReduceStep(
    const KeyValuePair<OffsetT, ValueT> input,
    const SwizzleScanOp<ReduceBySegmentOp<::cuda::std::plus<PlusT>>> /*reduction_op*/,
    const int last_lane,
    const int offset)
  {
    // The reduction supplies both output fields.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    KeyValuePair<OffsetT, ValueT> output;

    output.value = ReduceStep(input.value, ::cuda::std::plus<PlusT>{}, last_lane, offset);
    output.key   = ReduceStep(input.key, ::cuda::std::plus<>{}, last_lane, offset);

    if (input.key > 0)
    {
      output.value = input.value;
    }

    return output;
  }

  // A shuffle reduction for minimum/maximum is special. If a shuffle operation is out-of-range, it returns the input
  // value. This implies min(x, x) = x, or max(x, x) = x (the identity). Knowing that, we can avoid branches/predicates
  // that select when the operator should be applied.
  // This optimization cannot be applied to every type because a generic comparison could have side effects.
  template <typename Tp, typename ReductionOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE Tp
  ReduceStepMinMax(const Tp& input, ReductionOp& reduction_op, const int last_lane, const int offset)
  {
    // promote small integers
    if constexpr (::cuda::std::__cccl_is_integer_v<Tp> && sizeof(Tp) < sizeof(::cuda::std::uint32_t))
    {
      using promoted_t _CCCL_NODEBUG = ::cuda::std::__make_nbit_int_t<32, ::cuda::std::is_signed_v<Tp>>;
      const auto op                  = _CUB::detail::generalize_operator(reduction_op);
      const auto value               = static_cast<promoted_t>(input);
      const auto peer                = _CUB::ShuffleDown<shuffle_threads>(value, offset, last_lane, member_mask);
      return static_cast<Tp>(op(peer, value));
    }
    else
    {
      if constexpr (::cuda::std::is_same_v<Tp, double>)
      {
        _CCCL_DISPATCH_SLOW_FP64_TARGET(
          const auto op    = _CUB::detail::generalize_operator(reduction_op);
          const auto value = _CUB::detail::floating_point_min_max_conversion(input, op);
          const auto peer  = _CUB::ShuffleDown<shuffle_threads>(value, offset, last_lane, member_mask);
          return ::cuda::std::__fp_from_comparable_int<Tp>(op(peer, value));)
      }
      const auto peer = _CUB::ShuffleDown<shuffle_threads>(input, offset, last_lane, member_mask);
      return reduction_op(peer, input);
    }
  }

  // Single step of a warp reduction
  // last_lane: Index of last lane in segment
  // offset: Up-offset to pull from
  template <typename Tp, typename ReductionOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE Tp
  ReduceStep(const Tp input, ReductionOp reduction_op, const int last_lane, const int offset)
  {
    if constexpr (is_cuda_minimum_maximum_v<ReductionOp, Tp> && ::cuda::std::__is_extended_arithmetic_v<Tp>)
    {
      return ReduceStepMinMax(input, reduction_op, last_lane, offset);
    }
    else if constexpr (is_shfl_down_op_supported_v<ReductionOp, Tp>)
    {
      constexpr unsigned shfl_c_base = (warp_threads - shuffle_threads) << 8;
      const int shfl_c               = last_lane | shfl_c_base;
      return _CUB::detail::shfl_down_op(input, reduction_op, offset, shfl_c, member_mask);
    }
    else
    {
      Tp output = input;
      Tp tmp    = _CUB::ShuffleDown<shuffle_threads>(output, offset, last_lane, member_mask);
      // Perform reduction op if valid
      if (offset + lane_id <= last_lane)
      {
        output = reduction_op(input, tmp);
      }
      return output;
    }
  }

  struct shuffle_reduce_step
  {
    template <typename Step, typename ReductionOp>
    _CCCL_DEVICE_API _CCCL_FORCEINLINE void
    operator()(Step step, WarpReduceShfl& self, T& input, ReductionOp reduction_op, const int last_lane) const
    {
      input = self.ReduceStep(input, reduction_op, last_lane, 1 << step);
    }
  };

  // Unrolls the reduction steps
  template <typename ReductionOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void ShuffleReduce(T& input, ReductionOp reduction_op, const int last_lane)
  {
    // TODO(fbusato): Temporary workaround for the Thrust scan-by-key regression. Remove once the Thrust fix lands in
    // CCCL 4.0 (see thrust/thrust/system/cuda/detail/scan_by_key.h)
    if constexpr (has_16bit_member_v<T>)
    {
      // A stateless functor avoids extra packing for 16-bit scan-by-key accumulators.
      // See https://github.com/NVIDIA/cccl/pull/12736.
      ::cuda::static_for<steps>(shuffle_reduce_step{}, *this, input, reduction_op, last_lane);
    }
    else
    {
      // capture clause prevents regressions
      ::cuda::static_for<steps>([&, value = input, reduction_op](const int step) mutable {
        value = ReduceStep(value, reduction_op, last_lane, 1u << step);
        input = value;
      });
    }
  }

  // Unrolls the reduction steps when all lanes are valid: no range check, only lane 0 holds the result
  template <typename ReductionOp>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void FullShuffleReduce(T& input, ReductionOp reduction_op)
  {
    ::cuda::static_for<steps>([&](const int step) {
      const T tmp = ::cuda::device::warp_shuffle_down<LogicalWarpThreads>(input, 1u << step, member_mask).data;
      input       = reduction_op(input, tmp);
    });
  }

  // Lanes: Which lanes of the logical warp execute the reduction and contribute a valid item
  template <warp_reduce_lanes Lanes, typename ReductionOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T Reduce(
    const T input,
    [[maybe_unused]] const int valid_items,
    [[maybe_unused]] ReductionOp reduction_op,
    warp_reduce_lanes_t<Lanes>)
  {
    [[maybe_unused]] constexpr bool AllLanesValid  = Lanes == warp_reduce_lanes::all_valid;
    [[maybe_unused]] constexpr bool AllLanesActive = Lanes != warp_reduce_lanes::some_active;

    if constexpr (LogicalWarpThreads == 1)
    {
      return input;
    }
    else
    {
      [[maybe_unused]] const int last_lane = AllLanesValid ? LogicalWarpThreads - 1 : valid_items - 1;
      if constexpr (is_warp_vote_any_op<ReductionOp, T>)
      {
        return ::__any_sync(member_mask, input && (AllLanesValid || lane_id <= last_lane));
      }
      else if constexpr (is_warp_vote_all_op<ReductionOp, T>)
      {
        return ::__all_sync(member_mask, input || (!AllLanesValid && lane_id > last_lane));
      }
      else
      {
        constexpr bool has_identity = _CUB::detail::warp_reduce_has_identity<ReductionOp, T>();
        constexpr bool use_redux =
          is_full_warp && (AllLanesValid || has_identity) && is_warp_redux_op_supported<ReductionOp, T>;
        // All logical lanes being valid does not fill the shuffle width for a non-power-of-two group. Lanes without a
        // valid item can reduce the identity instead, but only if they are active.
        constexpr bool use_full_shuffle =
          is_power_of_two && ::cuda::is_trivially_copyable_v<T> && (AllLanesValid || (AllLanesActive && has_identity));

        T reduce_value = input;
        if constexpr (!AllLanesValid && (use_redux || use_full_shuffle))
        {
          reduce_value = lane_id <= last_lane ? input : _CUB::detail::warp_reduce_identity<ReductionOp, T>();
        }
        if constexpr (use_redux)
        {
          if (const auto output = _CUB::detail::warp_redux(reduce_value, member_mask, reduction_op))
          {
            return *output;
          }
        }
        if constexpr (use_full_shuffle)
        {
          FullShuffleReduce(reduce_value, reduction_op);
        }
        else
        {
          // Keep the last_lane clamp: invalid lanes may not exist in an incomplete physical warp.
          ShuffleReduce(reduce_value, reduction_op, last_lane);
        }
        return reduce_value;
      }
    }
  }

  // If AllLanesValid is true, every lane in the logical warp contributes its input.
  // Otherwise, only the first valid_items lanes contribute their inputs, and the other lanes may not exist.
  template <bool AllLanesValid, typename ReductionOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T
  Reduce(const T input, const int valid_items, ReductionOp reduction_op, ::cuda::std::bool_constant<AllLanesValid>)
  {
    constexpr auto lanes = AllLanesValid ? warp_reduce_lanes::all_valid : warp_reduce_lanes::some_active;
    return Reduce(input, valid_items, reduction_op, warp_reduce_lanes_t<lanes>{});
  }

  // HeadSegmented: Whether flags indicate a segment-head or a segment-tail
  // flag:          Whether or not the current lane is a segment head/tail
  template <bool HeadSegmented, typename FlagT, typename ReductionOp>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T SegmentedReduce(
    const T input,
    [[maybe_unused]] const FlagT flag,
    [[maybe_unused]] ReductionOp reduction_op,
    ::cuda::std::bool_constant<HeadSegmented>)
  {
    if constexpr (LogicalWarpThreads == 1)
    {
      return input;
    }
    else
    {
      // Get the start flags for each thread in the warp.
      unsigned warp_flags = ::__ballot_sync(member_mask, flag);
      // Convert to tail-segmented
      warp_flags >>= HeadSegmented;
      // Mask out the bits below the current thread
      const auto lane_mask = ::cuda::ptx::get_sreg_lanemask_ge();
      warp_flags &= lane_mask;

      // Mask of physical lanes outside the logical warp and convert to logical lanemask
      if constexpr (!is_full_warp)
      {
        warp_flags = (warp_flags & member_mask) >> (warp_id * LogicalWarpThreads);
      }
      // Mask in the last lane of logical warp
      warp_flags |= 1u << (LogicalWarpThreads - 1);
      if constexpr (is_full_warp && (is_warp_vote_any_op<ReductionOp, T> || is_warp_vote_all_op<ReductionOp, T>) )
      {
        // The lowest set bit in warp_flags marks the tail of this lane's segment
        // XOR sets all bits through that tail. lane_mask removes the bits below this lane
        const auto segment_mask = (warp_flags ^ (warp_flags - 1u)) & lane_mask;
        const auto value_mask   = ::__ballot_sync(0xFFFFFFFF, input);

        if constexpr (is_warp_vote_any_op<ReductionOp, T>)
        {
          return (value_mask & segment_mask) != 0;
        }
        else
        {
          return (value_mask & segment_mask) == segment_mask;
        }
      }
      else
      {
        // Find the next set flag
        const int last_lane = ::cuda::std::countr_zero(warp_flags);
        T output            = input;
        ShuffleReduce(output, reduction_op, last_lane);
        return output;
      }
    }
  }
};
} // namespace detail
CUB_NAMESPACE_END
