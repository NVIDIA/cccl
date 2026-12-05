// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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

#include <cub/agent/agent_reduce.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/detail/key_value_pair.cuh>
#include <cub/device/dispatch/tuning/common.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/thread/thread_operators.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_device.cuh>
#include <cub/util_macro.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__device/compute_capability.h>
#include <cuda/__execution/determinism.h>
#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__optional/optional.h>
#include <cuda/std/__type_traits/void_t.h>

CUB_NAMESPACE_BEGIN

//! The tuning policy for a single pass (multi-tile or single-tile) of all reduction algorithms in @ref DeviceReduce.
struct ReducePassPolicy
{
  int threads_per_block; //!< Number of threads in a CUDA block
  int items_per_thread; //!< Number of items processed per thread
  int vec_size; //!< Number of items per vectorized load
  BlockReduceAlgorithm reduce_algorithm; //!< The @ref BlockReduceAlgorithm to use
  CacheLoadModifier load_modifier; //!< The @ref CacheLoadModifier used for loading items from global memory
  int oversubscription_factor = _CUB::detail::subscription_factor; //!< Multiple of the number of thread blocks that can
                                                                   //!< be resident on the device at the same time to
                                                                   //!< launch for the multi-tile pass

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const ReducePassPolicy& lhs, const ReducePassPolicy& rhs) noexcept
  {
    return lhs.threads_per_block == rhs.threads_per_block && lhs.items_per_thread == rhs.items_per_thread
        && lhs.vec_size == rhs.vec_size && lhs.reduce_algorithm == rhs.reduce_algorithm
        && lhs.load_modifier == rhs.load_modifier && lhs.oversubscription_factor == rhs.oversubscription_factor;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const ReducePassPolicy& lhs, const ReducePassPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const ReducePassPolicy& p)
  {
    return os
        << "ReducePassPolicy { .threads_per_block = " << p.threads_per_block
        << ", .items_per_thread = " << p.items_per_thread << ", .vec_size = " << p.vec_size
        << ", .reduce_algorithm = " << p.reduce_algorithm << ", .load_modifier = " << p.load_modifier
        << ", .oversubscription_factor = " << p.oversubscription_factor << " }";
  }
#endif // _CCCL_HOSTED()
};

//! The tuning policy for all algorithms in @ref DeviceReduce, except ``ReduceByKey``
struct ReducePolicy
{
  ReducePassPolicy multi_tile; //!< Policy used for the multi-tile (first) pass
  ReducePassPolicy single_tile; //!< Policy used for the single-tile pass. Used as second pass after the multi-tile pass
                                //!< in some cases, or when the problem size fits into a single tile.

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const ReducePolicy& lhs, const ReducePolicy& rhs) noexcept
  {
    return lhs.multi_tile == rhs.multi_tile && lhs.single_tile == rhs.single_tile;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const ReducePolicy& lhs, const ReducePolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const ReducePolicy& p)
  {
    return os << "ReducePolicy { .multi_tile = " << p.multi_tile << ", .single_tile = " << p.single_tile << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail
{
// The arg-extremum operators are distinct reduction algorithms and take distinct tunings, so they classify as their
// own operation kinds rather than op_kind_t::other.
template <typename PredicateT>
inline constexpr auto classify_op<arg_reduce_op<PredicateT>> = op_kind_t::arg_extremum;

template <typename CompareOpT, bool LastMax>
inline constexpr auto classify_op<arg_minmax_reduce_op<CompareOpT, LastMax>> = op_kind_t::argminmax;
} // namespace detail

namespace detail::reduce
{
#if _CCCL_HAS_CONCEPTS()
template <typename T>
concept reduce_policy_selector = policy_selector<T, ReducePolicy>;
#endif // _CCCL_HAS_CONCEPTS()

// TODO(bgruber): remove in CCCL 4.0 when we drop the dispatchers
template <typename PolicyT, typename = void>
struct ReducePolicyWrapper : PolicyT
{
  _CCCL_HOST_DEVICE_API ReducePolicyWrapper(PolicyT base)
      : PolicyT(base)
  {}
};

// TODO(bgruber): remove in CCCL 4.0 when we drop the dispatchers
template <typename StaticPolicyT>
struct ReducePolicyWrapper<
  StaticPolicyT,
  ::cuda::std::void_t<typename StaticPolicyT::ReducePolicy, typename StaticPolicyT::SingleTilePolicy>> : StaticPolicyT
{
  _CCCL_HOST_DEVICE_API ReducePolicyWrapper(StaticPolicyT base)
      : StaticPolicyT(base)
  {}

  CUB_DEFINE_SUB_POLICY_GETTER(Reduce)
  CUB_DEFINE_SUB_POLICY_GETTER(SingleTile)
  CUB_DEFINE_SUB_POLICY_GETTER(SegmentedReduce)
  CUB_DEFINE_SUB_POLICY_GETTER(ReduceNondeterministic)
};

// TODO(bgruber): remove in CCCL 4.0 when we drop the dispatchers
template <typename PolicyT>
_CCCL_HOST_DEVICE_API ReducePolicyWrapper<PolicyT> MakeReducePolicyWrapper(PolicyT policy)
{
  return ReducePolicyWrapper<PolicyT>{policy};
}

enum class offset_size
{
  _4,
  _8,
  unknown
};
enum class op_type
{
  plus,
  min_or_max,
  unknown
};
enum class accum_size
{
  _1,
  _2,
  _4,
  _8,
  _16,
  unknown
};
template <class AccumT>
_CCCL_HOST_DEVICE_API constexpr accum_size classify_accum_size()
{
  return sizeof(AccumT) == 1 ? accum_size::_1
       : sizeof(AccumT) == 2 ? accum_size::_2
       : sizeof(AccumT) == 4 ? accum_size::_4
       : sizeof(AccumT) == 8 ? accum_size::_8
       : sizeof(AccumT) == 16
         ? accum_size::_16
         : accum_size::unknown;
}
template <class OffsetT>
_CCCL_HOST_DEVICE_API constexpr offset_size classify_offset_size()
{
  return sizeof(OffsetT) == 4 ? offset_size::_4 : sizeof(OffsetT) == 8 ? offset_size::_8 : offset_size::unknown;
}

// Classifies the element type carried inside an arg-extremum accumulator, so that tunings can be keyed per input
// type even where the accumulator sizes coincide (KeyValuePair<int, T> shares 8 bytes across I8..F32 inputs and
// argminmax_accum_t shares 12/24 bytes across I8/I16 and I64/F64 inputs, respectively).
template <typename AccumT>
inline constexpr auto classify_accum_input = type_t::other;

template <typename KeyT, typename ValueT>
inline constexpr auto classify_accum_input<KeyValuePair<KeyT, ValueT>> = classify_type<ValueT>;

template <typename T, typename IndexT>
inline constexpr auto classify_accum_input<argminmax_accum_t<T, IndexT>> = classify_type<T>;

template <class AccumT,
          class OffsetT,
          op_kind_t OpTypeT      = classify_op<OffsetT>,
          offset_size OffsetSize = _CUB::detail::reduce::classify_offset_size<OffsetT>(),
          accum_size AccumSize   = _CUB::detail::reduce::classify_accum_size<AccumT>()>
struct sm100_tuning;

// sum

// Tunings for offset size 4/8 and accum size 1/2/4 all showed no significant improvement during verification

template <class T, class OffsetT>
struct sm100_tuning<T, OffsetT, op_kind_t::plus, offset_size::_4, accum_size::_8>
{
  // ipt_15.tpb_512.ipv_2 1.019887   1.0  1.017636  1.058036
  static constexpr int items              = 15;
  static constexpr int threads            = 512;
  static constexpr int items_per_vec_load = 2;
};

template <class T, class OffsetT>
struct sm100_tuning<T, OffsetT, op_kind_t::plus, offset_size::_8, accum_size::_8>
{
  // ipt_15.tpb_512.ipv_1 1.019414  1.000000  1.017218  1.057143
  static constexpr int items              = 15;
  static constexpr int threads            = 512;
  static constexpr int items_per_vec_load = 1;
};

template <class OffsetT>
struct sm100_tuning<float, OffsetT, op_kind_t::plus, offset_size::_4, accum_size::_4>
{
  // ipt_16.tpb_512.ipv_2 1.061295  1.000000  1.065478  1.167139
  static constexpr int items              = 16;
  static constexpr int threads            = 512;
  static constexpr int items_per_vec_load = 2;
};

template <class OffsetT>
struct sm100_tuning<double, OffsetT, op_kind_t::plus, offset_size::_4, accum_size::_8>
{
  // ipt_16.tpb_640.ipv_1 1.017834  1.000000  1.015835  1.057092
  static constexpr int items              = 16;
  static constexpr int threads            = 640;
  static constexpr int items_per_vec_load = 1;
};

struct sm100_tuning_values
{
  int items;
  int threads;
  int items_per_vec_load;
};

_CCCL_HOST_DEVICE_API constexpr auto
get_sm100_tuning(type_t accum_t, op_kind_t operation_t, int offset_size, int accum_size)
  -> ::cuda::std::optional<sm100_tuning_values>
{
  if (operation_t != op_kind_t::plus)
  {
    // for min or max, verification showed the benefits were too small (within noise)
    return {};
  }

  if (accum_t == type_t::float32 && offset_size == 4 && accum_size == 4)
  {
    return sm100_tuning_values{16, 512, 2};
  }
  if (accum_t == type_t::float64 && offset_size == 4 && accum_size == 8)
  {
    return sm100_tuning_values{16, 640, 1};
  }
  if (offset_size == 4 && accum_size == 8)
  {
    return sm100_tuning_values{15, 512, 2};
  }
  if (offset_size == 8 && accum_size == 8)
  {
    return sm100_tuning_values{15, 512, 1};
  }

  return {};
}

// tunings from cub/benchmarks/bench/reduce/arg_extrema.cu. These are raw measured values and must not be passed
// through scale_mem_bound.
_CCCL_HOST_DEVICE_API constexpr auto
get_argextremum_sm107_tuning(type_t accum_t, int offset_size, int accum_size, type_t input_t) noexcept
  -> ::cuda::std::optional<sm100_tuning_values>
{
  // the entries were measured for built-in input types only; custom payloads (input_t == other) fall through to the
  // default policy
  if (accum_t != type_t::other || offset_size != 4 || input_t == type_t::other)
  {
    return {};
  }

  if (accum_size == 8)
  {
    // ipt_16.tpb_256.ipv_2  2^28 mean 1.264 across int8/int16/int32/float, worst small-size cost -9%
    return sm100_tuning_values{16, 256, 1 << 2};
  }
  if (accum_size == 16)
  {
    // ipt_17.tpb_416.ipv_2  2^28: double 1.314, int64 ~1.29
    return sm100_tuning_values{17, 416, 1 << 2};
  }
  if (accum_size == 32)
  {
    // ipt_10.tpb_384.ipv_2  2^28: int128 1.345
    return sm100_tuning_values{10, 384, 1 << 2};
  }

  return {};
}

// tunings from cub/benchmarks/bench/reduce/arg_minmax.cu. These are raw measured values and must not be passed
// through scale_mem_bound. The benchmark launches with LOAD_DEFAULT and a vector load length of 1 << ipv.
_CCCL_HOST_DEVICE_API constexpr auto get_sm107_argminmax_tuning(int offset_size, type_t input_t)
  -> ::cuda::std::optional<sm100_tuning_values>
{
  if (offset_size != 4)
  {
    return {};
  }

  if (input_t == type_t::int8 || input_t == type_t::uint8)
  {
    // ipt_22.tpb_160.ipv_1  2^28: int8 1.417
    return sm100_tuning_values{22, 160, 2};
  }
  if (input_t == type_t::int16 || input_t == type_t::uint16)
  {
    // ipt_24.tpb_192.ipv_2  2^28: int16 1.655
    return sm100_tuning_values{24, 192, 4};
  }
  if (input_t == type_t::int32 || input_t == type_t::uint32 || input_t == type_t::float32)
  {
    // ipt_16.tpb_256.ipv_2  2^28: int32 1.735, float 1.805
    return sm100_tuning_values{16, 256, 4};
  }
  if (input_t == type_t::int64 || input_t == type_t::uint64)
  {
    // ipt_22.tpb_320.ipv_2  2^28: int64 1.929
    return sm100_tuning_values{22, 320, 4};
  }
  if (input_t == type_t::float64)
  {
    // ipt_20.tpb_512.ipv_1  2^28: double 1.903
    return sm100_tuning_values{20, 512, 2};
  }
  if (input_t == type_t::int128)
  {
    // ipt_11.tpb_192.ipv_2  2^28: int128 2.078
    return sm100_tuning_values{11, 192, 4};
  }

  return {};
}

// tunings from cub/benchmarks/bench/reduce/sum.cu
_CCCL_HOST_DEVICE_API constexpr auto get_sum_sm107_tuning(type_t accum_t, int offset_size) noexcept
  -> ::cuda::std::optional<sm100_tuning_values>
{
  if (accum_t == type_t::float64 && offset_size == 4)
  {
    // ipt_17.tpb_192.ipv_2  1.128568  1.062323  1.127248  1.197567
    return sm100_tuning_values{17, 192, 1 << 2};
  }
  if (accum_t == type_t::float64 && offset_size == 8)
  {
    // ipt_19.tpb_256.ipv_1  1.077322  1.048921  1.086155  1.172982
    return sm100_tuning_values{19, 256, 1 << 1};
  }
  if ((accum_t == type_t::int64 || accum_t == type_t::uint64) && offset_size == 4)
  {
    // ipt_24.tpb_448.ipv_1  1.106178  1.039921  1.108836  1.150000
    return sm100_tuning_values{24, 448, 1 << 1};
  }
  if ((accum_t == type_t::int64 || accum_t == type_t::uint64) && offset_size == 8)
  {
    // ipt_19.tpb_448.ipv_2  1.075765  1.028160  1.083034  1.142857
    return sm100_tuning_values{19, 448, 1 << 2};
  }
  // float32 and 4-byte-or-smaller integer accumulators: the best candidates traded a small gain at 2^28 for real
  // small-problem regressions during verification, so they are intentionally left untuned
  return {};
}

// tunings from cub/benchmarks/bench/reduce/min.cu; scaled through scale_mem_bound at the call site
_CCCL_HOST_DEVICE_API constexpr auto get_extremum_sm107_tuning(type_t accum_t, int accum_size) noexcept
  -> ::cuda::std::optional<sm100_tuning_values>
{
  // only int16/uint16 were covered by the tuning search; __half and __nv_bfloat16 are deliberately
  // excluded so they keep the default policy (verified unchanged)
  if (accum_size == 2 && (accum_t == type_t::int16 || accum_t == type_t::uint16))
  {
    // ipt_16.tpb_128.ipv_2  2^16 1.217  2^20 1.115  2^24 1.142  2^28 1.038
    return sm100_tuning_values{16, 128, 1 << 2};
  }
  // 4-byte accumulators: the best candidate traded a ~2% gain at 2^28 for 6-9% regressions at small
  // problem sizes, so they are intentionally left untuned
  if (accum_size == 8)
  {
    if (accum_t == type_t::float64)
    {
      // ipt_24.tpb_320.ipv_1  2^16 1.068  2^20 1.051  2^24 1.077  2^28 1.039
      return sm100_tuning_values{24, 320, 1 << 1};
    }
    // ipt_22.tpb_320.ipv_1  2^24 1.045  2^28 1.023
    return sm100_tuning_values{22, 320, 1 << 1};
  }
  if (accum_size == 16)
  {
    // ipt_24.tpb_288.ipv_2  2^20 1.049  2^24 1.058  2^28 1.021
    return sm100_tuning_values{24, 288, 1 << 2};
  }

  return {};
}

// TODO(bgruber): remove in CCCL 4.0 when we drop the reduce dispatchers
template <typename AccumT, typename OffsetT, typename ReductionOpT>
struct policy_hub
{
  struct Policy500 : detail::chained_policy<500, Policy500, Policy500>
  {
    static constexpr int threads_per_block  = 256;
    static constexpr int items_per_thread   = 20;
    static constexpr int items_per_vec_load = 4;

    // ReducePolicy (GTX Titan: 255.1 GB/s @ 48M 4B items; 228.7 GB/s @ 192M 1B items)
    using ReducePolicy =
      agent_reduce_policy<threads_per_block,
                          items_per_thread,
                          AccumT,
                          items_per_vec_load,
                          BLOCK_REDUCE_WARP_REDUCTIONS,
                          LOAD_LDG>;

    using SingleTilePolicy      = ReducePolicy;
    using SegmentedReducePolicy = ReducePolicy;

    using ReduceNondeterministicPolicy =
      agent_reduce_policy<ReducePolicy::BLOCK_THREADS,
                          ReducePolicy::ITEMS_PER_THREAD,
                          AccumT,
                          ReducePolicy::VECTOR_LOAD_LENGTH,
                          BLOCK_REDUCE_WARP_REDUCTIONS_NONDETERMINISTIC,
                          ReducePolicy::LOAD_MODIFIER,
                          NoScaling<ReducePolicy::BLOCK_THREADS, ReducePolicy::ITEMS_PER_THREAD>>;
  };

  struct Policy600 : detail::chained_policy<600, Policy600, Policy500>
  {
    static constexpr int threads_per_block  = 256;
    static constexpr int items_per_thread   = 16;
    static constexpr int items_per_vec_load = 4;

    // ReducePolicy (P100: 591 GB/s @ 64M 4B items; 583 GB/s @ 256M 1B items)
    using ReducePolicy =
      agent_reduce_policy<threads_per_block,
                          items_per_thread,
                          AccumT,
                          items_per_vec_load,
                          BLOCK_REDUCE_WARP_REDUCTIONS,
                          LOAD_LDG>;

    using SingleTilePolicy      = ReducePolicy;
    using SegmentedReducePolicy = ReducePolicy;

    using ReduceNondeterministicPolicy =
      agent_reduce_policy<ReducePolicy::BLOCK_THREADS,
                          ReducePolicy::ITEMS_PER_THREAD,
                          AccumT,
                          ReducePolicy::VECTOR_LOAD_LENGTH,
                          BLOCK_REDUCE_WARP_REDUCTIONS_NONDETERMINISTIC,
                          ReducePolicy::LOAD_MODIFIER,
                          NoScaling<ReducePolicy::BLOCK_THREADS, ReducePolicy::ITEMS_PER_THREAD>>;
  };

  struct Policy1000 : detail::chained_policy<1000, Policy1000, Policy600>
  {
    // Use values from tuning if a specialization exists, otherwise pick Policy600
    template <typename Tuning>
    static _CCCL_HOST_DEVICE auto select_agent_policy(int)
      -> agent_reduce_policy<Tuning::threads,
                             Tuning::items,
                             AccumT,
                             Tuning::items_per_vec_load,
                             BLOCK_REDUCE_WARP_REDUCTIONS,
                             LOAD_LDG>;
    // use Policy600 as DefaultPolicy
    template <typename Tuning>
    static _CCCL_HOST_DEVICE auto select_agent_policy(long) -> typename Policy600::ReducePolicy;

    using ReducePolicy =
      decltype(select_agent_policy<sm100_tuning<AccumT,
                                                OffsetT,
                                                classify_op<ReductionOpT>,
                                                _CUB::detail::reduce::classify_offset_size<OffsetT>(),
                                                _CUB::detail::reduce::classify_accum_size<AccumT>()>>(0));

    using SingleTilePolicy      = ReducePolicy;
    using SegmentedReducePolicy = ReducePolicy;

    using ReduceNondeterministicPolicy =
      agent_reduce_policy<ReducePolicy::BLOCK_THREADS,
                          ReducePolicy::ITEMS_PER_THREAD,
                          AccumT,
                          ReducePolicy::VECTOR_LOAD_LENGTH,
                          BLOCK_REDUCE_WARP_REDUCTIONS_NONDETERMINISTIC,
                          ReducePolicy::LOAD_MODIFIER,
                          NoScaling<ReducePolicy::BLOCK_THREADS, ReducePolicy::ITEMS_PER_THREAD>>;
  };

  using MaxPolicy = Policy1000;
};

using cuda::execution::determinism::__determinism_t;

// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct policy_selector
{
  type_t accum_t;
  op_kind_t operation_t;
  int offset_size;
  int accum_size;
  __determinism_t determinism = __determinism_t::__run_to_run;
  type_t input_t              = type_t::other; // element type inside arg-extremum accumulators

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto get_deterministic_tuning(::cuda::compute_capability cc) const
    -> ReducePolicy
  {
    if (cc >= ::cuda::compute_capability{10, 0} && cc < ::cuda::compute_capability{10, 7} && offset_size == 8)
    {
      // tunings from cub/benchmarks/bench/reduce/deterministic.cu. These are raw measured values and must not be
      // passed through scale_mem_bound. Only tuned for 64-bit offsets; 32-bit offsets fall through.
      if (accum_t == type_t::float32)
      {
        // ipt_18.tpb_256  2^16..2^32: 1.000 1.000 1.325 1.209 1.285
        return {{256, 18, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT}, {256, 18, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT}};
      }
      if (accum_t == type_t::float64)
      {
        // ipt_8.tpb_224  2^16..2^32: 1.000 1.301 1.247 1.116 1.035
        return {{224, 8, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT}, {224, 8, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT}};
      }
    }

    if (cc >= ::cuda::compute_capability{9, 0})
    {
      // only tuned for float, fall through for other types
      if (accum_t == type_t::float32)
      {
        // ipt_13.tpb_224  1.107188  1.009709  1.097114  1.316820
        const auto scaled = _CUB::detail::scale_mem_bound(224, 13, accum_size);
        return {{scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT},
                {scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT}};
      }
    }

    if (cc >= ::cuda::compute_capability{8, 6})
    {
      // only tuned for float and double, fall through for other types
      if (accum_t == type_t::float32)
      {
        // ipt_6.tpb_224  1.034383  1.000000  1.032097  1.090909
        const auto scaled = _CUB::detail::scale_mem_bound(224, 6, accum_size);
        return {{scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT},
                {scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT}};
      }
      if (accum_t == type_t::float64)
      {
        // ipt_11.tpb_128 ()  1.232089  1.002124  1.245336  1.582279
        const auto scaled = _CUB::detail::scale_mem_bound(128, 11, accum_size);
        return {{scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT},
                {scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT}};
      }
    }

    if (cc >= ::cuda::compute_capability{6, 0})
    {
      const auto scaled = _CUB::detail::scale_mem_bound(256, 16, accum_size);
      return {{scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT},
              {scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT}};
    }

    const auto scaled = _CUB::detail::scale_mem_bound(256, 20, accum_size);
    return {{scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT},
            {scaled.threads_per_block, scaled.items_per_thread, 1, BLOCK_REDUCE_RAKING, LOAD_DEFAULT}};
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto get_two_phase_tuning(::cuda::compute_capability cc) const
    -> ReducePolicy
  {
    if (cc >= ::cuda::compute_capability{10, 7} && cc < ::cuda::compute_capability{11, 0})
    {
      if (operation_t == op_kind_t::argminmax)
      {
        if (const auto sm107_tuning = _CUB::detail::reduce::get_sm107_argminmax_tuning(offset_size, input_t))
        {
          const auto rp = ReducePassPolicy{
            sm107_tuning->threads,
            sm107_tuning->items,
            sm107_tuning->items_per_vec_load,
            BLOCK_REDUCE_WARP_REDUCTIONS,
            LOAD_DEFAULT};
          return {rp, rp};
        }
      }
      if (operation_t == op_kind_t::arg_extremum)
      {
        if (const auto sm107_tuning =
              _CUB::detail::reduce::get_argextremum_sm107_tuning(accum_t, offset_size, accum_size, input_t))
        {
          const auto rp = ReducePassPolicy{
            sm107_tuning->threads,
            sm107_tuning->items,
            sm107_tuning->items_per_vec_load,
            BLOCK_REDUCE_WARP_REDUCTIONS,
            LOAD_DEFAULT};
          return {rp, rp};
        }
      }
      if (operation_t == op_kind_t::min || operation_t == op_kind_t::max)
      {
        if (const auto sm107_tuning = _CUB::detail::reduce::get_extremum_sm107_tuning(accum_t, accum_size))
        {
          const auto [scaled_items, scaled_threads] =
            _CUB::detail::scale_mem_bound(sm107_tuning->threads, sm107_tuning->items, accum_size);
          const auto rp = ReducePassPolicy{
            scaled_threads, scaled_items, sm107_tuning->items_per_vec_load, BLOCK_REDUCE_WARP_REDUCTIONS, LOAD_DEFAULT};
          return {rp, rp};
        }
      }
      if (operation_t == op_kind_t::plus)
      {
        if (const auto sm107_tuning = _CUB::detail::reduce::get_sum_sm107_tuning(accum_t, offset_size))
        {
          const auto [scaled_items, scaled_threads] =
            _CUB::detail::scale_mem_bound(sm107_tuning->threads, sm107_tuning->items, accum_size);
          const auto rp = ReducePassPolicy{
            scaled_threads, scaled_items, sm107_tuning->items_per_vec_load, BLOCK_REDUCE_WARP_REDUCTIONS, LOAD_DEFAULT};
          return {rp, rp};
        }
      }
      // fall through to the sm100 tunings for untuned shapes
    }

    // if we don't have a tuning for sm100, fall through
    auto sm100_tuning = _CUB::detail::reduce::get_sm100_tuning(accum_t, operation_t, offset_size, accum_size);
    if (cc >= ::cuda::compute_capability{10, 0} && sm100_tuning)
    {
      ReducePassPolicy rp{};
      auto [scaled_items,
            scaled_threads] = _CUB::detail::scale_mem_bound(sm100_tuning->threads, sm100_tuning->items, accum_size);
      rp                    = ReducePassPolicy{
        scaled_threads, scaled_items, sm100_tuning->items_per_vec_load, BLOCK_REDUCE_WARP_REDUCTIONS, LOAD_LDG};
      return {rp, rp};
    }

    if (cc >= ::cuda::compute_capability{6, 0})
    {
      constexpr int threads_per_block  = 256;
      constexpr int items_per_thread   = 16;
      constexpr int items_per_vec_load = 4;

      // ReducePolicy (P100: 591 GB/s @ 64M 4B items; 583 GB/s @ 256M 1B items)
      auto [scaled_items,
            scaled_threads] = _CUB::detail::scale_mem_bound(threads_per_block, items_per_thread, accum_size);
      const auto rp =
        ReducePassPolicy{scaled_threads, scaled_items, items_per_vec_load, BLOCK_REDUCE_WARP_REDUCTIONS, LOAD_LDG};
      return {rp, rp};
    }

    // base policy is for 500
    // GTX Titan: 255.1 GB/s @ 48M 4B items; 228.7 GB/s @ 192M 1B items
    constexpr int threads_per_block  = 256;
    constexpr int items_per_thread   = 20;
    constexpr int items_per_vec_load = 4;

    auto [scaled_items,
          scaled_threads] = _CUB::detail::scale_mem_bound(threads_per_block, items_per_thread, accum_size);
    const auto rp =
      ReducePassPolicy{scaled_threads, scaled_items, items_per_vec_load, BLOCK_REDUCE_WARP_REDUCTIONS, LOAD_LDG};
    return {rp, rp};
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> ReducePolicy
  {
    if (determinism == __determinism_t::__gpu_to_gpu)
    {
      return get_deterministic_tuning(cc);
    }

    auto policy = get_two_phase_tuning(cc);
    if (cc == ::cuda::compute_capability{12, 0})
    {
      // Launching more thread blocks than can be resident at the same time is slower on SM120 (RTX 5090)
      policy.multi_tile.oversubscription_factor = 1;
    }
    if (determinism == __determinism_t::__not_guaranteed)
    {
      policy.multi_tile.reduce_algorithm = BLOCK_REDUCE_WARP_REDUCTIONS_NONDETERMINISTIC;
    }
    return policy;
  }
};
#if _CCCL_HAS_CONCEPTS()
static_assert(reduce_policy_selector<policy_selector>);
#endif // _CCCL_HAS_CONCEPTS()

// stateless version which can be passed to kernels
template <typename AccumT,
          typename OffsetT,
          typename ReductionOpT,
          __determinism_t Determinism = __determinism_t::__run_to_run>
struct policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> ReducePolicy
  {
    constexpr auto policies = policy_selector{
      classify_type<AccumT>,
      classify_op<ReductionOpT>,
      int{sizeof(OffsetT)},
      int{sizeof(AccumT)},
      Determinism,
      classify_accum_input<AccumT>};
    return policies(cc);
  }
};
} // namespace detail::reduce

CUB_NAMESPACE_END
