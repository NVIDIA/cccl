// SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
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

#include <cub/agent/agent_scan.cuh>
#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/chained_policy.cuh>
#include <cub/detail/delay_constructor.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/non_void_value.cuh>
#include <cub/detail/numeric_traits.cuh>
#include <cub/detail/policy_selector_concept.cuh>
#include <cub/detail/warpspeed/allocators/smem_allocator.cuh>
#include <cub/detail/warpspeed/resource/smem_resource_raw.cuh>
#include <cub/detail/warpspeed/squad/squad_desc.cuh>
#include <cub/detail/warpspeed/sync_handler.cuh>
#include <cub/device/dispatch/tuning/common.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_namespace.cuh>

#include <thrust/type_traits/is_contiguous_iterator.h>

#include <cuda/__device/compute_capability.h>
#include <cuda/__iterator/contiguous_iterator_adaptor.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__optional/optional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_default_constructible.h>
#include <cuda/std/__type_traits/is_trivially_copy_constructible.h>
#include <cuda/std/__type_traits/void_t.h>
#include <cuda/std/cstdint>

#if __cpp_lib_format >= 201907L
#  include <cuda/std/__concepts/same_as.h>
#  include <cuda/std/__fwd/format.h> // IWYU pragma: keep
#endif // __cpp_lib_format >= 201907L

CUB_NAMESPACE_BEGIN

//! The algorithm used by the scan policy.
enum class ScanAlgorithm
{
  lookback,
  lookahead
};

#if _CCCL_HOSTED()
namespace detail
{
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const char* to_string(ScanAlgorithm algo) noexcept
{
  switch (algo)
  {
    case ScanAlgorithm::lookback:
      return "ScanAlgorithm::lookback";
    case ScanAlgorithm::lookahead:
      return "ScanAlgorithm::lookahead";
  }
  return "<unknown ScanAlgorithm>";
}
} // namespace detail
#endif // _CCCL_HOSTED()

#if _CCCL_HOSTED()
template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, ScanAlgorithm algo)
{
  return os << _CUB::detail::to_string(algo);
}
#endif // _CCCL_HOSTED()

CUB_NAMESPACE_END

#if __cpp_lib_format >= 201907L && !defined(_CCCL_DOXYGEN_INVOKED)
template <::cuda::std::same_as<char> CharT>
struct std::formatter<_CUB::ScanAlgorithm, CharT> : formatter<const CharT*, CharT>
{
  template <class FmtCtx>
  _CCCL_HOST_API auto format(const _CUB::ScanAlgorithm& algo, FmtCtx& ctx) const
  {
    const auto str = _CUB::detail::to_string(algo);
    return formatter<const CharT*, CharT>::format(str, ctx);
  }
};
#endif // __cpp_lib_format >= 201907L && !defined(_CCCL_DOXYGEN_INVOKED)

CUB_NAMESPACE_BEGIN

namespace detail::scan
{
inline constexpr int lookback_default_tiles_per_batch  = 65536;
inline constexpr int lookahead_default_tiles_per_batch = 65536;
} // namespace detail::scan

//! The tuning policy for the lookback scan algorithm in @ref DeviceScan.
struct ScanLookbackPolicy
{
  int threads_per_block; //!< Number of threads in a CUDA block
  int items_per_thread; //!< Number of items processed per thread
  BlockLoadAlgorithm load_algorithm; //!< The @ref BlockLoadAlgorithm used for loading items from global memory
  CacheLoadModifier load_modifier; //!< The @ref CacheLoadModifier used for loading items from global memory
  BlockStoreAlgorithm store_algorithm; //!< The @ref BlockStoreAlgorithm used for storing items to global memory
  BlockScanAlgorithm scan_algorithm; //!< The @ref BlockScanAlgorithm used for scanning within a thread block
  LookbackDelayPolicy lookback_delay; //!< The policy configuring the delay used in decoupled lookback
  int tiles_per_batch = detail::scan::lookback_default_tiles_per_batch; //!< Number of tiles in a deferred scan batch

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const ScanLookbackPolicy& lhs, const ScanLookbackPolicy& rhs) noexcept
  {
    return lhs.threads_per_block == rhs.threads_per_block && lhs.items_per_thread == rhs.items_per_thread
        && lhs.load_algorithm == rhs.load_algorithm && lhs.load_modifier == rhs.load_modifier
        && lhs.store_algorithm == rhs.store_algorithm && lhs.scan_algorithm == rhs.scan_algorithm
        && lhs.lookback_delay == rhs.lookback_delay && lhs.tiles_per_batch == rhs.tiles_per_batch;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const ScanLookbackPolicy& lhs, const ScanLookbackPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const ScanLookbackPolicy& p)
  {
    return os
        << "ScanLookbackPolicy { .threads_per_block = " << p.threads_per_block << ", .items_per_thread = "
        << p.items_per_thread << ", .load_algorithm = " << p.load_algorithm << ", .load_modifier = " << p.load_modifier
        << ", .store_algorithm = " << p.store_algorithm << ", .scan_algorithm = " << p.scan_algorithm
        << ", .lookback_delay = " << p.lookback_delay << ", .tiles_per_batch = " << p.tiles_per_batch << " }";
  }
#endif // _CCCL_HOSTED()
};

//! How the items of a tile are loaded from shared memory to registers.
enum class __smem_access
{
  items, //!< Each thread loads its items one by one
  words, //!< Each thread loads 4 byte words and shifts its items into place. Only for items of 1 and 2 bytes
};

#if _CCCL_HOSTED()
template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, __smem_access access)
{
  switch (access)
  {
    case __smem_access::items:
      return os << "__smem_access::items";
    case __smem_access::words:
      return os << "__smem_access::words";
    default:
      return os << "<unknown __smem_access: " << static_cast<int>(access) << ">";
  }
}
#endif // _CCCL_HOSTED()

//! The tuning policy for the lookahead scan algorithm in @ref DeviceScan.
// block_idx_stages is [[deprecated]] below, which also makes the compiler-generated copy/move constructors of this
// struct (used wherever a ScanLookaheadPolicy is copied or returned by value) trigger -Wdeprecated-declarations, so
// we suppress it for the whole struct rather than only at the explicit uses of block_idx_stages further down.
_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
struct ScanLookaheadPolicy
{
  int reduce_and_scan_warps; //!< Number of warps used for reduction and scanning
  int items_per_thread; //!< Number of items processed per reduction and scanning thread
  int lookahead_items_per_thread; //!< Number of lookahead items per thread in the lookback warp

  // For the number of stages below, a positive value is taken directly, otherwise it is added to the runtime determined
  // number of stages. For example, a value of 2 means two stages. A value of -2 means runtime number of stages - 2.
  // Therefore, a value of 0 just takes the number of stages.

  // We do not need too many stages for lookahead since the lookahead warp is the bottleneck. As soon as it produces a
  // new value, it will be consumed by the scan squad, releasing the stage. So just always use 2 stages.
  int lookahead_stages = 2; //!< Number of pipeline stages for the lookahead squad

  //! Deprecated [Since CCCL 3.6]
  CCCL_DEPRECATED_BECAUSE("block_idx_stages no longer has any effect and will be removed in CCCL 4.0") //
  int block_idx_stages = -1;

  __smem_access __smem_load = __smem_access::items; // Internal for now: How input is loaded from shared memory
  int tiles_per_batch = detail::scan::lookahead_default_tiles_per_batch; //!< Number of tiles in a deferred scan batch
  int num_buffers     = 2; //!< Number of reusable deferred scan buffers (at least two)
  int completed_tiles_per_flush = 8; //!< Number of tiles a block finishes before updating the batch completion count

  _CCCL_HOST_DEVICE_API constexpr int tile_size() const noexcept
  {
    return items_per_thread * reduce_and_scan_warps * cub::detail::warp_threads;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const ScanLookaheadPolicy& lhs, const ScanLookaheadPolicy& rhs) noexcept
  {
    return lhs.reduce_and_scan_warps == rhs.reduce_and_scan_warps && lhs.items_per_thread == rhs.items_per_thread
        && lhs.lookahead_items_per_thread == rhs.lookahead_items_per_thread
        && lhs.lookahead_stages == rhs.lookahead_stages && lhs.block_idx_stages == rhs.block_idx_stages
        && lhs.__smem_load == rhs.__smem_load && lhs.tiles_per_batch == rhs.tiles_per_batch
        && lhs.num_buffers == rhs.num_buffers && lhs.completed_tiles_per_flush == rhs.completed_tiles_per_flush;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const ScanLookaheadPolicy& lhs, const ScanLookaheadPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const ScanLookaheadPolicy& p)
  {
    return os
        << "ScanLookaheadPolicy { .reduce_and_scan_warps = " << p.reduce_and_scan_warps << ", .items_per_thread = "
        << p.items_per_thread << ", .lookahead_items_per_thread = " << p.lookahead_items_per_thread
        << ", .lookahead_stages = " << p.lookahead_stages << ", .block_idx_stages = " << p.block_idx_stages
        << ", .__smem_load = " << p.__smem_load << ", .tiles_per_batch = " << p.tiles_per_batch << ", .num_buffers = "
        << p.num_buffers << ", .completed_tiles_per_flush = " << p.completed_tiles_per_flush << " }";
  }
#endif // _CCCL_HOSTED()
};
_CCCL_SUPPRESS_DEPRECATED_POP

//! The tuning policy for all algorithms in @ref DeviceScan.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct ScanPolicy
{
  ScanAlgorithm algorithm; //!< The scan algorithm to use
  ScanLookbackPolicy lookback; //!< The look-back scan policy (used when algorithm is @p lookback, otherwise ignored)
  ScanLookaheadPolicy lookahead; //!< The lookahead scan policy (used when algorithm is @p lookahead, otherwise ignored)

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const ScanPolicy& lhs, const ScanPolicy& rhs) noexcept
  {
    return lhs.lookback == rhs.lookback && lhs.lookahead == rhs.lookahead && lhs.algorithm == rhs.algorithm;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const ScanPolicy& lhs, const ScanPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const ScanPolicy& p)
  {
    return os << "ScanPolicy { .algorithm = " << p.algorithm << ", .lookback = " << p.lookback
              << ", .lookahead = " << p.lookahead << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail::scan
{
// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
enum class keep_rejects
{
  no,
  yes
};
// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
enum class primitive_accum
{
  no,
  yes
};
// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
enum class primitive_op
{
  no,
  yes
};
// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
enum class offset_size
{
  _4,
  _8,
  unknown
};
// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
enum class value_size
{
  _1,
  _2,
  _4,
  _8,
  _16,
  unknown
};
// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
enum class accum_size
{
  _1,
  _2,
  _4,
  _8,
  _16,
  unknown
};

// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
template <class AccumT>
_CCCL_HOST_DEVICE_API constexpr primitive_accum is_primitive_accum()
{
  return is_primitive<AccumT>::value ? primitive_accum::yes : primitive_accum::no;
}

// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
template <class ScanOpT>
_CCCL_HOST_DEVICE_API constexpr primitive_op is_primitive_op()
{
  return basic_binary_op_v<ScanOpT> ? primitive_op::yes : primitive_op::no;
}

// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
template <class ValueT>
_CCCL_HOST_DEVICE_API constexpr value_size classify_value_size()
{
  return sizeof(ValueT) == 1 ? value_size::_1
       : sizeof(ValueT) == 2 ? value_size::_2
       : sizeof(ValueT) == 4 ? value_size::_4
       : sizeof(ValueT) == 8 ? value_size::_8
       : sizeof(ValueT) == 16
         ? value_size::_16
         : value_size::unknown;
}

// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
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

// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
template <class OffsetT>
_CCCL_HOST_DEVICE_API constexpr offset_size classify_offset_size()
{
  return sizeof(OffsetT) == 4 ? offset_size::_4 : sizeof(OffsetT) == 8 ? offset_size::_8 : offset_size::unknown;
}

// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
template <class ValueT,
          class AccumT,
          class OffsetT,
          op_kind_t OpTypeT,
          primitive_accum PrimitiveAccumulator = _CUB::detail::scan::is_primitive_accum<AccumT>(),
          offset_size OffsetSize               = _CUB::detail::scan::classify_offset_size<OffsetT>(),
          value_size ValueSize                 = _CUB::detail::scan::classify_value_size<ValueT>()>
struct sm75_tuning;

template <class ValueT, class AccumT, class OffsetT>
struct sm75_tuning<ValueT, AccumT, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_8, value_size::_4>
{
  // ipt_7.tpb_128.ns_628.dcid_1.l2w_520.trp_1.ld_0
  static constexpr int threads                         = 128;
  static constexpr int items                           = 7;
  using delay_constructor                              = fixed_delay_constructor_t<628, 520>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

// Add sm89 tuning and verify it

// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
template <type_t AccumT, primitive_op PrimitiveOp, primitive_accum PrimitiveAccumulator, accum_size AccumSize>
struct sm80_tuning;

template <type_t T>
struct sm80_tuning<T, primitive_op::yes, primitive_accum::yes, accum_size::_1>
{
  static constexpr int threads                         = 320;
  static constexpr int items                           = 14;
  using delay_constructor                              = fixed_delay_constructor_t<368, 725>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
};

template <type_t T>
struct sm80_tuning<T, primitive_op::yes, primitive_accum::yes, accum_size::_2>
{
  static constexpr int threads                         = 352;
  static constexpr int items                           = 16;
  using delay_constructor                              = fixed_delay_constructor_t<488, 1040>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
};

template <type_t T>
struct sm80_tuning<T, primitive_op::yes, primitive_accum::yes, accum_size::_4>
{
  static constexpr int threads                         = 320;
  static constexpr int items                           = 12;
  using delay_constructor                              = fixed_delay_constructor_t<268, 1180>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
};

template <type_t T>
struct sm80_tuning<T, primitive_op::yes, primitive_accum::yes, accum_size::_8>
{
  static constexpr int threads                         = 288;
  static constexpr int items                           = 22;
  using delay_constructor                              = fixed_delay_constructor_t<716, 785>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
};

template <>
struct sm80_tuning<type_t::float32, primitive_op::yes, primitive_accum::yes, accum_size::_4>
{
  static constexpr int threads                         = 288;
  static constexpr int items                           = 8;
  using delay_constructor                              = fixed_delay_constructor_t<724, 1050>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
};

template <>
struct sm80_tuning<type_t::float64, primitive_op::yes, primitive_accum::yes, accum_size::_8>
{
  static constexpr int threads                         = 384;
  static constexpr int items                           = 12;
  using delay_constructor                              = fixed_delay_constructor_t<388, 1100>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
};

#if _CCCL_HAS_INT128()
template <>
struct sm80_tuning<type_t::int128, primitive_op::yes, primitive_accum::no, accum_size::_16>
{
  static constexpr int threads                         = 640;
  static constexpr int items                           = 24;
  using delay_constructor                              = no_delay_constructor_t<1200>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_DIRECT;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_DIRECT;
};

template <>
struct sm80_tuning<type_t::uint128, primitive_op::yes, primitive_accum::no, accum_size::_16>
    : sm80_tuning<type_t::int128, primitive_op::yes, primitive_accum::no, accum_size::_16>
{};
#endif

// TODO(griwes): remove for CCCL 4.0 when we drop the public scan dispatcher
template <class AccumT,
          primitive_op PrimitiveOp,
          primitive_accum PrimitiveAccumulator = _CUB::detail::scan::is_primitive_accum<AccumT>(),
          accum_size AccumSize                 = _CUB::detail::scan::classify_accum_size<AccumT>()>
struct sm90_tuning;

// TODO(bgruber): remove this in CCCL 4.0 when we remove the public scan dispatcher
template <class AccumT, int Threads, int Items, int L2B, int L2W>
struct sm90_tuning_vals
{
  static constexpr int threads = Threads;
  static constexpr int items   = Items;
  using delay_constructor      = fixed_delay_constructor_t<L2B, L2W>;
  // same logic as default policy:
  static constexpr bool large_values = sizeof(AccumT) > 128;
  static constexpr BlockLoadAlgorithm load_algorithm =
    large_values ? BLOCK_LOAD_WARP_TRANSPOSE_TIMESLICED : BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm =
    large_values ? BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED : BLOCK_STORE_WARP_TRANSPOSE;
};

// clang-format off
template <class T> struct sm90_tuning<T, primitive_op::yes, primitive_accum::yes, accum_size::_1> : sm90_tuning_vals<T, 192, 22, 168, 1140> {};
template <class T> struct sm90_tuning<T, primitive_op::yes, primitive_accum::yes, accum_size::_2> : sm90_tuning_vals<T, 512, 12, 376, 1125> {};
template <class T> struct sm90_tuning<T, primitive_op::yes, primitive_accum::yes, accum_size::_4> : sm90_tuning_vals<T, 128, 24, 648, 1245> {};
template <class T> struct sm90_tuning<T, primitive_op::yes, primitive_accum::yes, accum_size::_8> : sm90_tuning_vals<T, 224, 24, 632, 1290> {};

template <> struct sm90_tuning<float,  primitive_op::yes, primitive_accum::yes, accum_size::_4> : sm90_tuning_vals<float,  128, 24, 688, 1140> {};
template <> struct sm90_tuning<double, primitive_op::yes, primitive_accum::yes, accum_size::_8> : sm90_tuning_vals<double, 224, 24, 576, 1215> {};

#if _CCCL_HAS_INT128()
template <> struct sm90_tuning<__int128_t, primitive_op::yes, primitive_accum::no, accum_size::_16> : sm90_tuning_vals<__int128_t, 576, 21, 860, 630> {};
template <>
struct sm90_tuning<__uint128_t, primitive_op::yes, primitive_accum::no, accum_size::_16>
    : sm90_tuning<__int128_t, primitive_op::yes, primitive_accum::no, accum_size::_16>
{};
#endif
// clang-format on

// TODO(griwes): remove for CCCL 4.0 when we drop the public scan dispatcher
template <class ValueT,
          class AccumT,
          class OffsetT,
          op_kind_t OpTypeT,
          primitive_accum PrimitiveAccumulator = _CUB::detail::scan::is_primitive_accum<AccumT>(),
          offset_size OffsetSize               = _CUB::detail::scan::classify_offset_size<OffsetT>(),
          value_size ValueSize                 = _CUB::detail::scan::classify_value_size<ValueT>()>
struct sm100_tuning;

// sum
template <class ValueT, class AccumT, class OffsetT>
struct sm100_tuning<ValueT, AccumT, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_4, value_size::_1>
{
  // ipt_18.tpb_512.ns_768.dcid_7.l2w_820.trp_1.ld_0 1.188818  1.005682  1.173041  1.305288
  static constexpr int items                           = 18;
  static constexpr int threads                         = 512;
  using delay_constructor                              = exponential_backon_constructor_t<768, 820>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class ValueT, class AccumT, class OffsetT>
struct sm100_tuning<ValueT, AccumT, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_8, value_size::_1>
{
  // ipt_14.tpb_384.ns_228.dcid_7.l2w_775.trp_1.ld_1 1.107210  1.000000  1.100637  1.307692
  static constexpr int items                           = 14;
  static constexpr int threads                         = 384;
  using delay_constructor                              = exponential_backon_constructor_t<228, 775>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

template <class ValueT, class AccumT, class OffsetT>
struct sm100_tuning<ValueT, AccumT, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_4, value_size::_2>
{
  // ipt_13.tpb_512.ns_1384.dcid_7.l2w_720.trp_1.ld_0 1.128443  1.002841  1.119688  1.307692
  static constexpr int items                           = 13;
  static constexpr int threads                         = 512;
  using delay_constructor                              = exponential_backon_constructor_t<1384, 720>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

// todo(gonidelis): Regresses for large inputs. Find better tuning.
// template <class ValueT, class AccumT, class OffsetT>
// struct sm100_tuning<ValueT,
//                     AccumT,
//                     OffsetT,
//                     op_kind_t::plus,
//                     primitive_value::yes,
//                     primitive_accum::yes,
//                     offset_size::_8,
//                     value_size::_2>
// {
//   // ipt_13.tpb_288.ns_1520.dcid_5.l2w_895.trp_1.ld_1 1.080934  0.983509  1.077724  1.305288
//   static constexpr int items                           = 13;
//   static constexpr int threads                         = 288;
//   using delay_constructor                              = exponential_backon_jitter_window_constructor_t<1520, 895>;
//   static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
//   static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
//   static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
// };

template <class ValueT, class AccumT, class OffsetT>
struct sm100_tuning<ValueT, AccumT, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_4, value_size::_4>
{
  // ipt_22.tpb_384.ns_1904.dcid_6.l2w_830.trp_1.ld_0 1.148442  0.997167  1.139902  1.462651
  static constexpr int items                           = 22;
  static constexpr int threads                         = 384;
  using delay_constructor                              = exponential_backon_jitter_constructor_t<1904, 830>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class ValueT, class AccumT, class OffsetT>
struct sm100_tuning<ValueT, AccumT, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_8, value_size::_4>
{
  // ipt_19.tpb_416.ns_956.dcid_7.l2w_550.trp_1.ld_1 1.146142  0.994350  1.137459  1.455636
  static constexpr int items                           = 19;
  static constexpr int threads                         = 416;
  using delay_constructor                              = exponential_backon_constructor_t<956, 550>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

template <class ValueT, class AccumT, class OffsetT>
struct sm100_tuning<ValueT, AccumT, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_4, value_size::_8>
{
  // ipt_23.tpb_416.ns_772.dcid_5.l2w_710.trp_1.ld_0 1.089468  1.015581  1.085630  1.264583
  static constexpr int items                           = 23;
  static constexpr int threads                         = 416;
  using delay_constructor                              = exponential_backon_jitter_window_constructor_t<772, 710>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class ValueT, class AccumT, class OffsetT>
struct sm100_tuning<ValueT, AccumT, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_8, value_size::_8>
{
  // ipt_22.tpb_320.ns_328.dcid_2.l2w_965.trp_1.ld_0 1.080133  1.000000  1.075577  1.248963
  static constexpr int items                           = 22;
  static constexpr int threads                         = 320;
  using delay_constructor                              = exponential_backoff_constructor_t<328, 965>;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

// todo(gonidelis): Add tunings for i128, float and double.
// template <class OffsetT> struct sm100_tuning<float, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_8,
// accum_size::_4>;
// Default explicitly so it doesn't pick up the sm100<I64, I64> tuning.
template <class AccumT, class OffsetT>
struct sm100_tuning<double, AccumT, OffsetT, op_kind_t::plus, primitive_accum::yes, offset_size::_8, value_size::_8>
    : sm90_tuning<double, primitive_op::yes, primitive_accum::yes, accum_size::_8>
{};

#if _CCCL_HAS_INT128()
// template <class OffsetT> struct sm100_tuning<__int128_t, OffsetT, op_kind_t::plus, primitive_accum::no,
// offset_size::_8, accum_size::_16> : tuning<576, 21, 860, 630> {}; template <class OffsetT> struct
// sm100_tuning<__uint128_t, OffsetT, op_kind_t::plus, primitive_accum::no, offset_size::_8, accum_size::_16>
//     : sm100_tuning<__int128_t, OffsetT, op_kind_t::plus, primitive_accum::no, offset_size::_8, accum_size::_16>
// {};
#endif

// TODO(griwes): remove this in CCCL 4.0 when we remove the public scan dispatcher
template <typename InputValueT, typename OutputValueT, typename AccumT, typename OffsetT, typename ScanOpT>
struct policy_hub
{
  // For large values, use timesliced loads/stores to fit shared memory.
  static constexpr bool large_values = sizeof(AccumT) > 128;
  static constexpr BlockLoadAlgorithm scan_transposed_load =
    large_values ? BLOCK_LOAD_WARP_TRANSPOSE_TIMESLICED : BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm scan_transposed_store =
    large_values ? BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED : BLOCK_STORE_WARP_TRANSPOSE;

  struct Policy500 : detail::chained_policy<500, Policy500, Policy500>
  {
    // GTX Titan: 29.5B items/s (232.4 GB/s) @ 48M 32-bit T
    using ScanPolicyT =
      agent_scan_policy<128, 12, AccumT, BLOCK_LOAD_DIRECT, LOAD_CA, BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED, BLOCK_SCAN_RAKING>;
  };
  struct Policy520 : detail::chained_policy<520, Policy520, Policy500>
  {
    // Titan X: 32.47B items/s @ 48M 32-bit T
    using ScanPolicyT =
      agent_scan_policy<128, 12, AccumT, BLOCK_LOAD_DIRECT, LOAD_CA, scan_transposed_store, BLOCK_SCAN_WARP_SCANS>;
  };

  struct DefaultPolicy
  {
    using ScanPolicyT =
      agent_scan_policy<128, 15, AccumT, scan_transposed_load, LOAD_DEFAULT, scan_transposed_store, BLOCK_SCAN_WARP_SCANS>;
  };

  struct Policy600
      : DefaultPolicy
      , detail::chained_policy<600, Policy600, Policy520>
  {};

  // Use values from tuning if a specialization exists, otherwise pick DefaultPolicy
  template <typename Tuning>
  _CCCL_HOST_DEVICE static auto select_agent_policy(int)
    -> agent_scan_policy<Tuning::threads,
                         Tuning::items,
                         AccumT,
                         Tuning::load_algorithm,
                         LOAD_DEFAULT,
                         Tuning::store_algorithm,
                         BLOCK_SCAN_WARP_SCANS,
                         cub::detail::MemBoundScaling<Tuning::threads, Tuning::items, AccumT>,
                         typename Tuning::delay_constructor>;
  template <typename Tuning>
  _CCCL_HOST_DEVICE static auto select_agent_policy(long) -> typename DefaultPolicy::ScanPolicyT;

  struct Policy750 : detail::chained_policy<750, Policy750, Policy600>
  {
    // Use values from tuning if a specialization exists that matches a benchmark, otherwise pick Policy600
    template <typename Tuning,
              typename IVT,
              // In the tuning benchmarks the Initial-, Input- and OutputType are the same. Let's check that the
              // accumulator type's size matches what we used during the benchmark since that has an impact (The
              // tunings also check later that it's a primitive type, so arithmetic impact is also comparable to the
              // benchmark). Input- and OutputType only impact loading and storing data (all arithmetic is done in the
              // accumulator type), so let's check that they are the same size and dispatch the size in the tunings.
              ::cuda::std::enable_if_t<sizeof(AccumT) == sizeof(::cuda::std::__accumulator_t<ScanOpT, IVT, IVT>)
                                         && sizeof(IVT) == sizeof(OutputValueT),
                                       int> = 0>
    _CCCL_HOST_DEVICE static auto select_agent_policy750(int)
      -> agent_scan_policy<Tuning::threads,
                           Tuning::items,
                           AccumT,
                           Tuning::load_algorithm,
                           Tuning::load_modifier,
                           Tuning::store_algorithm,
                           BLOCK_SCAN_WARP_SCANS,
                           MemBoundScaling<Tuning::threads, Tuning::items, AccumT>,
                           typename Tuning::delay_constructor>;
    template <typename Tuning, typename IVT>
    _CCCL_HOST_DEVICE static auto select_agent_policy750(long) -> typename Policy600::ScanPolicyT;

    using ScanPolicyT =
      decltype(select_agent_policy750<sm75_tuning<InputValueT, AccumT, OffsetT, classify_op<ScanOpT>>, InputValueT>(0));
  };

  struct Policy800 : detail::chained_policy<800, Policy800, Policy750>
  {
    using ScanPolicyT =
      decltype(select_agent_policy<sm80_tuning<classify_type<AccumT>,
                                               _CUB::detail::scan::is_primitive_op<ScanOpT>(),
                                               _CUB::detail::scan::is_primitive_accum<AccumT>(),
                                               _CUB::detail::scan::classify_accum_size<AccumT>()>>(0));
  };

  struct Policy860
      : DefaultPolicy
      , detail::chained_policy<860, Policy860, Policy800>
  {};

  struct Policy900 : detail::chained_policy<900, Policy900, Policy860>
  {
    using ScanPolicyT =
      decltype(select_agent_policy<sm90_tuning<AccumT, _CUB::detail::scan::is_primitive_op<ScanOpT>()>>(0));
  };

  struct Policy1000 : detail::chained_policy<1000, Policy1000, Policy900>
  {
    // Use values from tuning if a specialization exists that matches a benchmark, otherwise pick Policy900
    template <typename Tuning,
              typename IVT,
              // In the tuning benchmarks the Initial-, Input- and OutputType are the same. Let's check that the
              // accumulator type's size matches what we used during the benchmark since that has an impact (The
              // tunings also check later that it's a primitive type, so arithmetic impact is also comparable to the
              // benchmark). Input- and OutputType only impact loading and storing data (all arithmetic is done in the
              // accumulator type), so let's check that they are the same size and dispatch the size in the tunings.
              ::cuda::std::enable_if_t<sizeof(AccumT) == sizeof(::cuda::std::__accumulator_t<ScanOpT, IVT, IVT>)
                                         && sizeof(IVT) == sizeof(OutputValueT),
                                       int> = 0>
    _CCCL_HOST_DEVICE static auto select_agent_policy100(int)
      -> agent_scan_policy<Tuning::threads,
                           Tuning::items,
                           AccumT,
                           Tuning::load_algorithm,
                           Tuning::load_modifier,
                           Tuning::store_algorithm,
                           BLOCK_SCAN_WARP_SCANS,
                           MemBoundScaling<Tuning::threads, Tuning::items, AccumT>,
                           typename Tuning::delay_constructor>;
    template <typename Tuning, typename IVT>
    _CCCL_HOST_DEVICE static auto select_agent_policy100(long) -> typename Policy900::ScanPolicyT;

    using ScanPolicyT =
      decltype(select_agent_policy100<sm100_tuning<InputValueT, AccumT, OffsetT, classify_op<ScanOpT>>, InputValueT>(0));
  };

  using MaxPolicy = Policy1000;
};

#if _CCCL_HAS_CONCEPTS()
template <typename T>
concept scan_policy_selector = policy_selector<T, ScanPolicy>;
#endif // _CCCL_HAS_CONCEPTS()

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto make_batched_delay_policy(LookbackDelayPolicy policy)
  -> LookbackDelayPolicy
{
  if (policy.kind == LookbackDelayAlgorithm::fixed_delay || policy.kind == LookbackDelayAlgorithm::no_delay)
  {
    // Occupancy-sized grids may have fewer than 500 CTAs. Retain nanosleeps to avoid serious lookback regressions.
    policy.delay = policy.kind == LookbackDelayAlgorithm::no_delay ? 0 : policy.delay;
    policy.kind  = LookbackDelayAlgorithm::__fixed_delay_no_grid_threshold;
  }
  return policy;
}

// Only persistent batch grids need waits independent of grid size. Apply this after custom tuning so
// single-grid scans retain their selected delay policy and custom batch policies preserve their wait behavior.
template <typename PolicySelector>
struct batch_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> ScanPolicy
  {
    auto policy                    = PolicySelector{}(cc);
    policy.lookback.lookback_delay = _CUB::detail::scan::make_batched_delay_policy(policy.lookback.lookback_delay);
    return policy;
  }
};

_CCCL_HOST_DEVICE_API constexpr auto make_mem_scaled_lookback_scan_policy(
  int nominal_4b_threads_per_block,
  int nominal_4b_items_per_thread,
  int compute_t_size,
  BlockLoadAlgorithm load_algorithm,
  CacheLoadModifier load_modifier,
  BlockStoreAlgorithm store_algorithm,
  BlockScanAlgorithm scan_algorithm,
  LookbackDelayPolicy delay_constructor = {LookbackDelayAlgorithm::fixed_delay, 350, 450},
  int tiles_per_batch                   = lookback_default_tiles_per_batch) -> ScanPolicy
{
  const auto scaled =
    _CUB::detail::scale_mem_bound(nominal_4b_threads_per_block, nominal_4b_items_per_thread, compute_t_size);
  return ScanPolicy{
    ScanAlgorithm::lookback,
    ScanLookbackPolicy{
      scaled.threads_per_block,
      scaled.items_per_thread,
      load_algorithm,
      load_modifier,
      store_algorithm,
      scan_algorithm,
      delay_constructor,
      tiles_per_batch},
    ScanLookaheadPolicy{}};
}

_CCCL_HOST_DEVICE_API constexpr warpspeed::SquadDesc squad_reduce(const ScanLookaheadPolicy& policy)
{
  return warpspeed::SquadDesc{0, policy.reduce_and_scan_warps};
}

_CCCL_HOST_DEVICE_API constexpr warpspeed::SquadDesc squad_scan(const ScanLookaheadPolicy& policy)
{
  return warpspeed::SquadDesc{1, policy.reduce_and_scan_warps};
}

_CCCL_HOST_DEVICE_API constexpr warpspeed::SquadDesc squad_load_and_next_idx(const ScanLookaheadPolicy&)
{
  return warpspeed::SquadDesc{2, 1}; // no point in being more than 1 warp
}

_CCCL_HOST_DEVICE_API constexpr warpspeed::SquadDesc squad_lookahead(const ScanLookaheadPolicy&)
{
  return warpspeed::SquadDesc{3, 1}; // must have 1 warp
}

_CCCL_HOST_DEVICE_API constexpr warpspeed::SquadDesc squad_store(const ScanLookaheadPolicy&)
{
  return warpspeed::SquadDesc{4, 1}; // issues the bulk store, so 1 warp is enough
}

// TODO(bgruber): put this somewhere else
constexpr _CCCL_HOST_DEVICE_API bool is_arithmetic_type(type_t type)
{
  switch (type)
  {
    case type_t::boolean:
    case type_t::int8:
    case type_t::int16:
    case type_t::int32:
    case type_t::int64:
    case type_t::int128:
    case type_t::uint8:
    case type_t::uint16:
    case type_t::uint32:
    case type_t::uint64:
    case type_t::uint128:
    case type_t::float32:
    case type_t::float64:
      return true;
    case type_t::other:
      return false;
  }

  return false;
}

struct ScanResourcesRaw
{
  warpspeed::SmemResourceRaw smemInOut;
  warpspeed::SmemResourceRaw smemNextBlockIdx;
  warpspeed::SmemResourceRaw smemSumExclusiveCta;
  warpspeed::SmemResourceRaw smemSumThreadAndWarp;
};

template <typename SmemInOutT, typename SmemNextBlockIdxT, typename SmemSumExclusiveCtaT, typename SmemSumThreadAndWarpT>
_CCCL_HOST_DEVICE_API constexpr void setup_scan_resources(
  const ScanLookaheadPolicy& policy,
  warpspeed::SyncHandler& syncHandler,
  warpspeed::SmemAllocator& smemAllocator,
  SmemInOutT& smemInOut,
  SmemNextBlockIdxT& smemNextBlockIdx,
  SmemSumExclusiveCtaT& smemSumExclusiveCta,
  SmemSumThreadAndWarpT& smemSumThreadAndWarp)
{
  const warpspeed::SquadDesc scanSquads[] = {
    _CUB::detail::scan::squad_reduce(policy),
    _CUB::detail::scan::squad_scan(policy),
    _CUB::detail::scan::squad_load_and_next_idx(policy),
    _CUB::detail::scan::squad_lookahead(policy),
    _CUB::detail::scan::squad_store(policy),
  };

  smemInOut.addPhase(syncHandler, smemAllocator, _CUB::detail::scan::squad_load_and_next_idx(policy));
  smemInOut.addPhase(
    syncHandler, smemAllocator, {_CUB::detail::scan::squad_reduce(policy), _CUB::detail::scan::squad_scan(policy)});
  smemInOut.addPhase(syncHandler, smemAllocator, _CUB::detail::scan::squad_store(policy));

  smemNextBlockIdx.addPhase(syncHandler, smemAllocator, _CUB::detail::scan::squad_load_and_next_idx(policy));
  smemNextBlockIdx.addPhase(syncHandler, smemAllocator, scanSquads);

  smemSumExclusiveCta.addPhase(syncHandler, smemAllocator, _CUB::detail::scan::squad_lookahead(policy));
  smemSumExclusiveCta.addPhase(syncHandler, smemAllocator, _CUB::detail::scan::squad_scan(policy));

  smemSumThreadAndWarp.addPhase(syncHandler, smemAllocator, _CUB::detail::scan::squad_reduce(policy));
  smemSumThreadAndWarp.addPhase(syncHandler, smemAllocator, _CUB::detail::scan::squad_scan(policy));
}

_CCCL_HOST_DEVICE_API constexpr auto smem_for_stages(
  const ScanLookaheadPolicy& policy,
  int num_stages,
  int input_size,
  int input_align,
  int output_align,
  int accum_size,
  int accum_align) -> int
{
  warpspeed::SyncHandler syncHandler{};
  warpspeed::SmemAllocator smemAllocator{};

  const int align_inout = (::cuda::std::max) ({16, input_align, output_align});
  const int inout_bytes = (policy.tile_size() * input_size) + 16;
  // Match sizeof(InOutT): round up to the alignment so each stage matches SmemResource<InOutT>.
  const int inout_stride    = (inout_bytes + align_inout - 1) & ~(align_inout - 1);
  const auto reduce_squad   = _CUB::detail::scan::squad_reduce(policy);
  const int sum_thread_warp = (reduce_squad.threadCount() + reduce_squad.warpCount()) * accum_size;

  const int num_sum_exclusive_cta_stages =
    policy.lookahead_stages > 0
      ? policy.lookahead_stages
      : (::cuda::std::max) (1, num_stages + policy.lookahead_stages);

  void* inout_base = smemAllocator.alloc(static_cast<::cuda::std::uint32_t>(inout_stride * num_stages), align_inout);
  void* next_block_idx_base =
    smemAllocator.alloc(static_cast<::cuda::std::uint32_t>(sizeof(uint4) * num_stages), alignof(uint4));
  void* sum_exclusive_base =
    smemAllocator.alloc(static_cast<::cuda::std::uint32_t>(accum_size * num_sum_exclusive_cta_stages), accum_align);
  void* sum_thread_warp_base =
    smemAllocator.alloc(static_cast<::cuda::std::uint32_t>(sum_thread_warp * num_stages), accum_align);

  ScanResourcesRaw res = {
    warpspeed::SmemResourceRaw{syncHandler, inout_base, inout_stride, inout_stride, num_stages},
    warpspeed::SmemResourceRaw{
      syncHandler, next_block_idx_base, static_cast<int>(sizeof(uint4)), static_cast<int>(sizeof(uint4)), num_stages},
    warpspeed::SmemResourceRaw{syncHandler, sum_exclusive_base, accum_size, accum_size, num_sum_exclusive_cta_stages},
    warpspeed::SmemResourceRaw{syncHandler, sum_thread_warp_base, sum_thread_warp, sum_thread_warp, num_stages},
  };

  _CUB::detail::scan::setup_scan_resources(
    policy,
    syncHandler,
    smemAllocator,
    res.smemInOut,
    res.smemNextBlockIdx,
    res.smemSumExclusiveCta,
    res.smemSumThreadAndWarp);
  syncHandler.mHasInitialized = true; // avoid assertion in destructor
  return static_cast<int>(smemAllocator.sizeBytes());
}

//! Returns the k-th smallest number of items per thread (k >= 1) for which the threads of a warp access shared memory
//! with the fewest bank conflicts, when each thread owns a contiguous run of items of \p size bytes. Threads hit
//! different banks if the items of a thread span an odd number of 4 byte words. This is possible if \p size is not a
//! multiple of 8. Otherwise, an odd number of items keeps the number of threads per bank at its minimum.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int bank_conflict_optimal_items(int size, int k) noexcept
{
  if (size % 2 == 1) // sizeof(InputT) is 1, 3, 5, 7, ... bytes
  {
    return (8 * k) - 4; // 1, 3, 5, ... bytes
  }
  if (size % 4 == 2) // sizeof(InputT) is 2, 6, 10, 14, 18 ... bytes
  {
    return (4 * k) - 2; // 2, 6, 10, ... bytes
  }
  // sizeof(InputT) is a multiple of 4
  return (2 * k) - 1; // 4, 8, 12, ... bytes
}

// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct policy_selector
{
  int input_value_size;
  int input_value_alignment;
  int output_value_size; // TODO(bgruber): unused at the moment
  int output_value_alignment;
  int accum_size;
  int accum_alignment;
  int offset_size;
  type_t input_type;
  type_t accum_type;
  op_kind_t operation_t;
  bool input_contiguous;
  bool output_contiguous;
  bool input_trivially_copyable;
  bool output_trivially_copyable;
  bool output_default_constructible;
  bool accum_is_primitive_or_trivially_copy_constructible;
  bool require_stable_reduction_order = false;
  bool is_deferred                    = false;

  _CCCL_HOST_DEVICE_API constexpr auto get_sm100_fallback_lookahead_policy() const -> ScanLookaheadPolicy
  {
    ScanLookaheadPolicy lookahead_policy{};
    lookahead_policy.reduce_and_scan_warps = 4;

    // TODO(bgruber): 5 is a bit better for complex<float>
    lookahead_policy.lookahead_items_per_thread = accum_size == 2 ? 3 : 4;

    // manual tuning based on cub.bench.scan.exclusive.sum.base
    // TODO(bgruber): 64 - 1 items for double is a LOT faster on B200, but exceeds 48KiB SMEM:
    // clang-format off
    // |   F64   |      I64      |     72576      |  12.301 us |       8.18% |  12.987 us |       5.75% |     0.686 us |   5.58% |   SAME   |
    // |   F64   |      I64      |    1056384     |  16.775 us |       5.70% |  16.091 us |       6.14% |    -0.684 us |  -4.08% |   SAME   |
    // |   F64   |      I64      |    16781184    |  66.970 us |       1.41% |  58.024 us |       3.17% |    -8.946 us | -13.36% |   FAST   |
    // |   F64   |      I64      |   268442496    | 863.826 us |       0.23% | 676.465 us |       0.98% |  -187.360 us | -21.69% |   FAST   |
    // |   F64   |      I64      |   1073745792   |   3.419 ms |       0.11% |   2.664 ms |       0.48% |  -755.409 us | -22.09% |   FAST   |
    // |   F64   |      I64      |   4294975104   |  13.641 ms |       0.05% |  10.575 ms |       0.24% | -3065.815 us | -22.48% |   FAST   |
    // clang-format on
    if (input_value_size == 2)
    {
      lookahead_policy.items_per_thread = 128 - 2;
    }
    else
    {
      // 256 / sizeof(InputValueT) items fit into 48KiB SMEM. We take the largest number of items up to that which
      // minimizes bank conflicts.
      const int step                    = _CUB::detail::scan::bank_conflict_optimal_items(input_value_size, 2)
                                        - _CUB::detail::scan::bank_conflict_optimal_items(input_value_size, 1);
      lookahead_policy.items_per_thread = _CUB::detail::scan::bank_conflict_optimal_items(
        input_value_size, (::cuda::std::max) (256 / accum_size / step, 1));
    }

    return lookahead_policy;
  }

  _CCCL_HOST_DEVICE_API constexpr auto get_sm120_fallback_lookahead_policy() const -> ScanLookaheadPolicy
  {
    auto policy = get_sm100_fallback_lookahead_policy();
    if (operation_t == op_kind_t::other && _CUB::detail::scan::is_arithmetic_type(input_type))
    {
      if (input_value_size == 4 || input_value_size == 8)
      {
        policy.items_per_thread = 127;
      }
      else
      {
        policy.items_per_thread = (::cuda::std::min) (policy.items_per_thread, input_value_size <= 2 ? 63 : 127);
      }
    }
    return policy;
  }

  _CCCL_HOST_DEVICE_API constexpr auto get_lookahead_policy(::cuda::compute_capability cc) const
    -> ::cuda::std::optional<ScanLookaheadPolicy>
  {
    if (cc >= ::cuda::compute_capability{12, 0})
    {
      return get_sm120_fallback_lookahead_policy();
    }
    if (cc >= ::cuda::compute_capability{10, 7} && cc < ::cuda::compute_capability{11, 0})
    {
      // tunings from cub/benchmarks/bench/scan/exclusive/sum.lookahead.cu
      if (accum_is_primitive_or_trivially_copy_constructible)
      {
        switch (input_value_size)
        {
          case 2:
            if (input_type == type_t::other)
            {
              // wrps_6.lbi_8.ipt_104.lbs_2.bis_2 ()  1.249803  1.041534  1.270719  1.566667
              return ScanLookaheadPolicy{6, 104 - 2, 8, 2};
            }
            break;
          case 4:
            if (input_type == type_t::float32)
            {
              // wrps_3.lbi_8.ipt_120.lbs_2.bis_-2 ()  1.127914  1.060261  1.129389  1.169118
              return ScanLookaheadPolicy{3, 120 - 1, 8, 2};
            }
            // wrps_4.lbi_5.ipt_88.lbs_-2.bis_-2 ()  1.079626  1.013468  1.090259  1.206897
            return ScanLookaheadPolicy{4, 88 - 1, 5, -2};
          case 8:
            if (input_type == type_t::float64)
            {
              break;
            }
            // wrps_2.lbi_7.ipt_88.lbs_-2.bis_-2 ()  1.032518  0.993770  1.029765  1.046025
            return ScanLookaheadPolicy{2, 88 - 1, 7, -2};
          case 16:
            // wrps_2.lbi_8.ipt_40.lbs_-1.bis_2 ()  0.997  1.012  1.088  1.116  1.122
            return ScanLookaheadPolicy{2, 40 - 1, 8, -1};
          default:
            break;
        }
      }
    }
    if (cc >= ::cuda::compute_capability{10, 0})
    {
      // tunings from cub/benchmarks/bench/scan/exclusive/sum.lookahead.cu
      if (accum_is_primitive_or_trivially_copy_constructible)
      {
        switch (input_value_size)
        {
          case 1:
            // wrps_4.lbi_8.ipt_160 ()  1.264254  1.264254  1.264254  1.264254
            return ScanLookaheadPolicy{4, 160 - 4, 8};
            // TODO(gonidelis): we found this tuning but it regressed:
            // wrps_3.lbi_4.ipt_96 ()  1.454824  1.247212  1.450590  1.560418
            // return ScanLookaheadPolicy{3, 96 - 1, 4};
          case 2:
            // TODO(gonidelis): we found this tuning but it regresses large problems, we should revisit this
            // // wrps_4.lbi_2.ipt_96 ()  1.082511  0.929516  1.091523  1.264033
            // return ScanLookaheadPolicy{4, 96 - 1, 2};
            // clang-format off
            //|   I16   |      I64      |      2^16      |  17.304 us |       1.07% |  15.244 us |       0.77% |    -2.060 us | -11.91% |   FAST   |
            //|   I16   |      I64      |      2^20      |  19.466 us |       1.21% |  17.266 us |       2.93% |    -2.200 us | -11.30% |   FAST   |
            //|   I16   |      I64      |      2^24      |  39.565 us |       2.46% |  35.835 us |       4.25% |    -3.730 us |  -9.43% |   FAST   |
            //|   I16   |      I64      |      2^28      | 224.318 us |       0.37% | 233.381 us |       0.46% |     9.063 us |   4.04% |   SLOW   |
            //|   I16   |      I64      |      2^32      |   3.238 ms |       0.53% |   3.429 ms |       0.53% |   191.299 us |   5.91% |   SLOW   |
            // clang-format on
            // wrps_6.lbi_2.ipt_96 ()  1.167633  1.167633  1.167633  1.167633
            return ScanLookaheadPolicy{6, 96 - 2, 2};
          case 4:
            if (input_type == type_t::float32)
            {
              // wrps_4.lbi_3.ipt_88 ()  1.047200  1.002119  1.042654  1.081102
              return ScanLookaheadPolicy{4, 88 - 1, 3};
            }
            // wrps_4.lbi_3.ipt_80 ()  1.019078  0.999708  1.017346  1.052592
            // retuned for the store-squad scan kernel:
            // wrps_4.lbi_7.ipt_64.lbs_-2 ()  1.011009  0.994440  1.010186  1.061934 (score relative to the tuning
            // above)
            return ScanLookaheadPolicy{4, 64 - 1, 7, -2};
          case 8:
            if (input_type == type_t::int64)
            {
              // retuned for the scan squad kernel (mean score 1.059, min 1.047, max 1.080 relative to the tuning
              // below): wrps_4.lbi_5.ipt_32.lbs_2. This regresses double and complex<float>, so only use it for int64.
              return ScanLookaheadPolicy{4, 32 - 1, 5, 2};
            }
            // wrps_2.lbi_5.ipt_88 ()  1.085781   1.0  1.079245  1.103545
            // wrps_2.lbi_7.ipt_88.lbs_-2 ()  1.011922  0.997768  1.010818  1.039350 (score relative to the tuning
            // above)
            return ScanLookaheadPolicy{2, 88 - 1, 7, -2};
          case 16:
            // wrps_5.lbi_8.ipt_16 ()  1.159883  1.000000  1.143709  1.275821
            // retuned for larger tiles, which amortize the cost per tile of exchanging tile aggregates that do not fit
            // into a 16 byte atomic: wrps_3.lbi_8.ipt_30
            return ScanLookaheadPolicy{3, 30 - 1, 8};
            // TODO(bgruber): tune for more data types
          default:
            break;
        }
      }

      return get_sm100_fallback_lookahead_policy();
    }
    if (cc >= ::cuda::compute_capability{9, 0} && (require_stable_reduction_order || is_deferred))
    {
      // TODO(srinivasyadav18): tune for Hopper, using Blackwell default tunings for now.
      return get_sm100_fallback_lookahead_policy();
    }
    return {};
  }

  _CCCL_HOST_DEVICE_API constexpr bool can_use_lookahead(
    [[maybe_unused]] ::cuda::compute_capability cc, [[maybe_unused]] const ScanLookaheadPolicy& lookahead_policy) const
  {
    // We need `cuda::std::is_constant_evaluated` for the compile-time SMEM computation. And we need PTX ISA 8.6.
    // MSVC + nvcc < 13.1 just fails to compile `cub.test.device.scan.lid_1.types_0` with `Internal error` and nothing
    // else.
    // The macro `CCCL_DISABLE_WARPSPEED_SCAN` will be left in as a kill-switch for users in case they find any bugs
    // after we shipped the implementation. TODO(bgruber): remove CCCL_DISABLE_WARPSPEED_SCAN in CCCL 4.0
#if __cccl_ptx_isa < 860 || !defined(_CCCL_BUILTIN_IS_CONSTANT_EVALUATED) \
  || ((_CCCL_COMPILER(MSVC) && _CCCL_CUDA_COMPILER(NVCC, <, 13, 1))) || defined(CCCL_DISABLE_WARPSPEED_SCAN)
    return false;
#else
#  if _CCCL_CUDACC_BELOW(13, 4)
    if (cc == ::cuda::compute_capability{12, 0})
    {
      // Unfortunately, there seems to be a codegen bug in nvcc when targeting GB20x GPUs (sm120), so let's disable
      // lookahead scan until this is resolved. See: https://github.com/NVIDIA/cccl/issues/8528
      return false;
    }
#  endif // _CCCL_CUDACC_BELOW(13, 4)

    if (!input_contiguous || !output_contiguous || !input_trivially_copyable || !output_trivially_copyable
        || !output_default_constructible)
    {
      return false;
    }

    return _CUB::detail::scan::smem_for_stages(
             lookahead_policy,
             /* num_stages */ 1,
             input_value_size,
             input_value_alignment,
             output_value_alignment,
             accum_size,
             accum_alignment)
        <= static_cast<int>(max_smem_per_block);
#endif
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto get_lookback_scan_policy(::cuda::compute_capability cc) const
    -> ScanPolicy
  {
    const primitive_accum primitive_accum_t =
      accum_type != type_t::other && accum_type != type_t::int128 ? primitive_accum::yes : primitive_accum::no;
    const primitive_op primitive_op_t = operation_t != op_kind_t::other ? primitive_op::yes : primitive_op::no;

    const bool large_values = accum_size > 128;
    const BlockLoadAlgorithm scan_transposed_load =
      large_values ? BLOCK_LOAD_WARP_TRANSPOSE_TIMESLICED : BLOCK_LOAD_WARP_TRANSPOSE;
    const BlockStoreAlgorithm scan_transposed_store =
      large_values ? BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED : BLOCK_STORE_WARP_TRANSPOSE;
    const auto default_delay =
      _CUB::detail::default_delay_constructor_policy(accum_is_primitive_or_trivially_copy_constructible);

    if (cc >= ::cuda::compute_capability{10, 0})
    {
      if (operation_t == op_kind_t::plus && primitive_accum_t == primitive_accum::yes)
      {
        if (offset_size == 4)
        {
          switch (input_value_size)
          {
            case 1:
              // ipt_18.tpb_512.ns_768.dcid_7.l2w_820.trp_1.ld_0 1.188818  1.005682  1.173041  1.305288
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                512,
                18,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::exponential_backon, 768, 820});
            case 2:
              // ipt_13.tpb_512.ns_1384.dcid_7.l2w_720.trp_1.ld_0 1.128443  1.002841  1.119688  1.307692
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                512,
                13,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::exponential_backon, 1384, 720});
            case 4:
              // ipt_22.tpb_384.ns_1904.dcid_6.l2w_830.trp_1.ld_0 1.148442  0.997167  1.139902  1.462651
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                384,
                22,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::exponential_backon_jitter, 1904, 830});
            case 8:
              // ipt_23.tpb_416.ns_772.dcid_5.l2w_710.trp_1.ld_0 1.089468  1.015581  1.085630  1.264583
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                416,
                23,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::exponential_backon_jitter_window, 772, 710});
            default:
              break;
          }
        }
        else if (offset_size == 8)
        {
          switch (input_value_size)
          {
            case 1:
              // ipt_14.tpb_384.ns_228.dcid_7.l2w_775.trp_1.ld_1 1.107210  1.000000  1.100637  1.307692
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                384,
                14,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_CA,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::exponential_backon, 228, 775});
            case 2:
              // todo(gonidelis): Regresses for large inputs. Find better tuning.
              // ipt_13.tpb_288.ns_1520.dcid_5.l2w_895.trp_1.ld_1 1.080934  0.983509  1.077724  1.305288
              break;
            case 4:
              // ipt_19.tpb_416.ns_956.dcid_7.l2w_550.trp_1.ld_1 1.146142  0.994350  1.137459  1.455636
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                416,
                19,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_CA,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::exponential_backon, 956, 550});
            case 8:
              if (accum_type == type_t::float64)
              {
                break;
              }
              // ipt_22.tpb_320.ns_328.dcid_2.l2w_965.trp_1.ld_0 1.080133  1.000000  1.075577  1.248963
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                320,
                22,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::exponential_backoff, 328, 965});
            default:
              break;
          }
        }
      }
    }

    if (cc >= ::cuda::compute_capability{9, 0})
    {
      if (primitive_op_t == primitive_op::yes)
      {
        if (primitive_accum_t == primitive_accum::yes)
        {
          switch (accum_size)
          {
            case 1:
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                192,
                22,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 168, 1140});
            case 2:
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                512,
                12,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 376, 1125});
            case 4:
              if (accum_type == type_t::float32)
              {
                return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                  128,
                  24,
                  accum_size,
                  BLOCK_LOAD_WARP_TRANSPOSE,
                  LOAD_DEFAULT,
                  BLOCK_STORE_WARP_TRANSPOSE,
                  BLOCK_SCAN_WARP_SCANS,
                  LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 688, 1140});
              }
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                128,
                24,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 648, 1245});
            case 8:
              if (accum_type == type_t::float64)
              {
                return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                  224,
                  24,
                  accum_size,
                  BLOCK_LOAD_WARP_TRANSPOSE,
                  LOAD_DEFAULT,
                  BLOCK_STORE_WARP_TRANSPOSE,
                  BLOCK_SCAN_WARP_SCANS,
                  LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 576, 1215});
              }
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                224,
                24,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 632, 1290});
            default:
              break;
          }
        }

#if _CCCL_HAS_INT128()
        if (primitive_accum_t == primitive_accum::no && accum_size == 16
            && (accum_type == type_t::int128 || accum_type == type_t::uint128))
        {
          return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
            576,
            21,
            accum_size,
            BLOCK_LOAD_WARP_TRANSPOSE,
            LOAD_DEFAULT,
            BLOCK_STORE_WARP_TRANSPOSE,
            BLOCK_SCAN_WARP_SCANS,
            LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 860, 630});
        }
#endif
      }
    }

    // Keep sm_86 aligned with legacy policy_hub behavior: policy_hub resets to default policy for 86.
    if (cc >= ::cuda::compute_capability{8, 6})
    {
      return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
        128,
        15,
        accum_size,
        scan_transposed_load,
        LOAD_DEFAULT,
        scan_transposed_store,
        BLOCK_SCAN_WARP_SCANS,
        default_delay);
    }

    if (cc >= ::cuda::compute_capability{8, 0})
    {
      // separate tunings for deferred lookback scan
      if (is_deferred && operation_t == op_kind_t::plus)
      {
        switch (accum_type)
        {
          case type_t::int32:
            return ScanPolicy{
              ScanAlgorithm::lookback,
              ScanLookbackPolicy{
                256,
                22,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 268, 1180}},
              ScanLookaheadPolicy{}};
          case type_t::float32:
            return ScanPolicy{
              ScanAlgorithm::lookback,
              ScanLookbackPolicy{
                256,
                20,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 724, 1050}},
              ScanLookaheadPolicy{}};
          case type_t::int64:
            return ScanPolicy{
              ScanAlgorithm::lookback,
              ScanLookbackPolicy{
                256,
                16,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 716, 785}},
              ScanLookaheadPolicy{}};
          case type_t::float64:
            return ScanPolicy{
              ScanAlgorithm::lookback,
              ScanLookbackPolicy{
                256,
                17,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 388, 1100}},
              ScanLookaheadPolicy{}};
          default:
            break;
        }
      }

      if (primitive_op_t == primitive_op::yes)
      {
        if (primitive_accum_t == primitive_accum::yes)
        {
          switch (accum_size)
          {
            case 1:
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                320,
                14,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 368, 725});
            case 2:
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                352,
                16,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 488, 1040});
            case 4:
              if (accum_type == type_t::float32)
              {
                return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                  288,
                  8,
                  accum_size,
                  BLOCK_LOAD_WARP_TRANSPOSE,
                  LOAD_DEFAULT,
                  BLOCK_STORE_WARP_TRANSPOSE,
                  BLOCK_SCAN_WARP_SCANS,
                  LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 724, 1050});
              }
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                320,
                12,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 268, 1180});
            case 8:
              if (accum_type == type_t::float64)
              {
                return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                  384,
                  12,
                  accum_size,
                  BLOCK_LOAD_WARP_TRANSPOSE,
                  LOAD_DEFAULT,
                  BLOCK_STORE_WARP_TRANSPOSE,
                  BLOCK_SCAN_WARP_SCANS,
                  LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 388, 1100});
              }
              return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
                288,
                22,
                accum_size,
                BLOCK_LOAD_WARP_TRANSPOSE,
                LOAD_DEFAULT,
                BLOCK_STORE_WARP_TRANSPOSE,
                BLOCK_SCAN_WARP_SCANS,
                LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 716, 785});
            default:
              break;
          }
        }

#if _CCCL_HAS_INT128()
        if (primitive_accum_t == primitive_accum::no && accum_size == 16
            && (accum_type == type_t::int128 || accum_type == type_t::uint128))
        {
          return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
            640,
            24,
            accum_size,
            BLOCK_LOAD_DIRECT,
            LOAD_DEFAULT,
            BLOCK_STORE_DIRECT,
            BLOCK_SCAN_WARP_SCANS,
            LookbackDelayPolicy{LookbackDelayAlgorithm::no_delay, 0, 1200});
        }
#endif
      }
    }

    if (cc >= ::cuda::compute_capability{7, 5})
    {
      if (operation_t == op_kind_t::plus && primitive_accum_t == primitive_accum::yes && offset_size == 8
          && input_value_size == 4)
      {
        // ipt_7.tpb_128.ns_628.dcid_1.l2w_520.trp_1.ld_0
        return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
          128,
          7,
          accum_size,
          BLOCK_LOAD_WARP_TRANSPOSE,
          LOAD_DEFAULT,
          BLOCK_STORE_WARP_TRANSPOSE,
          BLOCK_SCAN_WARP_SCANS,
          LookbackDelayPolicy{LookbackDelayAlgorithm::fixed_delay, 628, 520});
      }

      return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
        128,
        15,
        accum_size,
        scan_transposed_load,
        LOAD_DEFAULT,
        scan_transposed_store,
        BLOCK_SCAN_WARP_SCANS,
        default_delay);
    }

    if (cc >= ::cuda::compute_capability{6, 0})
    {
      return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
        128,
        15,
        accum_size,
        scan_transposed_load,
        LOAD_DEFAULT,
        scan_transposed_store,
        BLOCK_SCAN_WARP_SCANS,
        default_delay);
    }

    return _CUB::detail::scan::make_mem_scaled_lookback_scan_policy(
      128,
      12,
      accum_size,
      BLOCK_LOAD_DIRECT,
      LOAD_CA,
      BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED,
      BLOCK_SCAN_RAKING,
      default_delay);
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> ScanPolicy
  {
    // Try lookahead first, then fall back to lookback.
    // For stable reduction order (fp + plus), lookahead can only be used on sm_90+. Older arches fall back to classic
    // lookback stable reduction order implementation below.
    if (!require_stable_reduction_order || cc >= ::cuda::compute_capability{9, 0})
    {
      auto lookahead_policy_opt = get_lookahead_policy(cc);
      if (lookahead_policy_opt && can_use_lookahead(cc, *lookahead_policy_opt))
      {
#if _CCCL_COMPILER(NVHPC)
        // need to reduce the number of threads to <= 256, so each thread can use up to 255 registers. This avoids an
        // error in ptxas, see also: https://github.com/NVIDIA/cccl/issues/7700 and
        // https://github.com/NVIDIA/cccl/issues/9208. This probably degrades performance a lot. We should revert this
        // once nvhpc can properly inline a function again.
        lookahead_policy_opt->reduce_and_scan_warps = 2;
#endif // _CCCL_COMPILER(NVHPC)

        // 2 byte items unpack from words at no extra cost. 1 byte items only do if the operator does not need them
        // sign or zero extended.
        if (input_value_size == 2 || (input_value_size == 1 && operation_t == op_kind_t::plus))
        {
          lookahead_policy_opt->__smem_load = __smem_access::words;
        }

        return {ScanAlgorithm::lookahead, get_lookback_scan_policy(cc).lookback, *lookahead_policy_opt};
      }
    }

    return get_lookback_scan_policy(cc);
  }
};

#if _CCCL_HAS_CONCEPTS()
static_assert(scan_policy_selector<policy_selector>);
#endif // _CCCL_HAS_CONCEPTS()

// The lookahead scan copies the memory behind the input and output iterators through shared memory. An iterator adaptor
// that unwraps to a pointer (e.g. a transform_iterator or transform_output_iterator over a pointer) is copied as the
// elements it adapts, and the elements are read or written through the adaptor, rebound onto registers.
template <typename It>
inline constexpr bool is_contiguous_or_can_unwrap =
  THRUST_NS_QUALIFIER::is_contiguous_iterator_v<It> || ::cuda::__iter_can_unwrap<It>;

// The type of the elements copied through shared memory for an input or output iterator
template <typename It>
using copied_value_t = ::cuda::std::
  conditional_t<::cuda::__iter_can_unwrap<It>, it_value_t<::cuda::__unwrapped_iterator_t<It>>, it_value_t<It>>;

// stateless version which can be passed to kernels
template <typename InputIteratorT,
          typename OutputIteratorT,
          typename AccumT,
          typename OffsetT,
          typename ScanOpT,
          bool StableReductionOrder = false,
          bool IsDeferred           = false>
struct policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> ScanPolicy
  {
    if constexpr (::cuda::__iter_can_unwrap<InputIteratorT> || ::cuda::__iter_can_unwrap<OutputIteratorT>)
    {
      // Iterator adaptors over a pointer can take the lookahead scan, which copies the adapted elements. Any other
      // algorithm reads and writes through the adaptors and is tuned for their value types.
      using unwrapped_output_t =
        ::cuda::std::conditional_t<::cuda::__iter_can_unwrap<OutputIteratorT>,
                                   ::cuda::__unwrapped_iterator_t<OutputIteratorT>,
                                   OutputIteratorT>;
      const ScanPolicy unwrapped_policy =
        select<copied_value_t<InputIteratorT>, non_void_value_t<unwrapped_output_t, AccumT>>(
          cc, is_contiguous_or_can_unwrap<InputIteratorT>, is_contiguous_or_can_unwrap<OutputIteratorT>);
      if (unwrapped_policy.algorithm == ScanAlgorithm::lookahead)
      {
        return unwrapped_policy;
      }
    }
    return select<it_value_t<InputIteratorT>, non_void_value_t<OutputIteratorT, AccumT>>(
      cc,
      THRUST_NS_QUALIFIER::is_contiguous_iterator_v<InputIteratorT>,
      THRUST_NS_QUALIFIER::is_contiguous_iterator_v<OutputIteratorT>);
  }

private:
  template <typename InputValueT, typename OutputValueT>
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr auto
  select(::cuda::compute_capability cc, bool input_contiguous, bool output_contiguous) -> ScanPolicy
  {
    constexpr bool accum_is_primitive_or_trivially_copy_constructible =
      is_primitive<AccumT>::value || ::cuda::std::is_trivially_copy_constructible_v<AccumT>;

    const auto policies = policy_selector{
      int{sizeof(InputValueT)},
      int{alignof(InputValueT)},
      int{sizeof(OutputValueT)},
      int{alignof(OutputValueT)},
      int{sizeof(AccumT)},
      int{alignof(AccumT)},
      int{sizeof(OffsetT)},
      classify_type<InputValueT>,
      classify_type<AccumT>,
      classify_op<ScanOpT>,
      input_contiguous,
      output_contiguous,
      ::cuda::is_trivially_copyable_v<InputValueT>,
      ::cuda::is_trivially_copyable_v<OutputValueT>,
      ::cuda::std::is_default_constructible_v<OutputValueT>,
      accum_is_primitive_or_trivially_copy_constructible,
      StableReductionOrder,
      IsDeferred};
    return policies(cc);
  }
};
} // namespace detail::scan

CUB_NAMESPACE_END
