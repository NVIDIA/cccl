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

#include <cub/agent/agent_scan_by_key.cuh>
#include <cub/agent/single_pass_scan_operators.cuh>
#include <cub/block/block_load.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_store.cuh>
#include <cub/detail/chained_policy.cuh>
#include <cub/detail/delay_constructor.cuh>
#include <cub/detail/it_traits.cuh>
#include <cub/detail/numeric_traits.cuh>
#include <cub/detail/policy_selector_concept.cuh>
#include <cub/device/dispatch/tuning/common.cuh>
#include <cub/thread/thread_load.cuh>
#include <cub/thread/thread_operators.cuh>
#include <cub/util_math.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__device/compute_capability.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__concepts/same_as.h>
#include <cuda/std/__fwd/format.h>
#include <cuda/std/__host_stdlib/iosfwd>

CUB_NAMESPACE_BEGIN

//! The lookback tuning policy for all ByKey algorithms in @ref DeviceScan.
struct ScanByKeyLookbackPolicy
{
  int threads_per_block; //!< Number of threads in a CUDA block
  int items_per_thread; //!< Number of items processed per thread
  BlockLoadAlgorithm load_algorithm; //!< The @ref BlockLoadAlgorithm used for loading items from global memory
  CacheLoadModifier load_modifier; //!< The @ref CacheLoadModifier used for loading items from global memory
  BlockStoreAlgorithm store_algorithm; //!< The @ref BlockStoreAlgorithm used for storing items to global memory
  BlockScanAlgorithm scan_algorithm; //!< The @ref BlockScanAlgorithm used for scanning within a thread block
  LookbackDelayPolicy lookback_delay; //!< The policy configuring the delay used in decoupled lookback

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const ScanByKeyLookbackPolicy& lhs, const ScanByKeyLookbackPolicy& rhs) noexcept
  {
    return lhs.threads_per_block == rhs.threads_per_block && lhs.items_per_thread == rhs.items_per_thread
        && lhs.load_algorithm == rhs.load_algorithm && lhs.load_modifier == rhs.load_modifier
        && lhs.store_algorithm == rhs.store_algorithm && lhs.scan_algorithm == rhs.scan_algorithm
        && lhs.lookback_delay == rhs.lookback_delay;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const ScanByKeyLookbackPolicy& lhs, const ScanByKeyLookbackPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const ScanByKeyLookbackPolicy& p)
  {
    return os
        << "ScanByKeyLookbackPolicy { .threads_per_block = " << p.threads_per_block
        << ", .items_per_thread = " << p.items_per_thread << ", .load_algorithm = " << p.load_algorithm
        << ", .load_modifier = " << p.load_modifier << ", .store_algorithm = " << p.store_algorithm
        << ", .scan_algorithm = " << p.scan_algorithm << ", .lookback_delay = " << p.lookback_delay << " }";
  }
#endif // _CCCL_HOSTED()
};

//! The algorithm used by the @ref cub::ScanByKeyPolicy "ScanByKeyPolicy".
enum class ScanByKeyAlgorithm
{
  lookback
};

#if _CCCL_HOSTED()
namespace detail
{
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const char* to_string(ScanByKeyAlgorithm algo) noexcept
{
  switch (algo)
  {
    case ScanByKeyAlgorithm::lookback:
      return "ScanByKeyAlgorithm::lookback";
  }
  return "<unknown ScanByKeyAlgorithm>";
}
} // namespace detail

template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, ScanByKeyAlgorithm algo)
{
  return os << _CUB::detail::to_string(algo);
}
#endif // _CCCL_HOSTED()

CUB_NAMESPACE_END

#if __cpp_lib_format >= 201907L && !defined(_CCCL_DOXYGEN_INVOKED)
template <::cuda::std::same_as<char> CharT>
struct std::formatter<_CUB::ScanByKeyAlgorithm, CharT> : formatter<const CharT*, CharT>
{
  template <class FmtCtx>
  _CCCL_HOST_API auto format(const _CUB::ScanByKeyAlgorithm& algo, FmtCtx& ctx) const
  {
    return formatter<const CharT*, CharT>::format(_CUB::detail::to_string(algo), ctx);
  }
};
#endif // __cpp_lib_format >= 201907L && !defined(_CCCL_DOXYGEN_INVOKED)

CUB_NAMESPACE_BEGIN

//! The tuning policy for all ByKey algorithms in @ref DeviceScan.
struct ScanByKeyPolicy
{
  ScanByKeyAlgorithm algorithm; //!< The scan-by-key algorithm to use
  ScanByKeyLookbackPolicy lookback; //!< The policy for the scan-by-key algorithm based on decoupled-lookback. Only used
                                    //!< when @p algorithm is @lookback.

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const ScanByKeyPolicy& lhs, const ScanByKeyPolicy& rhs) noexcept
  {
    return lhs.algorithm == rhs.algorithm && lhs.lookback == rhs.lookback;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const ScanByKeyPolicy& lhs, const ScanByKeyPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const ScanByKeyPolicy& p)
  {
    return os << "ScanByKeyPolicy { .algorithm = " << p.algorithm << ", .lookback = " << p.lookback << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail::scan_by_key
{
enum class primitive_accum
{
  no,
  yes
};
enum class primitive_op
{
  no,
  yes
};
enum class val_size
{
  _1,
  _2,
  _4,
  _8,
  _16,
  unknown
};
enum class key_size
{
  _1,
  _2,
  _4,
  _8,
  _16,
  unknown
};

template <class AccumT>
_CCCL_HOST_API constexpr primitive_accum is_primitive_accum()
{
  return is_primitive<AccumT>::value ? primitive_accum::yes : primitive_accum::no;
}

template <class ScanOpT>
_CCCL_HOST_API constexpr primitive_op is_primitive_op()
{
  return basic_binary_op_v<ScanOpT> ? primitive_op::yes : primitive_op::no;
}

template <class ValueT>
_CCCL_HOST_API constexpr val_size classify_val_size()
{
  return sizeof(ValueT) == 1 ? val_size::_1
       : sizeof(ValueT) == 2 ? val_size::_2
       : sizeof(ValueT) == 4 ? val_size::_4
       : sizeof(ValueT) == 8 ? val_size::_8
       : sizeof(ValueT) == 16
         ? val_size::_16
         : val_size::unknown;
}

template <class KeyT>
_CCCL_HOST_API constexpr key_size classify_key_size()
{
  return sizeof(KeyT) == 1 ? key_size::_1
       : sizeof(KeyT) == 2 ? key_size::_2
       : sizeof(KeyT) == 4 ? key_size::_4
       : sizeof(KeyT) == 8 ? key_size::_8
       : sizeof(KeyT) == 16
         ? key_size::_16
         : key_size::unknown;
}

template <class KeyT,
          class ValueT,
          primitive_op PrimitiveOp,
          key_size KeySize                     = _CUB::detail::scan_by_key::classify_key_size<KeyT>(),
          val_size ValueSize                   = _CUB::detail::scan_by_key::classify_val_size<ValueT>(),
          primitive_accum PrimitiveAccumulator = _CUB::detail::scan_by_key::is_primitive_accum<ValueT>()>
struct sm80_tuning;

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 12;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_DIRECT;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_DIRECT;
  using delay_constructor                              = no_delay_constructor_t<795>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 288;
  static constexpr int items                           = 12;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<825>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 15;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<640>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 192;
  static constexpr int items                           = 10;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<124, 1040>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_1, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 19;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1095>;
};

template <class KeyT>
struct sm80_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_1, val_size::_16, primitive_accum::no>
    : sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_1, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 8;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_DIRECT;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_DIRECT;
  using delay_constructor                              = no_delay_constructor_t<1070>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 320;
  static constexpr int items                           = 14;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<625>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 15;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1055>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 160;
  static constexpr int items                           = 17;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<160, 695>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_2, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 160;
  static constexpr int items                           = 14;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1105>;
};

template <class KeyT>
struct sm80_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_2, val_size::_16, primitive_accum::no>
    : sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_2, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 12;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_DIRECT;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_DIRECT;
  using delay_constructor                              = no_delay_constructor_t<1130>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 12;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1130>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 15;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1140>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 9;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<888, 635>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_4, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 17;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1100>;
};

template <class KeyT>
struct sm80_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_4, val_size::_16, primitive_accum::no>
    : sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_4, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 11;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1120>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 10;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1115>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 224;
  static constexpr int items                           = 13;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<24, 1060>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 224;
  static constexpr int items                           = 10;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1160>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_8, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 320;
  static constexpr int items                           = 8;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<220>;
};

template <class KeyT>
struct sm80_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_8, val_size::_16, primitive_accum::no>
    : sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_8, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_16, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 192;
  static constexpr int items                           = 7;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<144, 1120>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_16, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 192;
  static constexpr int items                           = 7;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<364, 780>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_16, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 7;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1170>;
};

template <class KeyT, class ValueT>
struct sm80_tuning<KeyT, ValueT, primitive_op::yes, key_size::_16, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 15;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1030>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_16, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 15;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1160>;
};

template <class KeyT>
struct sm80_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_16, val_size::_16, primitive_accum::no>
    : sm80_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_16, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT,
          class ValueT,
          primitive_op PrimitiveOp,
          key_size KeySize                     = _CUB::detail::scan_by_key::classify_key_size<KeyT>(),
          val_size ValueSize                   = _CUB::detail::scan_by_key::classify_val_size<ValueT>(),
          primitive_accum PrimitiveAccumulator = _CUB::detail::scan_by_key::is_primitive_accum<ValueT>()>
struct sm90_tuning;

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 12;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_DIRECT;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_DIRECT;
  using delay_constructor                              = no_delay_constructor_t<650>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 16;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<124, 995>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 15;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<488, 545>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 224;
  static constexpr int items                           = 10;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<488, 1070>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_1, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 23;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<936, 1105>;
};

template <class KeyT>
struct sm90_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_1, val_size::_16, primitive_accum::no>
    : sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_1, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 12;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_DIRECT;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_DIRECT;
  using delay_constructor                              = fixed_delay_constructor_t<136, 785>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 20;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<445>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 22;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<312, 865>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 224;
  static constexpr int items                           = 10;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<352, 1170>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_2, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 23;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<504, 1190>;
};

template <class KeyT>
struct sm90_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_2, val_size::_16, primitive_accum::no>
    : sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_2, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 12;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_DIRECT;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_DIRECT;
  using delay_constructor                              = no_delay_constructor_t<850>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 14;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<128, 965>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 288;
  static constexpr int items                           = 14;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<700, 1005>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 224;
  static constexpr int items                           = 14;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<556, 1195>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_4, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 23;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<512, 1030>;
};

template <class KeyT>
struct sm90_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_4, val_size::_16, primitive_accum::no>
    : sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_4, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 12;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_DIRECT;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_DIRECT;
  using delay_constructor                              = fixed_delay_constructor_t<504, 1010>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 224;
  static constexpr int items                           = 10;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<420, 970>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 192;
  static constexpr int items                           = 10;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<500, 1125>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 224;
  static constexpr int items                           = 11;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<600, 930>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_8, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 192;
  static constexpr int items                           = 15;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<364, 1085>;
};

template <class KeyT>
struct sm90_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_8, val_size::_16, primitive_accum::no>
    : sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_8, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_16, val_size::_1, primitive_accum::yes>
{
  static constexpr int threads                         = 192;
  static constexpr int items                           = 7;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<500, 975>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_16, val_size::_2, primitive_accum::yes>
{
  static constexpr int threads                         = 224;
  static constexpr int items                           = 10;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<164, 1075>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_16, val_size::_4, primitive_accum::yes>
{
  static constexpr int threads                         = 256;
  static constexpr int items                           = 9;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<268, 1120>;
};

template <class KeyT, class ValueT>
struct sm90_tuning<KeyT, ValueT, primitive_op::yes, key_size::_16, val_size::_8, primitive_accum::yes>
{
  static constexpr int threads                         = 192;
  static constexpr int items                           = 9;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<320, 1200>;
};

#if _CCCL_HAS_INT128()
template <class KeyT>
struct sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_16, val_size::_16, primitive_accum::no>
{
  static constexpr int threads                         = 128;
  static constexpr int items                           = 23;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<364, 1050>;
};

template <class KeyT>
struct sm90_tuning<KeyT, __uint128_t, primitive_op::yes, key_size::_16, val_size::_16, primitive_accum::no>
    : sm90_tuning<KeyT, __int128_t, primitive_op::yes, key_size::_16, val_size::_16, primitive_accum::no>
{};
#endif

template <class KeyT,
          class ValueT,
          primitive_op PrimitiveOp,
          key_size KeySize                     = _CUB::detail::scan_by_key::classify_key_size<KeyT>(),
          val_size ValueSize                   = _CUB::detail::scan_by_key::classify_val_size<ValueT>(),
          primitive_accum PrimitiveAccumulator = _CUB::detail::scan_by_key::is_primitive_accum<ValueT>()>
struct sm100_tuning;

// key_size = 8 bits
template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_1, primitive_accum::yes>
{
  // ipt_13.tpb_288.ns_420.dcid_0.l2w_745.trp_1.ld_0 1.030222  0.998162  1.027506  1.068348
  static constexpr int items                           = 13;
  static constexpr int threads                         = 288;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<745>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_2, primitive_accum::yes>
{
  // ipt_13.tpb_288.ns_388.dcid_1.l2w_570.trp_1.ld_0 1.228612   1.0  1.216841  1.416167
  static constexpr int items                           = 13;
  static constexpr int threads                         = 288;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<388, 570>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_4, primitive_accum::yes>
{
  // ipt_19.tpb_224.ns_1028.dcid_5.l2w_910.trp_1.ld_1 1.163440   1.0  1.146400  1.260684
  static constexpr int items                           = 19;
  static constexpr int threads                         = 224;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = exponential_backon_jitter_window_constructor_t<1028, 910>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_1, val_size::_8, primitive_accum::yes>
{
  // ipt_18.tpb_192.ns_432.dcid_1.l2w_1035.trp_1.ld_1 1.177638  0.985417  1.157164  1.296477
  static constexpr int items                           = 18;
  static constexpr int threads                         = 192;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<432, 1035>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

// key_size = 16 bits
template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_1, primitive_accum::yes>
{
  // ipt_12.tpb_384.ns_1900.dcid_0.l2w_840.trp_1.ld_0 1.010828  0.985782  1.007993  1.048859
  static constexpr int items                           = 12;
  static constexpr int threads                         = 384;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1900>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_2, primitive_accum::yes>
{
  // ipt_14.tpb_160.ns_1736.dcid_7.l2w_170.trp_1.ld_0 1.095207  1.065061  1.100302  1.142857
  static constexpr int items                           = 14;
  static constexpr int threads                         = 160;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = exponential_backon_constructor_t<1736, 170>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_4, primitive_accum::yes>
{
  // ipt_14.tpb_160.ns_336.dcid_1.l2w_805.trp_1.ld_0 1.119313  1.095238  1.122013  1.148681
  static constexpr int items                           = 14;
  static constexpr int threads                         = 160;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = fixed_delay_constructor_t<336, 805>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_2, val_size::_8, primitive_accum::yes>
{
  static constexpr int items                           = 13;
  static constexpr int threads                         = 224;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = exponential_backoff_constructor_t<348, 735>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

// key_size = 32 bits
template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_1, primitive_accum::yes>
{
  // todo(gonidlelis): Significant regression. Search more workloads.
  // ipt_20.tpb_224.ns_1436.dcid_7.l2w_155.trp_1.ld_1 1.135878  0.866667  1.106600  1.339708
  static constexpr int items                           = 20;
  static constexpr int threads                         = 224;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = exponential_backon_constructor_t<1436, 155>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_2, primitive_accum::yes>
{
  // ipt_13.tpb_288.ns_620.dcid_7.l2w_925.trp_1.ld_2 1.050929  1.000000  1.047178  1.115809
  static constexpr int items                           = 13;
  static constexpr int threads                         = 288;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = exponential_backon_constructor_t<620, 925>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_4, primitive_accum::yes>
{
  // ipt_20.tpb_224.ns_1856.dcid_5.l2w_280.trp_1.ld_1 1.247248  1.000000  1.220196  1.446328
  static constexpr int items                           = 20;
  static constexpr int threads                         = 224;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = exponential_backon_jitter_window_constructor_t<1856, 280>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_4, val_size::_8, primitive_accum::yes>
{
  // ipt_14.tpb_224.ns_464.dcid_2.l2w_680.trp_1.ld_1 1.070831  1.002088  1.064736  1.105437
  static constexpr int items                           = 14;
  static constexpr int threads                         = 224;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = exponential_backoff_constructor_t<464, 860>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

// key_size = 64 bits
template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_1, primitive_accum::yes>
{
  // ipt_12.tpb_160.ns_532.dcid_0.l2w_850.trp_1.ld_0 1.041966  1.000000  1.037010  1.078399
  static constexpr int items                           = 12;
  static constexpr int threads                         = 160;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<532>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_2, primitive_accum::yes>
{
  // todo(gonidlelis): Significant regression. Search more workloads.
  // ipt_15.tpb_288.ns_988.dcid_7.l2w_335.trp_1.ld_0 1.064413  0.866667  1.045946  1.116803
  static constexpr int items                           = 15;
  static constexpr int threads                         = 288;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = exponential_backon_constructor_t<988, 335>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_4, primitive_accum::yes>
{
  // ipt_22.tpb_160.ns_1032.dcid_5.l2w_505.trp_1.ld_2 1.184805  1.000000  1.164843  1.338536
  static constexpr int items                           = 22;
  static constexpr int threads                         = 160;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = exponential_backon_jitter_window_constructor_t<1032, 505>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_CA;
};

template <class KeyT, class ValueT>
struct sm100_tuning<KeyT, ValueT, primitive_op::yes, key_size::_8, val_size::_8, primitive_accum::yes>
{
  // ipt_23.tpb_256.ns_1232.dcid_0.l2w_810.trp_1.ld_0 1.067631  1.000000  1.059607  1.135646
  static constexpr int items                           = 23;
  static constexpr int threads                         = 256;
  static constexpr BlockLoadAlgorithm load_algorithm   = BLOCK_LOAD_WARP_TRANSPOSE;
  static constexpr BlockStoreAlgorithm store_algorithm = BLOCK_STORE_WARP_TRANSPOSE;
  using delay_constructor                              = no_delay_constructor_t<1232>;
  static constexpr CacheLoadModifier load_modifier     = LOAD_DEFAULT;
};

template <typename KeysInputIteratorT, typename AccumT, typename ValueT, typename ScanOpT>
struct policy_hub
{
  using key_t                               = it_value_t<KeysInputIteratorT>;
  static constexpr int max_input_bytes      = static_cast<int>((::cuda::std::max) (sizeof(key_t), sizeof(AccumT)));
  static constexpr int combined_input_bytes = static_cast<int>(sizeof(key_t) + sizeof(AccumT));

  struct Policy500 : detail::chained_policy<500, Policy500, Policy500>
  {
    static constexpr int nominal_4b_items_per_thread = 6;
    static constexpr int items_per_thread =
      max_input_bytes <= 8 ? 6 : _CUB::Nominal4BItemsToItemsCombined(nominal_4b_items_per_thread, combined_input_bytes);

    using ScanByKeyPolicyT =
      agent_scan_by_key_policy<128,
                               items_per_thread,
                               BLOCK_LOAD_WARP_TRANSPOSE,
                               LOAD_CA,
                               BLOCK_SCAN_WARP_SCANS,
                               BLOCK_STORE_WARP_TRANSPOSE,
                               default_reduce_by_key_delay_constructor_t<AccumT, int>>;
  };

  template <CacheLoadModifier LoadModifier, typename DelayConstructurValueT>
  struct DefaultPolicy
  {
    static constexpr int nominal_4b_items_per_thread = 9;
    static constexpr int items_per_thread =
      max_input_bytes <= 8 ? 9 : _CUB::Nominal4BItemsToItemsCombined(nominal_4b_items_per_thread, combined_input_bytes);

    using ScanByKeyPolicyT =
      agent_scan_by_key_policy<256,
                               items_per_thread,
                               BLOCK_LOAD_WARP_TRANSPOSE,
                               LoadModifier,
                               BLOCK_SCAN_WARP_SCANS,
                               BLOCK_STORE_WARP_TRANSPOSE,
                               default_reduce_by_key_delay_constructor_t<DelayConstructurValueT, int>>;
  };

  // nvbug5935129: GCC-11.2 cannot directly use DefaultPolicy inside Policy520
  using DefaultPolicy520 = DefaultPolicy<LOAD_CA, AccumT>;

  struct Policy520
      : DefaultPolicy520
      , detail::chained_policy<520, Policy520, Policy500>
  {};

  // Use values from tuning if a specialization exists, otherwise pick the default
  template <typename Tuning>
  static auto select_agent_policy(int)
    -> agent_scan_by_key_policy<Tuning::threads,
                                Tuning::items,
                                Tuning::load_algorithm,
                                LOAD_DEFAULT,
                                BLOCK_SCAN_WARP_SCANS,
                                Tuning::store_algorithm,
                                typename Tuning::delay_constructor>;

  template <typename Tuning>
  // FIXME(bgruber): should we rather use `AccumT` instead of `ValueT` like the other default policies?
  static auto select_agent_policy(long) -> typename DefaultPolicy<LOAD_DEFAULT, ValueT>::ScanByKeyPolicyT;

  struct Policy800 : detail::chained_policy<800, Policy800, Policy520>
  {
    using ScanByKeyPolicyT =
      decltype(select_agent_policy<sm80_tuning<key_t, ValueT, _CUB::detail::scan_by_key::is_primitive_op<ScanOpT>()>>(
        0));
  };

  // nvbug5935129: GCC-11.2 cannot directly use DefaultPolicy inside Policy860
  using DefaultPolicy860 = DefaultPolicy<LOAD_CA, AccumT>;

  struct Policy860
      : DefaultPolicy860
      , detail::chained_policy<860, Policy860, Policy800>
  {};

  struct Policy900 : detail::chained_policy<900, Policy900, Policy860>
  {
    using ScanByKeyPolicyT =
      decltype(select_agent_policy<sm90_tuning<key_t, ValueT, _CUB::detail::scan_by_key::is_primitive_op<ScanOpT>()>>(
        0));
  };

  struct Policy1000 : detail::chained_policy<1000, Policy1000, Policy900>
  {
    // Use values from tuning if a specialization exists, otherwise pick Policy900
    template <typename Tuning>
    static auto select_agent_policy100(int)
      -> agent_scan_by_key_policy<Tuning::threads,
                                  Tuning::items,
                                  Tuning::load_algorithm,
                                  Tuning::load_modifier,
                                  BLOCK_SCAN_WARP_SCANS,
                                  Tuning::store_algorithm,
                                  typename Tuning::delay_constructor>;

    template <typename Tuning>
    // FIXME(bgruber): should we rather use `AccumT` instead of `ValueT` like the other default policies?
    static auto select_agent_policy100(long) -> typename Policy900::ScanByKeyPolicyT;

    using ScanByKeyPolicyT =
      decltype(select_agent_policy100<sm100_tuning<key_t, ValueT, _CUB::detail::scan_by_key::is_primitive_op<ScanOpT>()>>(
        0));
  };

  using MaxPolicy = Policy1000;
};

// TODO(griwes): remove in CCCL 4.0 when we drop the scan dispatcher after publishing the tuning API
template <typename ActivePolicyT>
_CCCL_HOST_DEVICE_API constexpr auto convert_policy() -> ScanByKeyPolicy
{
  using policy_t = typename ActivePolicyT::ScanByKeyPolicyT;
  return {ScanByKeyAlgorithm::lookback,
          {policy_t::BLOCK_THREADS,
           policy_t::ITEMS_PER_THREAD,
           policy_t::LOAD_ALGORITHM,
           policy_t::LOAD_MODIFIER,
           policy_t::STORE_ALGORITHM,
           policy_t::SCAN_ALGORITHM,
           lookback_delay_policy_from_type<typename policy_t::detail::delay_constructor_t>}};
}

// TODO(griwes): remove in CCCL 4.0 when we drop the scan dispatcher after publishing the tuning API
template <typename PolicyHub>
struct policy_selector_from_hub
{
  [[nodiscard]] _CCCL_DEVICE_API constexpr auto operator()(::cuda::compute_capability /*cc*/) const -> ScanByKeyPolicy
  {
    return _CUB::detail::scan_by_key::convert_policy<typename PolicyHub::MaxPolicy::ActivePolicy>();
  }
};

#if _CCCL_HAS_CONCEPTS()
template <typename T>
concept scan_by_key_policy_selector = detail::policy_selector<T, ScanByKeyPolicy>;
#endif // _CCCL_HAS_CONCEPTS()

struct policy_selector
{
  int key_size;
  int value_size;
  int accum_size;
  bool value_is_primitive;
  bool value_is_trivially_copyable;
  bool accum_is_primitive;
  bool accum_is_trivially_copyable;
  type_t key_type;
  type_t value_type;
  type_t accum_type;
  op_kind_t operation_t;

private:
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto get_lookback_policy(::cuda::compute_capability cc) const
    -> ScanByKeyLookbackPolicy
  {
    const bool value_is_primitive_or_trivially_copyable = value_is_primitive || value_is_trivially_copyable;
    const bool accum_is_primitive_or_trivially_copyable = accum_is_primitive || accum_is_trivially_copyable;
    const bool primitive_value = value_is_primitive && value_type != type_t::int128 && value_type != type_t::uint128;
    const bool primitive_op    = operation_t != op_kind_t::other;
    const int max_input_bytes  = (::cuda::std::max) (key_size, accum_size);
    const int combined_input_bytes = key_size + accum_size;

    auto default_policy =
      [&](CacheLoadModifier load_modifier,
          int delay_ctor_key_size,
          bool delay_ctor_key_is_primitive_or_trivially_copyable) -> ScanByKeyLookbackPolicy {
      const auto items_per_thread =
        max_input_bytes <= 8
          ? 9
          : _CUB::Nominal4BItemsToItemsCombined(/* nominal_4b_items_per_thread */ 9, combined_input_bytes);
      return {256,
              items_per_thread,
              BLOCK_LOAD_WARP_TRANSPOSE,
              load_modifier,
              BLOCK_STORE_WARP_TRANSPOSE,
              BLOCK_SCAN_WARP_SCANS,
              _CUB::detail::default_reduce_by_key_delay_constructor_policy(
                delay_ctor_key_size, sizeof(int), delay_ctor_key_is_primitive_or_trivially_copyable, true)};
    };

    if (cc >= ::cuda::compute_capability{10, 7} && cc < ::cuda::compute_capability{11, 0})
    {
      // tunings from cub/benchmarks/bench/scan/exclusive/by_key.cu. int32 and int64 keys were tuned with value sizes
      // 1/2/4/8/16 each; the combinations without an entry below (key size 4 with value sizes 1/16, key size 8 with
      // value sizes 2/4/16) showed no improvement during verification benchmarks. Keys of size 1, 2, and 16 bytes
      // were not tuned. Untuned shapes fall through to the sm100 tunings below.
      if (primitive_op && primitive_value)
      {
        switch (key_size)
        {
          case 4:
            switch (value_size)
            {
              case 2:
                // ipt_20.tpb_224.ns_460.dcid_0.l2w_1195.trp_1.ld_0  1.307715  1.206044  1.337792  1.636066
                return {224,
                        20,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<no_delay_constructor_t<1195>>};
              case 4:
                // ipt_20.tpb_288.ns_552.dcid_7.l2w_595.trp_1.ld_1  1.229061  1.108666  1.244334  1.371951
                return {288,
                        20,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backon_constructor_t<552, 595>>};
              case 8:
                // ipt_19.tpb_128.ns_104.dcid_1.l2w_985.trp_1.ld_1  1.228535  1.098424  1.255085  1.476489
                return {128,
                        19,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<fixed_delay_constructor_t<104, 985>>};
              default:
                break;
            }
            break;
          case 8:
            switch (value_size)
            {
              case 1:
                // ipt_13.tpb_320.ns_16.dcid_2.l2w_520.trp_1.ld_0  1.137893  1.009494  1.124837  1.226726
                return {320,
                        13,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backoff_constructor_t<16, 520>>};
              case 8:
                // ipt_17.tpb_160.ns_92.dcid_5.l2w_515.trp_1.ld_1  1.133580  1.023188  1.150020  1.300613
                return {160,
                        17,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backon_jitter_window_constructor_t<92, 515>>};
              default:
                break;
            }
            break;
          default:
            break;
        }
      }
    }
    if (cc >= ::cuda::compute_capability{10, 0})
    {
      if (primitive_op && primitive_value)
      {
        switch (key_size)
        {
          case 1:
            switch (value_size)
            {
              case 1:
                // ipt_13.tpb_288.ns_420.dcid_0.l2w_745.trp_1.ld_0 1.030222  0.998162  1.027506  1.068348
                return {288,
                        13,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<no_delay_constructor_t<745>>};
              case 2:
                // ipt_13.tpb_288.ns_388.dcid_1.l2w_570.trp_1.ld_0 1.228612   1.0  1.216841  1.416167
                return {288,
                        13,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<fixed_delay_constructor_t<388, 570>>};
              case 4:
                // ipt_19.tpb_224.ns_1028.dcid_5.l2w_910.trp_1.ld_1 1.163440   1.0  1.146400  1.260684
                return {224,
                        19,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backon_jitter_window_constructor_t<1028, 910>>};
              case 8:
                // ipt_18.tpb_192.ns_432.dcid_1.l2w_1035.trp_1.ld_1 1.177638  0.985417  1.157164  1.296477
                return {192,
                        18,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<fixed_delay_constructor_t<432, 1035>>};
              default:
                break;
            }
            break;
          case 2:
            switch (value_size)
            {
              case 1:
                // ipt_12.tpb_384.ns_1900.dcid_0.l2w_840.trp_1.ld_0 1.010828  0.985782  1.007993  1.048859
                return {384,
                        12,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<no_delay_constructor_t<1900>>};
              case 2:
                // ipt_14.tpb_160.ns_1736.dcid_7.l2w_170.trp_1.ld_0 1.095207  1.065061  1.100302  1.142857
                return {160,
                        14,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backon_constructor_t<1736, 170>>};
              case 4:
                // ipt_14.tpb_160.ns_336.dcid_1.l2w_805.trp_1.ld_0 1.119313  1.095238  1.122013  1.148681
                return {160,
                        14,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<fixed_delay_constructor_t<336, 805>>};
              case 8:
                // ipt_14.tpb_192.ns_348.dcid_2.l2w_735.trp_1.ld_1 (retuned on GB200 and RTX PRO 6000 after the guarded
                // store changed, was 13 items and 224 threads)
                return {192,
                        14,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backoff_constructor_t<348, 735>>};
              default:
                break;
            }
            break;
          case 4:
            switch (value_size)
            {
              case 1:
                // todo(gonidlelis): Significant regression. Search more workloads.
                // ipt_20.tpb_192.ns_1436.dcid_7.l2w_155.trp_1.ld_1 (retuned on RTX PRO 6000 after the guarded store
                // changed, was 224 threads)
                return {192,
                        20,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backon_constructor_t<1436, 155>>};
              case 2:
                // ipt_13.tpb_288.ns_620.dcid_7.l2w_925.trp_1.ld_2 1.050929  1.000000  1.047178  1.115809
                return {288,
                        13,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backon_constructor_t<620, 925>>};
              case 4:
                // ipt_20.tpb_224.ns_1856.dcid_5.l2w_280.trp_1.ld_1 1.247248  1.000000  1.220196  1.446328
                return {224,
                        20,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backon_jitter_window_constructor_t<1856, 280>>};
              case 8:
                // ipt_14.tpb_192.ns_464.dcid_2.l2w_860.trp_1.ld_1 (retuned on GB200 after the guarded store changed,
                // was 224 threads)
                return {192,
                        14,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backoff_constructor_t<464, 860>>};
              default:
                break;
            }
            break;
          case 8:
            switch (value_size)
            {
              case 1:
                // ipt_12.tpb_160.ns_532.dcid_0.l2w_850.trp_1.ld_0 1.041966  1.000000  1.037010  1.078399
                return {160,
                        12,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<no_delay_constructor_t<532>>};
              case 2:
                // tuned on GB200 with float64 keys, which are up to 6.4% slower with the policy below since the
                // guarded store changed. ipt_23.tpb_128.ns_128.dcid_2.l2w_335.trp_1.ld_0  1.097494  1.074786
                // 1.099446  1.122059
                if (key_type == type_t::float64)
                {
                  return {128,
                          23,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<exponential_backoff_constructor_t<128, 335>>};
                }
                // todo(gonidlelis): Significant regression. Search more workloads.
                // ipt_15.tpb_288.ns_988.dcid_7.l2w_335.trp_1.ld_0 1.064413  0.866667  1.045946  1.116803
                return {288,
                        15,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backon_constructor_t<988, 335>>};
              case 4:
                // tuned on GB200 with complex32 keys, which are up to 3.8% slower with the policy below since the
                // guarded store changed. ipt_18.tpb_192.ns_64.dcid_2.l2w_535.trp_1.ld_0
                if (key_type == type_t::other)
                {
                  return {192,
                          18,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<exponential_backoff_constructor_t<64, 535>>};
                }
                // ipt_22.tpb_160.ns_1032.dcid_5.l2w_505.trp_1.ld_2 1.184805  1.000000  1.164843  1.338536
                return {160,
                        22,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_CA,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<exponential_backon_jitter_window_constructor_t<1032, 505>>};
              case 8:
                // tuned on GB200 with int64 keys, which are up to 2.5% slower with the policy below since the guarded
                // store changed. ipt_17.tpb_160.ns_288.dcid_1.l2w_1190.trp_1.ld_0  1.118337  1.051863  1.132701
                // 1.255882
                if (key_type == type_t::int64)
                {
                  return {160,
                          17,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<288, 1190>>};
                }
                // ipt_23.tpb_256.ns_1232.dcid_0.l2w_810.trp_1.ld_0 1.067631  1.000000  1.059607  1.135646
                return {256,
                        23,
                        BLOCK_LOAD_WARP_TRANSPOSE,
                        LOAD_DEFAULT,
                        BLOCK_STORE_WARP_TRANSPOSE,
                        BLOCK_SCAN_WARP_SCANS,
                        lookback_delay_policy_from_type<no_delay_constructor_t<1232>>};
              default:
                break;
            }
            break;
          default:
            break;
        }
      }
    }

    if (cc >= ::cuda::compute_capability{9, 0})
    {
      if (primitive_op)
      {
        if (primitive_value)
        {
          switch (key_size)
          {
            case 1:
              switch (value_size)
              {
                case 1:
                  return {128,
                          12,
                          BLOCK_LOAD_DIRECT,
                          LOAD_DEFAULT,
                          BLOCK_STORE_DIRECT,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<650>>};
                case 2:
                  return {256,
                          16,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<124, 995>>};
                case 4:
                  return {128,
                          15,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<488, 545>>};
                case 8:
                  return {224,
                          10,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<488, 1070>>};
                default:
                  break;
              }
              break;
            case 2:
              switch (value_size)
              {
                case 1:
                  return {128,
                          12,
                          BLOCK_LOAD_DIRECT,
                          LOAD_DEFAULT,
                          BLOCK_STORE_DIRECT,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<136, 785>>};
                case 2:
                  return {128,
                          20,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<445>>};
                case 4:
                  return {128,
                          22,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<312, 865>>};
                case 8:
                  return {224,
                          10,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<352, 1170>>};
                default:
                  break;
              }
              break;
            case 4:
              switch (value_size)
              {
                case 1:
                  return {128,
                          12,
                          BLOCK_LOAD_DIRECT,
                          LOAD_DEFAULT,
                          BLOCK_STORE_DIRECT,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<850>>};
                case 2:
                  return {256,
                          14,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<128, 965>>};
                case 4:
                  return {288,
                          14,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<700, 1005>>};
                case 8:
                  return {224,
                          14,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<556, 1195>>};
                default:
                  break;
              }
              break;
            case 8:
              switch (value_size)
              {
                case 1:
                  return {128,
                          12,
                          BLOCK_LOAD_DIRECT,
                          LOAD_DEFAULT,
                          BLOCK_STORE_DIRECT,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<504, 1010>>};
                case 2:
                  return {224,
                          10,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<420, 970>>};
                case 4:
                  return {192,
                          10,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<500, 1125>>};
                case 8:
                  return {224,
                          11,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<600, 930>>};
                default:
                  break;
              }
              break;
            default:
              break;
          }
        }
#if _CCCL_HAS_INT128()
        else if (accum_type == type_t::int128 || accum_type == type_t::uint128)
        {
          switch (key_size)
          {
            case 1:
              switch (value_size)
              {
                case 16:
                  // ipt_19.tpb_160.ns_568.dcid_1.l2w_1130.trp_1.ld_1  1.023236  1.006897  1.021488  1.032620
                  return {160,
                          19,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_CA,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<568, 1130>>};
                default:
                  break;
              }
              break;
            case 2:
              switch (value_size)
              {
                case 16:
                  return {128,
                          23,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<504, 1190>>};
                default:
                  break;
              }
              break;
            case 4:
              switch (value_size)
              {
                case 16:
                  return {128,
                          23,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<512, 1030>>};
                default:
                  break;
              }
              break;
            case 8:
              switch (value_size)
              {
                case 16:
                  return {192,
                          15,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<364, 1085>>};
                default:
                  break;
              }
              break;
            default:
              break;
          }
        }
#endif

        if (key_size == 16 && accum_is_primitive)
        {
          switch (value_size)
          {
            case 1:
              return {192,
                      7,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<fixed_delay_constructor_t<500, 975>>};
            case 2:
              return {224,
                      10,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<fixed_delay_constructor_t<164, 1075>>};
            case 4:
              return {256,
                      9,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<fixed_delay_constructor_t<268, 1120>>};
            case 8:
              return {192,
                      9,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<fixed_delay_constructor_t<320, 1200>>};
            default:
              break;
          }
        }
#if _CCCL_HAS_INT128()
        else if (key_size == 16 && (accum_type == type_t::int128 || accum_type == type_t::uint128))
        {
          switch (accum_size)
          {
            case 16:
              return {128,
                      23,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<fixed_delay_constructor_t<364, 1050>>};
            default:
              break;
          }
        }
#endif
      }

      return default_policy(LOAD_DEFAULT, value_size, value_is_primitive_or_trivially_copyable);
    }

    if (cc >= ::cuda::compute_capability{8, 6})
    {
      return default_policy(LOAD_CA, accum_size, accum_is_primitive_or_trivially_copyable);
    }

    if (cc >= ::cuda::compute_capability{8, 0})
    {
      if (primitive_op)
      {
        if (primitive_value)
        {
          switch (key_size)
          {
            case 1:
              switch (value_size)
              {
                case 1:
                  return {128,
                          12,
                          BLOCK_LOAD_DIRECT,
                          LOAD_DEFAULT,
                          BLOCK_STORE_DIRECT,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<795>>};
                case 2:
                  return {288,
                          12,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<825>>};
                case 4:
                  return {256,
                          15,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<640>>};
                case 8:
                  return {192,
                          10,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<124, 1040>>};
                default:
                  break;
              }
              break;
            case 2:
              switch (value_size)
              {
                case 1:
                  return {256,
                          8,
                          BLOCK_LOAD_DIRECT,
                          LOAD_DEFAULT,
                          BLOCK_STORE_DIRECT,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1070>>};
                case 2:
                  return {320,
                          14,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<625>>};
                case 4:
                  return {256,
                          15,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1055>>};
                case 8:
                  return {160,
                          17,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<160, 695>>};
                default:
                  break;
              }
              break;
            case 4:
              switch (value_size)
              {
                case 1:
                  return {128,
                          12,
                          BLOCK_LOAD_DIRECT,
                          LOAD_DEFAULT,
                          BLOCK_STORE_DIRECT,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1130>>};
                case 2:
                  return {256,
                          12,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1130>>};
                case 4:
                  return {256,
                          15,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1140>>};
                case 8:
                  return {256,
                          9,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<888, 635>>};
                default:
                  break;
              }
              break;
            case 8:
              switch (value_size)
              {
                case 1:
                  return {128,
                          11,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1120>>};
                case 2:
                  return {256,
                          10,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1115>>};
                case 4:
                  return {224,
                          13,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<fixed_delay_constructor_t<24, 1060>>};
                case 8:
                  return {224,
                          10,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1160>>};
                default:
                  break;
              }
              break;
            default:
              break;
          }
        }
#if _CCCL_HAS_INT128()
        else if (accum_type == type_t::int128 || accum_type == type_t::uint128)
        {
          switch (key_size)
          {
            case 1:
              switch (value_size)
              {
                case 16:
                  return {128,
                          19,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1095>>};
                default:
                  break;
              }
              break;
            case 2:
              switch (value_size)
              {
                case 16:
                  return {160,
                          14,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1105>>};
                default:
                  break;
              }
              break;
            case 4:
              switch (value_size)
              {
                case 16:
                  return {128,
                          17,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<1100>>};
                default:
                  break;
              }
              break;
            case 8:
              switch (value_size)
              {
                case 16:
                  return {320,
                          8,
                          BLOCK_LOAD_WARP_TRANSPOSE,
                          LOAD_DEFAULT,
                          BLOCK_STORE_WARP_TRANSPOSE,
                          BLOCK_SCAN_WARP_SCANS,
                          lookback_delay_policy_from_type<no_delay_constructor_t<220>>};
                default:
                  break;
              }
              break;
            default:
              break;
          }
        }
#endif

        if (key_size == 16 && accum_is_primitive)
        {
          switch (value_size)
          {
            case 1:
              return {192,
                      7,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<fixed_delay_constructor_t<144, 1120>>};
            case 2:
              return {192,
                      7,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<fixed_delay_constructor_t<364, 780>>};
            case 4:
              return {256,
                      7,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<no_delay_constructor_t<1170>>};
            case 8:
              return {128,
                      15,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<no_delay_constructor_t<1030>>};
            default:
              break;
          }
        }
#if _CCCL_HAS_INT128()
        else if (key_size == 16 && (accum_type == type_t::int128 || accum_type == type_t::uint128))
        {
          switch (accum_size)
          {
            case 16:
              return {128,
                      15,
                      BLOCK_LOAD_WARP_TRANSPOSE,
                      LOAD_DEFAULT,
                      BLOCK_STORE_WARP_TRANSPOSE,
                      BLOCK_SCAN_WARP_SCANS,
                      lookback_delay_policy_from_type<no_delay_constructor_t<1160>>};
            default:
              break;
          }
        }
#endif
      }

      return default_policy(LOAD_DEFAULT, value_size, value_is_primitive_or_trivially_copyable);
    }

    if (cc >= ::cuda::compute_capability{5, 2})
    {
      return default_policy(LOAD_CA, accum_size, accum_is_primitive_or_trivially_copyable);
    }

    // SM50
    const auto items_per_thread =
      max_input_bytes <= 8
        ? 6
        : _CUB::Nominal4BItemsToItemsCombined(/* nominal_4b_items_per_thread */ 6, combined_input_bytes);
    return {128,
            items_per_thread,
            BLOCK_LOAD_WARP_TRANSPOSE,
            LOAD_CA,
            BLOCK_STORE_WARP_TRANSPOSE,
            BLOCK_SCAN_WARP_SCANS,
            _CUB::detail::default_reduce_by_key_delay_constructor_policy(
              accum_size, sizeof(int), accum_is_primitive_or_trivially_copyable, true)};
  }

public:
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> ScanByKeyPolicy
  {
    return ScanByKeyPolicy{ScanByKeyAlgorithm::lookback, get_lookback_policy(cc)};
  }
};

template <typename KeyT, typename AccumT, typename ValueT, typename ScanOpT>
struct policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> ScanByKeyPolicy
  {
    return policy_selector{
      static_cast<int>(sizeof(KeyT)),
      static_cast<int>(sizeof(ValueT)),
      static_cast<int>(sizeof(AccumT)),
      is_primitive<ValueT>::value,
      ::cuda::is_trivially_copyable_v<ValueT>,
      is_primitive<AccumT>::value,
      ::cuda::is_trivially_copyable_v<AccumT>,
      classify_type<KeyT>,
      classify_type<ValueT>,
      classify_type<AccumT>,
      classify_op<ScanOpT>}(cc);
  }
};

#if _CCCL_HAS_CONCEPTS()
static_assert(scan_by_key_policy_selector<policy_selector>);
#endif // _CCCL_HAS_CONCEPTS()
} // namespace detail::scan_by_key

CUB_NAMESPACE_END
