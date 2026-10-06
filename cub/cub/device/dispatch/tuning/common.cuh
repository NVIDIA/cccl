// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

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
#include <cub/detail/it_traits.cuh>
#include <cub/detail/numeric_traits.cuh>
#include <cub/detail/type_size.cuh>
#include <cub/util_namespace.cuh>

#include <thrust/type_traits/is_contiguous_iterator.h>

#include <cuda/__functional/operator_properties.h>
#include <cuda/__iterator/contiguous_iterator_adaptor.h>
#include <cuda/__iterator/is_synthesizing_iterator.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__type_traits/is_signed.h>

#if __cpp_lib_format >= 201907L
#  include <cuda/std/__concepts/same_as.h>
#  include <cuda/std/__fwd/format.h> // IWYU pragma: keep
#endif // __cpp_lib_format >= 201907L

CUB_NAMESPACE_BEGIN

namespace detail
{
// copy of cccl_type_enum from cccl/c/types.h, which we cannot share, since CCCL.C's public interface does not depend on
// libcu++
enum class type_t
{
  boolean,
  int8,
  int16,
  int32,
  int64,
  int128,
  uint8,
  uint16,
  uint32,
  uint64,
  uint128,
  float32,
  float64,
  other
};

template <typename T>
inline constexpr auto classify_type = type_t::other;

template <>
inline constexpr auto classify_type<char> = ::cuda::std::is_signed_v<char> ? type_t::int8 : type_t::uint8;
template <>
inline constexpr auto classify_type<bool> = type_t::boolean;
template <>
inline constexpr auto classify_type<signed char> = type_t::int8;
template <>
inline constexpr auto classify_type<unsigned char> = type_t::uint8;

template <>
inline constexpr auto classify_type<signed short> = type_t::int16;
template <>
inline constexpr auto classify_type<unsigned short> = type_t::uint16;

template <>
inline constexpr auto classify_type<signed int> = type_t::int32;
template <>
inline constexpr auto classify_type<unsigned int> = type_t::uint32;

template <>
inline constexpr auto classify_type<signed long> = sizeof(signed long) == 4 ? type_t::int32 : type_t::int64;
template <>
inline constexpr auto classify_type<unsigned long> = sizeof(unsigned long) == 4 ? type_t::uint32 : type_t::uint64;

template <>
inline constexpr auto classify_type<signed long long> = type_t::int64;
template <>
inline constexpr auto classify_type<unsigned long long> = type_t::int64;

#if _CCCL_HAS_INT128()
template <>
inline constexpr auto classify_type<__int128_t> = type_t::int128;
template <>
inline constexpr auto classify_type<__uint128_t> = type_t::int128;
#endif // _CCCL_HAS_INT128()

template <>
inline constexpr auto classify_type<float> = type_t::float32;
template <>
inline constexpr auto classify_type<double> = type_t::float64;

// similar to cccl_op_kind_t from cccl/c/types.h
enum class op_kind_t
{
  plus,
  min,
  max,
  arg_extremum, // both argmin and argmax
  argminmax,
  other
};

template <typename Op>
inline constexpr auto classify_op =
  ::cuda::__is_cuda_std_plus_v<Op>  ? op_kind_t::plus
  : ::cuda::__is_cuda_minimum_v<Op> ? op_kind_t::min
  : ::cuda::__is_cuda_maximum_v<Op>
    ? op_kind_t::max
    : op_kind_t::other;

struct iterator_info
{
  int value_type_size;
  int value_type_alignment;
  bool value_type_is_trivially_relocatable;
  bool is_contiguous;
  bool is_synthesizing = false;
  // Iterators that adapt a contiguous iterator and can be rebuilt over other storage (e.g. a transform_iterator over a
  // pointer) can be unwrapped to the memory they read from. The elements in memory have the unwrapped_* properties,
  // which differ from the iterator's value type. Only valid if can_unwrap_to_contiguous.
  bool can_unwrap_to_contiguous                 = false;
  int unwrapped_value_size                      = 0;
  int unwrapped_value_alignment                 = 0;
  bool unwrapped_value_is_trivially_relocatable = false;

  // Properties of the elements in memory, i.e. what gets copied by the bulk copy kernels.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int unwrapped_value_type_size() const
  {
    return can_unwrap_to_contiguous ? unwrapped_value_size : value_type_size;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int unwrapped_value_type_alignment() const
  {
    return can_unwrap_to_contiguous ? unwrapped_value_alignment : value_type_alignment;
  }
};

template <typename It>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto make_iterator_info() -> iterator_info
{
  using vt = it_value_t<It>;
  iterator_info info{int{size_of<vt>},
                     int{align_of<vt>},
                     ::cuda::is_trivially_copyable_v<vt>,
                     THRUST_NS_QUALIFIER::is_contiguous_iterator_v<It>,
                     ::cuda::__is_synthesizing_iterator_v<It>};
  if constexpr (::cuda::__iter_can_unwrap<It>)
  {
    using mt                                      = ::cuda::__unwrapped_iter_value_t<It>;
    info.can_unwrap_to_contiguous                 = true;
    info.unwrapped_value_size                     = int{size_of<mt>};
    info.unwrapped_value_alignment                = int{align_of<mt>};
    info.unwrapped_value_is_trivially_relocatable = ::cuda::is_trivially_copyable_v<mt>;
  }
  return info;
}

enum class primitive_key
{
  no,
  yes
};
enum class primitive_length
{
  no,
  yes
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
enum class length_size
{
  _4,
  unknown
};

template <class T>
_CCCL_HOST_DEVICE_API constexpr primitive_key is_primitive_key()
{
  return is_primitive<T>::value ? primitive_key::yes : primitive_key::no;
}

template <class T>
_CCCL_HOST_DEVICE_API constexpr primitive_length is_primitive_length()
{
  return is_primitive<T>::value ? primitive_length::yes : primitive_length::no;
}

template <class KeyT>
_CCCL_HOST_DEVICE_API constexpr key_size classify_key_size()
{
  return sizeof(KeyT) == 1 ? key_size::_1
       : sizeof(KeyT) == 2 ? key_size::_2
       : sizeof(KeyT) == 4 ? key_size::_4
       : sizeof(KeyT) == 8 ? key_size::_8
       : sizeof(KeyT) == 16
         ? key_size::_16
         : key_size::unknown;
}

template <class LengthT>
_CCCL_HOST_DEVICE_API constexpr length_size classify_length_size()
{
  return sizeof(LengthT) == 4 ? length_size::_4 : length_size::unknown;
}

// Synthesizing iterators produce their values without accessing memory, so exchanging them through shared memory to
// coalesce memory accesses only costs shared memory and synchronization. Loading them directly yields the same blocked
// arrangement.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto
load_algorithm_for_input(BlockLoadAlgorithm load_algorithm, bool input_synthesizing) noexcept -> BlockLoadAlgorithm
{
  if (input_synthesizing
      && (load_algorithm == BLOCK_LOAD_TRANSPOSE || load_algorithm == BLOCK_LOAD_WARP_TRANSPOSE
          || load_algorithm == BLOCK_LOAD_WARP_TRANSPOSE_TIMESLICED))
  {
    return BLOCK_LOAD_DIRECT;
  }
  return load_algorithm;
}
} // namespace detail

//! The delay algorithm used by decoupled lookback
enum class LookbackDelayAlgorithm
{
  no_delay,
  fixed_delay,
  exponential_backoff,
  exponential_backoff_jitter,
  exponential_backoff_jitter_window,
  exponential_backon_jitter_window,
  exponential_backon_jitter,
  exponential_backon,
  __reduce_by_key, //!< Internal
  __fixed_delay_no_grid_threshold //!< Internal
};

namespace detail
{
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const char* to_string(LookbackDelayAlgorithm algo) noexcept
{
  switch (algo)
  {
    case LookbackDelayAlgorithm::no_delay:
      return "LookbackDelayAlgorithm::no_delay";
    case LookbackDelayAlgorithm::fixed_delay:
      return "LookbackDelayAlgorithm::fixed_delay";
    case LookbackDelayAlgorithm::exponential_backoff:
      return "LookbackDelayAlgorithm::exponential_backoff";
    case LookbackDelayAlgorithm::exponential_backoff_jitter:
      return "LookbackDelayAlgorithm::exponential_backoff_jitter";
    case LookbackDelayAlgorithm::exponential_backoff_jitter_window:
      return "LookbackDelayAlgorithm::exponential_backoff_jitter_window";
    case LookbackDelayAlgorithm::exponential_backon_jitter_window:
      return "LookbackDelayAlgorithm::exponential_backon_jitter_window";
    case LookbackDelayAlgorithm::exponential_backon_jitter:
      return "LookbackDelayAlgorithm::exponential_backon_jitter";
    case LookbackDelayAlgorithm::exponential_backon:
      return "LookbackDelayAlgorithm::exponential_backon";
    case LookbackDelayAlgorithm::__reduce_by_key:
      return "LookbackDelayAlgorithm::__reduce_by_key";
    case LookbackDelayAlgorithm::__fixed_delay_no_grid_threshold:
      return "LookbackDelayAlgorithm::__fixed_delay_no_grid_threshold";
  }
  return "<unknown LookbackDelayAlgorithm>";
}
} // namespace detail

#if _CCCL_HOSTED()
template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, LookbackDelayAlgorithm algo)
{
  return os << _CUB::detail::to_string(algo);
}
#endif // _CCCL_HOSTED()

CUB_NAMESPACE_END

#if __cpp_lib_format >= 201907L && !defined(_CCCL_DOXYGEN_INVOKED)
template <::cuda::std::same_as<char> CharT>
struct std::formatter<_CUB::LookbackDelayAlgorithm, CharT> : formatter<const CharT*, CharT>
{
  template <class FmtCtx>
  _CCCL_HOST_API auto format(const _CUB::LookbackDelayAlgorithm& algo, FmtCtx& ctx) const
  {
    return formatter<const CharT*, CharT>::format(_CUB::detail::to_string(algo), ctx);
  }
};
#endif // __cpp_lib_format >= 201907L && !defined(_CCCL_DOXYGEN_INVOKED)

CUB_NAMESPACE_BEGIN

//! The policy configuring the delay algorithm used by decoupled lookback
struct LookbackDelayPolicy
{
  LookbackDelayAlgorithm kind; //!< The algorithm used for delaying during decoupled lookback
  unsigned int delay; //!< The delay in nanoseconds
  unsigned int l2_write_latency; //!< The write latency of the L2 cache in nanoseconds

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const LookbackDelayPolicy& lhs, const LookbackDelayPolicy& rhs) noexcept
  {
    return lhs.kind == rhs.kind && lhs.delay == rhs.delay && lhs.l2_write_latency == rhs.l2_write_latency;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const LookbackDelayPolicy& lhs, const LookbackDelayPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const LookbackDelayPolicy& p)
  {
    return os << "LookbackDelayPolicy { .kind = " << p.kind << ", .delay = " << p.delay
              << ", .l2_write_latency = " << p.l2_write_latency << " }";
  }
#endif // _CCCL_HOSTED()
};

CUB_NAMESPACE_END
