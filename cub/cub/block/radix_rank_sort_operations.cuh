// SPDX-FileCopyrightText: Copyright (c) 2011-2020, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

/**
 * \file
 * radix_rank_sort_operations.cuh contains common abstractions, definitions and
 * operations used for radix sorting and ranking.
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

#include <cub/detail/numeric_traits.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__bit/bitfield.h>
#include <cuda/__type_traits/is_floating_point.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__tuple_dir/get.h>
#include <cuda/std/__tuple_dir/tuple.h>
#include <cuda/std/__tuple_dir/tuple_size.h>
#include <cuda/std/__type_traits/remove_reference.h>
#include <cuda/std/__type_traits/void_t.h>
#include <cuda/std/__utility/integer_sequence.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

/** \brief Base struct for digit extractor. Contains common code to provide
    special handling for floating-point -0.0.

    \note -0.0 and +0.0 compare equal, so every bit window has to extract the
    same digits for both. Twiddling alone maps -0.0f to 0x7fffffff and +0.0f to
    0x80000000 for float, which are subsequent bit patterns and bitwise
    complements of each other. Both are mapped to the bit pattern of +0.0f. This
    handles both the case when the keys are bitwise-complemented after
    twiddling for descending sort (in onesweep, `IsInverted` is true and +0.0f
    is 0x7fffffff) as well as when the keys are not bit-negated, but the
    implementation handles descending sort separately (in other implementations
    in CUB, +0.0f is 0x80000000). Therefore, all sorting implementations in CUB
    extract the same digits for both zeros. For double, the same applies, but
    with 64-bit patterns.
*/
template <typename KeyT, bool IsFP = ::cuda::is_floating_point_v<KeyT>, bool IsInverted = false>
struct BaseDigitExtractor
{
  using TraitsT      = Traits<KeyT>;
  using UnsignedBits = typename TraitsT::UnsignedBits;

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits ProcessFloatMinusZero(UnsignedBits key)
  {
    return key;
  }
};

template <typename KeyT, bool IsInverted>
struct BaseDigitExtractor<KeyT, true, IsInverted>
{
  using TraitsT      = Traits<KeyT>;
  using UnsignedBits = typename TraitsT::UnsignedBits;

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits ProcessFloatMinusZero(UnsignedBits key)
  {
    UnsignedBits twiddled_minus_zero =
      TraitsT::TwiddleIn(UnsignedBits(1) << UnsignedBits((8 * sizeof(UnsignedBits)) - 1));
    UnsignedBits twiddled_zero = TraitsT::TwiddleIn(0);
    if constexpr (IsInverted)
    {
      twiddled_minus_zero = static_cast<UnsignedBits>(~twiddled_minus_zero);
      twiddled_zero       = static_cast<UnsignedBits>(~twiddled_zero);
    }
    return key == twiddled_minus_zero ? twiddled_zero : key;
  }
};

/** \brief A wrapper type to extract digits. Uses the BFE intrinsic to extract a
 * key from a digit. */
template <typename KeyT>
struct BFEDigitExtractor : BaseDigitExtractor<KeyT>
{
  using typename BaseDigitExtractor<KeyT>::UnsignedBits;

  ::cuda::std::uint32_t bit_start;
  ::cuda::std::uint32_t num_bits;

  explicit _CCCL_DEVICE_API _CCCL_FORCEINLINE
  BFEDigitExtractor(::cuda::std::uint32_t bit_start = 0, ::cuda::std::uint32_t num_bits = 0)
      : bit_start(bit_start)
      , num_bits(num_bits)
  {}

  _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t Digit(UnsignedBits key) const
  {
    return ::cuda::bitfield_extract(this->ProcessFloatMinusZero(key), bit_start, num_bits);
  }
};

/** \brief A wrapper type to extract digits. Uses a combination of shift and
 * bitwise and to extract digits. `IsInverted` has to be true if the keys passed
 * to `Digit` are bitwise-complemented after twiddling (descending onesweep). */
template <typename KeyT, bool IsInverted = false>
struct ShiftDigitExtractor : BaseDigitExtractor<KeyT, ::cuda::is_floating_point_v<KeyT>, IsInverted>
{
  using typename BaseDigitExtractor<KeyT, ::cuda::is_floating_point_v<KeyT>, IsInverted>::UnsignedBits;

  ::cuda::std::uint32_t bit_start;
  ::cuda::std::uint32_t mask; // NOLINT(modernize-use-default-member-init)

  explicit _CCCL_DEVICE_API _CCCL_FORCEINLINE
  ShiftDigitExtractor(::cuda::std::uint32_t bit_start = 0, ::cuda::std::uint32_t num_bits = 0)
      : bit_start(bit_start)
      , mask((1 << num_bits) - 1)
  {}

  _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t Digit(UnsignedBits key) const
  {
    return ::cuda::std::uint32_t(this->ProcessFloatMinusZero(key) >> UnsignedBits(bit_start)) & mask;
  }
};

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
namespace detail
{
struct identity_decomposer_t
{
  template <class T>
  _CCCL_HOST_DEVICE_API T& operator()(T& key) const
  {
    return key;
  }
};

template <class F, class... Ts, ::cuda::std::size_t... Is>
_CCCL_HOST_DEVICE_API void
for_each_member_impl(F f, const ::cuda::std::tuple<Ts&...>& tpl, ::cuda::std::index_sequence<Is...>)
{
  static_assert(sizeof...(Ts), "Empty aggregates are not supported");

  // Most radix operations are indifferent to the order of operations. Conversely, the digit extractor traverses fields
  // from the least significant to the most significant to imitate bitset printing where higher bits are on the left. It
  // also maps to intuition, where something coming first is more important. Therefore, we traverse fields on the
  // opposite order.

  // we use a fold over the assignment operator to get right-to-left evaluation order
  [[maybe_unused]] int dummy;
  ((f(::cuda::std::get<Is>(tpl)), dummy) = ... = 0);
}

template <class F, class DecomposerT, class T>
_CCCL_HOST_DEVICE_API void for_each_member(F f, DecomposerT decomposer, T& aggregate)
{
  const auto& tuple_of_refs = decomposer(aggregate);
  constexpr int tuple_size  = ::cuda::std::tuple_size_v<::cuda::std::remove_reference_t<decltype(tuple_of_refs)>>;
  _CUB::detail::for_each_member_impl(f, tuple_of_refs, ::cuda::std::make_index_sequence<tuple_size>{});
}

namespace radix
{
// True for types that can be converted to bit ordered values using cub::Traits<T>::UnsignedBits (and TwiddleIn/Out)
template <class T, class = void>
inline constexpr bool can_twiddle = false;

template <class T>
inline constexpr bool can_twiddle<T, ::cuda::std::void_t<typename Traits<T>::UnsignedBits>> = true;

template <class T>
inline constexpr bool can_twiddle_tuple_refs = false;

template <class... Ts>
inline constexpr bool can_twiddle_tuple_refs<::cuda::std::tuple<Ts&...>> = (can_twiddle<Ts> && ...);

template <class KeyT, class DecomposerT>
inline constexpr bool decomposer_check = can_twiddle_tuple_refs<::cuda::std::invoke_result_t<DecomposerT, KeyT&>>;

// SFINAE-friendly version of decomposer_check_t: true iff DecomposerT is callable
// with KeyT& and returns a tuple of references to fundamental types.
template <class KeyT, class DecomposerT, class = void>
inline constexpr bool is_valid_decomposer = false;

template <class KeyT, class DecomposerT>
inline constexpr bool
  is_valid_decomposer<KeyT, DecomposerT, ::cuda::std::void_t<::cuda::std::invoke_result_t<DecomposerT, KeyT&>>> =
    can_twiddle_tuple_refs<::cuda::std::invoke_result_t<DecomposerT, KeyT&>>;

template <class T>
struct bit_ordered_conversion_policy_t
{
  using bit_ordered_type = typename Traits<T>::UnsignedBits;

  _CCCL_HOST_DEVICE_API static bit_ordered_type to_bit_ordered(detail::identity_decomposer_t, bit_ordered_type val)
  {
    return _CUB::Traits<T>::TwiddleIn(val);
  }

  _CCCL_HOST_DEVICE_API static bit_ordered_type from_bit_ordered(detail::identity_decomposer_t, bit_ordered_type val)
  {
    return _CUB::Traits<T>::TwiddleOut(val);
  }
};

template <class T>
struct bit_ordered_inversion_policy_t
{
  using bit_ordered_type = typename Traits<T>::UnsignedBits;

  _CCCL_HOST_DEVICE_API static bit_ordered_type inverse(detail::identity_decomposer_t, bit_ordered_type val)
  {
    return ~val;
  }
};

template <class T, bool = can_twiddle<T>>
struct traits_t
{
  using bit_ordered_type              = typename Traits<T>::UnsignedBits;
  using bit_ordered_conversion_policy = bit_ordered_conversion_policy_t<T>;
  using bit_ordered_inversion_policy  = bit_ordered_inversion_policy_t<T>;

  template <class FundamentalExtractorT, class /* DecomposerT */>
  using digit_extractor_t = FundamentalExtractorT;

  _CCCL_HOST_DEVICE_API static bit_ordered_type min_raw_binary_key(detail::identity_decomposer_t)
  {
    return Traits<T>::LOWEST_KEY;
  }

  _CCCL_HOST_DEVICE_API static bit_ordered_type max_raw_binary_key(detail::identity_decomposer_t)
  {
    return Traits<T>::MAX_KEY;
  }

  _CCCL_HOST_DEVICE_API static int default_end_bit(detail::identity_decomposer_t)
  {
    return sizeof(T) * 8;
  }

  template <class FundamentalExtractorT>
  _CCCL_HOST_DEVICE_API static digit_extractor_t<FundamentalExtractorT, detail::identity_decomposer_t>
  digit_extractor(int begin_bit, int num_bits, detail::identity_decomposer_t)
  {
    return FundamentalExtractorT(begin_bit, num_bits);
  }
};

template <class T, bool CanTwiddle>
struct traits_t<T&, CanTwiddle> : traits_t<T, CanTwiddle>
{};

template <class DecomposerT>
struct min_raw_binary_key_f
{
  DecomposerT decomposer;

  template <class T>
  _CCCL_HOST_DEVICE_API void operator()(T& field)
  {
    using traits           = traits_t<T>;
    using bit_ordered_type = typename traits::bit_ordered_type;
    // TODO(bgruber): was it intended to pass decomposer here instead of identity_decomposer_t?
    reinterpret_cast<bit_ordered_type&>(field) = traits::min_raw_binary_key(detail::identity_decomposer_t{});
  }
};

template <class DecomposerT, class T>
_CCCL_HOST_DEVICE_API void min_raw_binary_key(DecomposerT decomposer, T& aggregate)
{
  _CUB::detail::for_each_member(min_raw_binary_key_f<DecomposerT>{decomposer}, decomposer, aggregate);
}

template <class DecomposerT>
struct max_raw_binary_key_f
{
  DecomposerT decomposer;

  template <class T>
  _CCCL_HOST_DEVICE_API void operator()(T& field)
  {
    using traits           = traits_t<T>;
    using bit_ordered_type = typename traits::bit_ordered_type;
    // TODO(bgruber): was it intended to pass decomposer here instead of identity_decomposer_t?
    reinterpret_cast<bit_ordered_type&>(field) = traits::max_raw_binary_key(detail::identity_decomposer_t{});
  }
};

template <class DecomposerT, class T>
_CCCL_HOST_DEVICE_API void max_raw_binary_key(DecomposerT decomposer, T& aggregate)
{
  _CUB::detail::for_each_member(max_raw_binary_key_f<DecomposerT>{decomposer}, decomposer, aggregate);
}

template <class DecomposerT>
struct to_bit_ordered_f
{
  DecomposerT decomposer;

  template <class T>
  _CCCL_HOST_DEVICE_API void operator()(T& field)
  {
    using traits                 = traits_t<T>;
    using bit_ordered_type       = typename traits::bit_ordered_type;
    using bit_ordered_conversion = typename traits::bit_ordered_conversion_policy;

    auto& ordered_field = reinterpret_cast<bit_ordered_type&>(field);
    // TODO(bgruber): was it intended to pass decomposer here instead of identity_decomposer_t?
    ordered_field = bit_ordered_conversion::to_bit_ordered(detail::identity_decomposer_t{}, ordered_field);
  }
};

template <class DecomposerT, class T>
_CCCL_HOST_DEVICE_API void to_bit_ordered(DecomposerT decomposer, T& aggregate)
{
  _CUB::detail::for_each_member(to_bit_ordered_f<DecomposerT>{decomposer}, decomposer, aggregate);
}

template <class DecomposerT>
struct from_bit_ordered_f
{
  DecomposerT decomposer;

  template <class T>
  _CCCL_HOST_DEVICE_API void operator()(T& field)
  {
    using traits                 = traits_t<T>;
    using bit_ordered_type       = typename traits::bit_ordered_type;
    using bit_ordered_conversion = typename traits::bit_ordered_conversion_policy;

    auto& ordered_field = reinterpret_cast<bit_ordered_type&>(field);
    // TODO(bgruber): was it intended to pass decomposer here instead of identity_decomposer_t?
    ordered_field = bit_ordered_conversion::from_bit_ordered(detail::identity_decomposer_t{}, ordered_field);
  }
};

template <class DecomposerT, class T>
_CCCL_HOST_DEVICE_API void from_bit_ordered(DecomposerT decomposer, T& aggregate)
{
  _CUB::detail::for_each_member(from_bit_ordered_f<DecomposerT>{decomposer}, decomposer, aggregate);
}

struct inverse_f
{
  template <class T>
  _CCCL_HOST_DEVICE_API void operator()(T& field)
  {
    using traits           = traits_t<T>;
    using bit_ordered_type = typename traits::bit_ordered_type;

    auto& ordered_field = reinterpret_cast<bit_ordered_type&>(field);
    ordered_field       = ~ordered_field;
  }
};

template <class DecomposerT, class T>
_CCCL_HOST_DEVICE_API void inverse(DecomposerT decomposer, T& aggregate)
{
  _CUB::detail::for_each_member(inverse_f{}, decomposer, aggregate);
}

struct default_end_bit_f
{
  int& result;

  template <class T>
  _CCCL_HOST_DEVICE_API void operator()(T& /* field */)
  {
    result += sizeof(T) * 8;
  }
};

template <class DecomposerT, class T>
_CCCL_HOST_DEVICE_API int default_end_bit(DecomposerT decomposer, T& aggregate)
{
  int result{};
  _CUB::detail::for_each_member(default_end_bit_f{result}, decomposer, aggregate);
  return result;
}

template <bool IsInverted>
struct digit_f
{
  ::cuda::std::uint32_t& dst;
  ::cuda::std::uint32_t& dst_bit_start;
  ::cuda::std::uint32_t& src_bit_start;
  ::cuda::std::uint32_t& num_bits;

  template <class T>
  _CCCL_HOST_DEVICE_API void operator()(T& src)
  {
    constexpr ::cuda::std::uint32_t src_size = sizeof(T) * 8;

    if (src_bit_start >= src_size)
    {
      src_bit_start -= src_size;
    }
    else
    {
      using traits           = traits_t<T>;
      using bit_ordered_type = typename traits::bit_ordered_type;

      const ::cuda::std::uint32_t bits_to_copy = (::cuda::std::min) (src_size - src_bit_start, num_bits);

      if (bits_to_copy)
      {
        const bit_ordered_type ordered_src =
          _CUB::BaseDigitExtractor<T, ::cuda::is_floating_point_v<T>, IsInverted>::ProcessFloatMinusZero(
            reinterpret_cast<bit_ordered_type&>(src));

        const ::cuda::std::uint32_t mask = (1 << bits_to_copy) - 1;
        dst                              = dst | (((ordered_src >> src_bit_start) & mask) << dst_bit_start);

        num_bits -= bits_to_copy;
        dst_bit_start += bits_to_copy;
      }
      src_bit_start = 0;
    }
  }
};

template <bool IsInverted = false, class DecomposerT, class T>
_CCCL_HOST_DEVICE_API void
digit(DecomposerT decomposer,
      ::cuda::std::uint32_t& dst,
      T& src,
      ::cuda::std::uint32_t& dst_bit_start,
      ::cuda::std::uint32_t& src_bit_start,
      ::cuda::std::uint32_t& num_bits)
{
  _CUB::detail::for_each_member(digit_f<IsInverted>{dst, dst_bit_start, src_bit_start, num_bits}, decomposer, src);
}

// `IsInverted` is true if the keys passed to `Digit` are bitwise-complemented after twiddling (descending onesweep).
template <class DecomposerT, bool IsInverted = false>
struct custom_digit_extractor_t
{
  DecomposerT decomposer;
  ::cuda::std::uint32_t bit_start;
  ::cuda::std::uint32_t num_bits;

  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE
  custom_digit_extractor_t(DecomposerT decomposer, ::cuda::std::uint32_t bit_start, ::cuda::std::uint32_t num_bits)
      : decomposer(decomposer)
      , bit_start(bit_start)
      , num_bits(num_bits)
  {}

  template <class T>
  _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t Digit(T& key) const
  {
    ::cuda::std::uint32_t result{};
    ::cuda::std::uint32_t dst_bit_start{};
    ::cuda::std::uint32_t src_bit_start = bit_start;
    ::cuda::std::uint32_t bits_remaining{num_bits};
    _CUB::detail::radix::digit<IsInverted>(decomposer, result, key, dst_bit_start, src_bit_start, bits_remaining);
    return result;
  }
};

struct custom_bit_conversion_policy_t
{
  template <class DecomposerT, class T>
  _CCCL_HOST_DEVICE_API static T to_bit_ordered(DecomposerT decomposer, T val)
  {
    _CUB::detail::radix::to_bit_ordered(decomposer, val);
    return val;
  }

  template <class DecomposerT, class T>
  _CCCL_HOST_DEVICE_API static T from_bit_ordered(DecomposerT decomposer, T val)
  {
    _CUB::detail::radix::from_bit_ordered(decomposer, val);
    return val;
  }
};

struct custom_bit_inversion_policy_t
{
  template <class DecomposerT, class T>
  _CCCL_HOST_DEVICE_API static T inverse(DecomposerT decomposer, T val)
  {
    _CUB::detail::radix::inverse(decomposer, val);
    return val;
  }
};

// True if the digit extractor expects keys that are bitwise-complemented after twiddling. Does not instantiate the
// extractor, because it may be named for a custom key type.
template <class FundamentalExtractorT>
inline constexpr bool is_inverted_extractor_v = false;

template <class KeyT, bool IsInverted>
inline constexpr bool is_inverted_extractor_v<ShiftDigitExtractor<KeyT, IsInverted>> = IsInverted;

template <class T>
struct traits_t<T, false /* is_fundamental */>
{
  using bit_ordered_type              = T;
  using bit_ordered_conversion_policy = custom_bit_conversion_policy_t;
  using bit_ordered_inversion_policy  = custom_bit_inversion_policy_t;

  template <class FundamentalExtractorT, class DecomposerT>
  using digit_extractor_t = custom_digit_extractor_t<DecomposerT, is_inverted_extractor_v<FundamentalExtractorT>>;

  template <class DecomposerT>
  _CCCL_HOST_DEVICE_API static bit_ordered_type min_raw_binary_key(DecomposerT decomposer)
  {
    T val{};
    _CUB::detail::radix::min_raw_binary_key(decomposer, val);
    return val;
  }

  template <class DecomposerT>
  _CCCL_HOST_DEVICE_API static bit_ordered_type max_raw_binary_key(DecomposerT decomposer)
  {
    T val{};
    _CUB::detail::radix::max_raw_binary_key(decomposer, val);
    return val;
  }

  template <class DecomposerT>
  _CCCL_HOST_DEVICE_API static int default_end_bit(DecomposerT decomposer)
  {
    T aggregate{};
    return _CUB::detail::radix::default_end_bit(decomposer, aggregate);
  }

  template <class FundamentalExtractorT, class DecomposerT>
  _CCCL_HOST_DEVICE_API static digit_extractor_t<FundamentalExtractorT, DecomposerT>
  digit_extractor(int begin_bit, int num_bits, DecomposerT decomposer)
  {
    return digit_extractor_t<FundamentalExtractorT, DecomposerT>(decomposer, begin_bit, num_bits);
  }
};
} // namespace radix
} // namespace detail
#endif // _CCCL_DOXYGEN_INVOKED

//! Twiddling keys for radix sort
template <bool IsDescending, typename KeyT>
struct RadixSortTwiddle
{
private:
  using traits                        = detail::radix::traits_t<KeyT>;
  using bit_ordered_type              = typename traits::bit_ordered_type;
  using bit_ordered_conversion_policy = typename traits::bit_ordered_conversion_policy;
  using bit_ordered_inversion_policy  = typename traits::bit_ordered_inversion_policy;

public:
  template <class DecomposerT = detail::identity_decomposer_t>
  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE //
  bit_ordered_type In(bit_ordered_type key, DecomposerT decomposer = {})
  {
    key = bit_ordered_conversion_policy::to_bit_ordered(decomposer, key);
    if constexpr (IsDescending)
    {
      key = bit_ordered_inversion_policy::inverse(decomposer, key);
    }
    return key;
  }

  template <class DecomposerT = detail::identity_decomposer_t>
  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE //
  bit_ordered_type Out(bit_ordered_type key, DecomposerT decomposer = {})
  {
    if constexpr (IsDescending)
    {
      key = bit_ordered_inversion_policy::inverse(decomposer, key);
    }
    key = bit_ordered_conversion_policy::from_bit_ordered(decomposer, key);
    return key;
  }

  template <class DecomposerT = detail::identity_decomposer_t>
  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE //
  bit_ordered_type DefaultKey(DecomposerT decomposer = {})
  {
    return IsDescending ? traits::min_raw_binary_key(decomposer) : traits::max_raw_binary_key(decomposer);
  }
};

CUB_NAMESPACE_END
