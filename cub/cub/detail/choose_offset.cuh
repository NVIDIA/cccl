// SPDX-FileCopyrightText: Copyright (c) 2011-2024, NVIDIA CORPORATION. All rights reserved.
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

#include <cub/util_namespace.cuh>

#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__limits/numeric_limits.h>
#include <cuda/std/__type_traits/common_type.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_unsigned.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail
{
/**
 * choose_offset checks NumItemsT, the type of the num_items parameter, and
 * selects the offset type based on it.
 */
template <typename NumItemsT>
struct choose_offset
{
  // NumItemsT must be an integral type (but not bool).
  static_assert(::cuda::std::is_integral_v<NumItemsT>
                  && !::cuda::std::is_same_v<::cuda::std::remove_cv_t<NumItemsT>, bool>,
                "NumItemsT must be an integral type, but not bool");

  // Unsigned integer type for global offsets.
  using type _CCCL_NODEBUG = ::cuda::std::_If<(sizeof(NumItemsT) <= 4), uint32_t, unsigned long long>;
};

/**
 * choose_offset_t is an alias template that checks NumItemsT, the type of the num_items parameter, and
 * selects the offset type based on it.
 */
template <typename NumItemsT>
using choose_offset_t = typename choose_offset<NumItemsT>::type;

/**
 * choose_offset_for_max selects the smallest unsigned offset type (at least 32 bits) representing the compile-time
 * upper bound MaxItems. Unlike choose_offset (which keys off sizeof(NumItemsT)), this keys off the bound's value, so a
 * wide type carrying a small static bound still yields a 32-bit offset.
 */
template <::cuda::std::uint64_t MaxItems>
struct choose_offset_for_max
{
  using type _CCCL_NODEBUG =
    ::cuda::std::_If<(MaxItems <= (::cuda::std::numeric_limits<::cuda::std::uint32_t>::max)()),
                     ::cuda::std::uint32_t,
                     unsigned long long>;
};

/**
 * choose_offset_for_max_t is an alias template selecting the smallest unsigned offset type (at least 32 bits) that can
 * represent the compile-time upper bound MaxItems.
 */
template <::cuda::std::uint64_t MaxItems>
using choose_offset_for_max_t = typename choose_offset_for_max<MaxItems>::type;

/**
 * promote_small_offset checks NumItemsT, the type of the num_items parameter, and
 * promotes any integral type smaller than 32 bits to a signed 32-bit integer type.
 */
template <typename NumItemsT>
struct promote_small_offset
{
  // NumItemsT must be an integral type (but not bool).
  static_assert(::cuda::std::is_integral_v<NumItemsT>
                  && !::cuda::std::is_same_v<::cuda::std::remove_cv_t<NumItemsT>, bool>,
                "NumItemsT must be an integral type, but not bool");

  // Signed 32-bit integer type for types smaller than 32 bits, NumItemsT otherwise.
  using type _CCCL_NODEBUG = ::cuda::std::_If<(sizeof(NumItemsT) < 4), int32_t, NumItemsT>;
};

/**
 * promote_small_offset_t is an alias template that checks NumItemsT, the type of the num_items parameter, and
 * promotes any integral type smaller than 32 bits to a signed 32-bit integer type.
 */
template <typename NumItemsT>
using promote_small_offset_t = typename promote_small_offset<NumItemsT>::type;

/**
 * choose_signed_offset checks NumItemsT, the type of the num_items parameter, and
 * selects the offset type to be either int32 or int64, such that the selected offset type covers the range of NumItemsT
 * unless it was uint64, in which case int64 will be used.
 */
template <typename NumItemsT>
struct choose_signed_offset
{
  // NumItemsT must be an integral type (but not bool).
  static_assert(::cuda::std::is_integral_v<NumItemsT>
                  && !::cuda::std::is_same_v<::cuda::std::remove_cv_t<NumItemsT>, bool>,
                "NumItemsT must be an integral type, but not bool");

  // Signed integer type for global offsets.
  // unsigned -> int64, else
  // LEQ 4B -> int32, else
  // int64
  using type = ::cuda::std::_If<(::cuda::std::is_integral_v<NumItemsT> && ::cuda::std::is_unsigned_v<NumItemsT>),
                                ::cuda::std::int64_t,
                                ::cuda::std::_If<(sizeof(NumItemsT) <= 4), ::cuda::std::int32_t, ::cuda::std::int64_t>>;

  /**
   * Checks if the given num_items can be covered by the selected offset type. If not, returns cudaErrorInvalidValue,
   * otherwise returns cudaSuccess.
   */
  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE cudaError_t is_exceeding_offset_type(NumItemsT num_items)
  {
    _CCCL_DIAG_PUSH
    _CCCL_DIAG_SUPPRESS_MSVC(4127) /* conditional expression is constant */
    if (sizeof(NumItemsT) >= 8 && num_items > static_cast<NumItemsT>((::cuda::std::numeric_limits<type>::max)()))
    {
      return cudaErrorInvalidValue;
    }
    _CCCL_DIAG_POP
    return cudaSuccess;
  }
};

/**
 * choose_signed_offset_t is an alias template that checks NumItemsT, the type of the num_items parameter, and
 * selects the corresponding signed offset type based on it.
 */
template <typename NumItemsT>
using choose_signed_offset_t = typename choose_signed_offset<NumItemsT>::type;

/**
 * common_iterator_value sets member type to the common_type of
 * value_type for all argument types. used to get OffsetT in
 * DeviceSegmentedReduce.
 */
template <typename... Iter>
struct common_iterator_value
{
  using type _CCCL_NODEBUG = ::cuda::std::common_type_t<::cuda::std::__iter_value_type<Iter>...>;
};
template <typename... Iter>
using common_iterator_value_t = typename common_iterator_value<Iter...>::type;
} // namespace detail

CUB_NAMESPACE_END
