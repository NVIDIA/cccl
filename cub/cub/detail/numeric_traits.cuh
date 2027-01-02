// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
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

#include <cub/detail/null_type.cuh>
#include <cub/detail/unit_word.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__type_traits/is_floating_point.h>
#include <cuda/std/__cstring/memcpy.h> // IWYU pragma: keep
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#if _CCCL_CUDA_COMPILER(NVCC, <, 12, 2)
// Older nvcc emits invalid host code for byteswap if from_chars first
// instantiates numeric_limits<unsigned char> through a conditional type.
static_assert(::cuda::std::numeric_limits<unsigned char>::is_specialized);
#endif // _CCCL_CUDA_COMPILER(NVCC, <, 12, 2)

CUB_NAMESPACE_BEGIN
#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
/******************************************************************************
 * Simple type traits utilities.
 ******************************************************************************/

/**
 * \brief Basic type traits categories
 */
enum Category // NOLINT(cppcoreguidelines-use-enum-class)
{
  NOT_A_NUMBER,
  SIGNED_INTEGER,
  UNSIGNED_INTEGER,
  FLOATING_POINT
};

namespace detail
{
struct is_primitive_impl;

// case for Kind = NOT_A_NUMBER, or Primitive = false
template <Category Kind, bool Primitive, typename UnsignedBitsT, typename T>
struct BaseTraits
{
private:
  friend struct is_primitive_impl;

  static constexpr bool is_primitive = Primitive;
};

template <typename UnsignedBitsT, typename T>
struct BaseTraits<UNSIGNED_INTEGER, true, UnsignedBitsT, T>
{
  static_assert(sizeof(UnsignedBitsT) == sizeof(T),
                "The size of the unsigned type holding the bits of T must be the same as T");
  static_assert(::cuda::std::numeric_limits<T>::is_specialized,
                "Please also specialize cuda::std::numeric_limits for T");

  using UnsignedBits                       = UnsignedBitsT;
  static constexpr UnsignedBits LOWEST_KEY = UnsignedBits(0);
  static constexpr UnsignedBits MAX_KEY    = UnsignedBits(-1);

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleIn(UnsignedBits key)
  {
    return key;
  }

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleOut(UnsignedBits key)
  {
    return key;
  }

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::max()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Max()
  {
    UnsignedBits retval_bits = MAX_KEY;
    T retval;
    ::memcpy(&retval, &retval_bits, sizeof(T));
    return retval;
  }

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::lowest()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Lowest()
  {
    UnsignedBits retval_bits = LOWEST_KEY;
    T retval;
    ::memcpy(&retval, &retval_bits, sizeof(T));
    return retval;
  }

private:
  friend struct is_primitive_impl;

  static constexpr bool is_primitive = true;
};

template <typename UnsignedBitsT, typename T>
struct BaseTraits<SIGNED_INTEGER, true, UnsignedBitsT, T>
{
  static_assert(sizeof(UnsignedBitsT) == sizeof(T),
                "The size of the unsigned type holding the bits of T must be the same as T");
  static_assert(::cuda::std::numeric_limits<T>::is_specialized,
                "Please also specialize cuda::std::numeric_limits for T");

  using UnsignedBits = UnsignedBitsT;

  static constexpr UnsignedBits HIGH_BIT   = UnsignedBits(1) << ((sizeof(UnsignedBits) * 8) - 1);
  static constexpr UnsignedBits LOWEST_KEY = HIGH_BIT;
  static constexpr UnsignedBits MAX_KEY    = UnsignedBits(-1) ^ HIGH_BIT;

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleIn(UnsignedBits key)
  {
    return key ^ HIGH_BIT;
  };

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleOut(UnsignedBits key)
  {
    return key ^ HIGH_BIT;
  };

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::max()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Max()
  {
    UnsignedBits retval = MAX_KEY;
    return reinterpret_cast<T&>(retval);
  }

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::lowest()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Lowest()
  {
    UnsignedBits retval = LOWEST_KEY;
    return reinterpret_cast<T&>(retval);
  }

private:
  friend struct is_primitive_impl;

  static constexpr bool is_primitive = true;
};

template <typename UnsignedBitsT, typename T>
struct BaseTraits<FLOATING_POINT, true, UnsignedBitsT, T>
{
  static_assert(sizeof(UnsignedBitsT) == sizeof(T),
                "The size of the unsigned type holding the bits of T must be the same as T");
  static_assert(::cuda::std::numeric_limits<T>::is_specialized,
                "Please also specialize cuda::std::numeric_limits for T");
  static_assert(::cuda::is_floating_point_v<T>, "Please specialize cuda::is_floating_point_v for T");
  // Note: this is technically superfluous. cuda::is_floating_point is a using decl that the
  // user cannot specialize. There should be no scenario in which is_floating_point_v is
  // specialized but not is_floating_point.
  //
  // NOLINTNEXTLINE(cccl-modernize-type-traits)
  static_assert(::cuda::is_floating_point<T>::value, "Please also specialize cuda::is_floating_point for T");

  using UnsignedBits = UnsignedBitsT;

  static constexpr UnsignedBits HIGH_BIT   = UnsignedBits(1) << ((sizeof(UnsignedBits) * 8) - 1);
  static constexpr UnsignedBits LOWEST_KEY = UnsignedBits(-1);
  static constexpr UnsignedBits MAX_KEY    = UnsignedBits(-1) ^ HIGH_BIT;

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleIn(UnsignedBits key)
  {
    const UnsignedBits mask = (key & HIGH_BIT) ? UnsignedBits(-1) : HIGH_BIT;
    return key ^ mask;
  };

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleOut(UnsignedBits key)
  {
    const UnsignedBits mask = (key & HIGH_BIT) ? HIGH_BIT : UnsignedBits(-1);
    return key ^ mask;
  };

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::max()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Max()
  {
    return (::cuda::std::numeric_limits<T>::max)();
  }

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::lowest()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Lowest()
  {
    return ::cuda::std::numeric_limits<T>::lowest();
  }

private:
  friend struct is_primitive_impl;

  static constexpr bool is_primitive = true;
};
} // namespace detail

//! Use this class as base when specializing \ref NumericTraits for primitive signed/unsigned integers or floating-point
//! types.
template <Category Kind, bool Primitive, typename UnsignedBitsT, typename T>
using BaseTraits = detail::BaseTraits<Kind, Primitive, UnsignedBitsT, T>;

namespace detail
{
// Use the third argument to select built-in bases only for matching (T, T) pairs.
// Keep the base dependent so including this header does not instantiate its
// constants or numeric_limits until the corresponding traits are used.
template <typename T, typename U, typename = T>
struct numeric_traits_base
{
  using type _CCCL_NODEBUG = BaseTraits<NOT_A_NUMBER, false, T, T>;
};

template <typename T>
struct numeric_traits_base<T, T, char>
{
  using type _CCCL_NODEBUG =
    BaseTraits<::cuda::std::numeric_limits<T>::is_signed ? SIGNED_INTEGER : UNSIGNED_INTEGER, true, unsigned char, T>;
};

template <typename T>
struct numeric_traits_base<T, T, bool>
{
  using type _CCCL_NODEBUG = BaseTraits<UNSIGNED_INTEGER, true, typename UnitWord<T>::VolatileWord, T>;
};

// clang-format off
template <typename T> struct numeric_traits_base<T, T, signed char>         { using type _CCCL_NODEBUG = BaseTraits<SIGNED_INTEGER, true, unsigned char, T>; };
template <typename T> struct numeric_traits_base<T, T, short>               { using type _CCCL_NODEBUG = BaseTraits<SIGNED_INTEGER, true, unsigned short, T>; };
template <typename T> struct numeric_traits_base<T, T, int>                 { using type _CCCL_NODEBUG = BaseTraits<SIGNED_INTEGER, true, unsigned int, T>; };
template <typename T> struct numeric_traits_base<T, T, long>                { using type _CCCL_NODEBUG = BaseTraits<SIGNED_INTEGER, true, unsigned long, T>; };
template <typename T> struct numeric_traits_base<T, T, long long>           { using type _CCCL_NODEBUG = BaseTraits<SIGNED_INTEGER, true, unsigned long long, T>; };

template <typename T> struct numeric_traits_base<T, T, unsigned char>       { using type _CCCL_NODEBUG = BaseTraits<UNSIGNED_INTEGER, true, unsigned char, T>; };
template <typename T> struct numeric_traits_base<T, T, unsigned short>      { using type _CCCL_NODEBUG = BaseTraits<UNSIGNED_INTEGER, true, unsigned short, T>; };
template <typename T> struct numeric_traits_base<T, T, unsigned int>        { using type _CCCL_NODEBUG = BaseTraits<UNSIGNED_INTEGER, true, unsigned int, T>; };
template <typename T> struct numeric_traits_base<T, T, unsigned long>       { using type _CCCL_NODEBUG = BaseTraits<UNSIGNED_INTEGER, true, unsigned long, T>; };
template <typename T> struct numeric_traits_base<T, T, unsigned long long>  { using type _CCCL_NODEBUG = BaseTraits<UNSIGNED_INTEGER, true, unsigned long long, T>; };

template <typename T> struct numeric_traits_base<T, T, float>               { using type _CCCL_NODEBUG = BaseTraits<FLOATING_POINT, true, unsigned int, T>; };
template <typename T> struct numeric_traits_base<T, T, double>              { using type _CCCL_NODEBUG = BaseTraits<FLOATING_POINT, true, unsigned long long, T>; };
// clang-format on
} // namespace detail

//! Numeric type traits for radix sort key operations, decoupled lookback and tuning. You can specialize this template
//! for your own types if:
//! * There is an unsigned integral type of equal size
//! * The size of the type is smaller than 64bits
//! * The arithmetic throughput of the type is similar to other built-in types of the same size
//! For other types, if you want to use them with radix sort, please use the decomposer interface of the radix sort.
template <typename T, typename U = T>
struct NumericTraits : detail::numeric_traits_base<T, U>::type
{};

#  if _CCCL_HAS_INT128()
template <>
struct NumericTraits<__uint128_t>
{
  using T            = __uint128_t;
  using UnsignedBits = __uint128_t;

  static constexpr UnsignedBits LOWEST_KEY = UnsignedBits(0);
  static constexpr UnsignedBits MAX_KEY    = UnsignedBits(-1);

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleIn(UnsignedBits key)
  {
    return key;
  }

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleOut(UnsignedBits key)
  {
    return key;
  }

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::max()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Max()
  {
    return MAX_KEY;
  }

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::lowest()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Lowest()
  {
    return LOWEST_KEY;
  }

private:
  friend struct detail::is_primitive_impl;

  static constexpr bool is_primitive = false;
};

template <>
struct NumericTraits<__int128_t>
{
  using T            = __int128_t;
  using UnsignedBits = __uint128_t;

  static constexpr UnsignedBits HIGH_BIT   = UnsignedBits(1) << ((sizeof(UnsignedBits) * 8) - 1);
  static constexpr UnsignedBits LOWEST_KEY = HIGH_BIT;
  static constexpr UnsignedBits MAX_KEY    = UnsignedBits(-1) ^ HIGH_BIT;

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleIn(UnsignedBits key)
  {
    return key ^ HIGH_BIT;
  };

  _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE UnsignedBits TwiddleOut(UnsignedBits key)
  {
    return key ^ HIGH_BIT;
  };

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::max()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Max()
  {
    UnsignedBits retval = MAX_KEY;
    return reinterpret_cast<T&>(retval);
  }

  //! deprecated [Since 3.0]
  CCCL_DEPRECATED_BECAUSE("Use cuda::std::numeric_limits<T>::lowest()") _CCCL_HOST_DEVICE_API static _CCCL_FORCEINLINE T
  Lowest()
  {
    UnsignedBits retval = LOWEST_KEY;
    return reinterpret_cast<T&>(retval);
  }

private:
  friend struct detail::is_primitive_impl;

  static constexpr bool is_primitive = false;
};
#  endif // _CCCL_HAS_INT128()

// clang-format off
#  if _CCCL_HAS_NVFP16()
    template <typename T> struct NumericTraits<__half, T> :          BaseTraits<FLOATING_POINT, true, unsigned short, T> {};
#  endif // _CCCL_HAS_NVFP16()
#  if _CCCL_HAS_NVBF16()
    template <typename T> struct NumericTraits<__nv_bfloat16, T> :   BaseTraits<FLOATING_POINT, true, unsigned short, T> {};
#  endif // _CCCL_HAS_NVBF16()

#if _CCCL_HAS_NVFP8()
    template <typename T> struct NumericTraits<__nv_fp8_e4m3, T> :   BaseTraits<FLOATING_POINT, true, unsigned char, T> {};
    template <typename T> struct NumericTraits<__nv_fp8_e5m2, T> :   BaseTraits<FLOATING_POINT, true, unsigned char, T> {};
#endif // _CCCL_HAS_NVFP8()
// clang-format on

namespace detail
{
template <typename T>
struct Traits : NumericTraits<::cuda::std::remove_cv_t<T>>
{};
} // namespace detail

//! \brief Query type traits for radix sort key operations, decoupled lookback and tunings. To add support for your own
//! primitive types please specialize \ref NumericTraits.
template <typename T>
using Traits = detail::Traits<T>;

namespace detail
{
// we cannot befriend is_primitive on GCC < 11, since it's a template (bug)
struct is_primitive_impl
{
  // must be a struct instead of an alias, so the access of Traits<T>::is_primitive happens in the context of this class
  template <typename T>
  struct is_primitive : ::cuda::std::bool_constant<Traits<T>::is_primitive>
  {};
};
// This trait serves two purposes:
// 1. It is used for tunings to detect whether we have a build-in arithmetic type for which we can expect certain
// arithmetic throughput. E.g.: we expect all primitive types of the same size to show roughly similar performance.
// 2. Decoupled lookback uses this trait to determine whether there is a machine word twice the size of T which can be
// loaded/stored with a single instruction.
// TODO(bgruber): for 2. we should probably just check whether sizeof(T) * 2 <= sizeof(int128) (or 256-bit on SM100)
// Users must be able to hook into both scenarios with their custom types, so this trait must depend on cub::Traits
template <typename T>
struct is_primitive : is_primitive_impl::is_primitive<T>
{};

template <typename T>
inline constexpr bool is_primitive_v = is_primitive<T>::value;
} // namespace detail
#endif // _CCCL_DOXYGEN_INVOKED
CUB_NAMESPACE_END
