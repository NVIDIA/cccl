//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___ATOMIC_TYPES_SMALL_H
#define _CUDA_STD___ATOMIC_TYPES_SMALL_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__atomic/functions/generic_rmw.h>
#include <cuda/std/__atomic/order.h>
#include <cuda/std/__atomic/types/base.h>
#include <cuda/std/__atomic/types/common.h>
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_extended_floating_point.h>
#include <cuda/std/__type_traits/is_signed.h>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// manipulated by PTX without any performance overhead
template <typename _Tp>
using __atomic_small_proxy_t _CCCL_NODEBUG = conditional_t<is_signed_v<_Tp>, int32_t, uint32_t>;

// Arithmetic conversions to/from proxy types
template <class _Tp, enable_if_t<is_arithmetic_v<_Tp>, int> = 0>
_CCCL_HOST_DEVICE_API constexpr __atomic_small_proxy_t<_Tp> __atomic_small_to_32(_Tp __val)
{
  return static_cast<__atomic_small_proxy_t<_Tp>>(__val);
}

template <class _Tp, enable_if_t<is_arithmetic_v<_Tp>, int> = 0>
_CCCL_HOST_DEVICE_API constexpr _Tp __atomic_small_from_32(__atomic_small_proxy_t<_Tp> __val)
{
  return static_cast<_Tp>(__val);
}

// Non-arithmetic conversion to/from proxy types
template <class _Tp, enable_if_t<!is_arithmetic_v<_Tp>, int> = 0>
_CCCL_HOST_DEVICE_API __atomic_small_proxy_t<_Tp> __atomic_small_to_32(_Tp __val)
{
  __atomic_small_proxy_t<_Tp> __temp{};
  ::cuda::std::memcpy(::cuda::std::addressof(__temp), ::cuda::std::addressof(__val), sizeof(_Tp));
  return __temp;
}

_CCCL_DIAG_PUSH
#if _CCCL_COMPILER(GCC, >=, 8)
_CCCL_DIAG_SUPPRESS_GCC("-Wclass-memaccess")
#endif

template <class _Tp, enable_if_t<!is_arithmetic_v<_Tp>, int> = 0>
_CCCL_HOST_DEVICE_API _Tp __atomic_small_from_32(__atomic_small_proxy_t<_Tp> __val)
{
  // GCC starting with GCC8 warns about our extended floating point types having protected data members
  _Tp __temp{};
  ::cuda::std::memcpy(::cuda::std::addressof(__temp), ::cuda::std::addressof(__val), sizeof(_Tp));
  return __temp;
}

_CCCL_DIAG_POP

template <typename _Tp>
struct __atomic_small_storage
{
  using __underlying_t _CCCL_NODEBUG  = _Tp;
  using __proxy_t _CCCL_NODEBUG       = __atomic_small_proxy_t<_Tp>;
  static constexpr __atomic_tag __tag = __atomic_tag::__atomic_small_tag;

  _CCCL_HOST_DEVICE_API constexpr explicit __atomic_small_storage() noexcept
      : __a_value{__proxy_t{}}
  {}

  _CCCL_HOST_DEVICE_API constexpr explicit __atomic_small_storage(_Tp __value) noexcept
      : __a_value{::cuda::std::__atomic_small_to_32(__value)}
  {}

  __atomic_storage<__proxy_t> __a_value;
};

template <typename _Sto, typename _Up, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API void __atomic_init_dispatch(_Sto* __a, _Up __val)
{
  ::cuda::std::__atomic_init_dispatch(::cuda::std::addressof(__a->__a_value), ::cuda::std::__atomic_small_to_32(__val));
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API void __atomic_store_dispatch(_Sto* __a, _Up __val, memory_order __order, _Sco = {})
{
  ::cuda::std::__atomic_store_dispatch(
    ::cuda::std::addressof(__a->__a_value), ::cuda::std::__atomic_small_to_32(__val), __order, _Sco{});
}

template <typename _Sto, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_load_dispatch(const _Sto* __a, memory_order __order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  return ::cuda::std::__atomic_small_from_32<_Tp>(
    ::cuda::std::__atomic_load_dispatch(::cuda::std::addressof(__a->__a_value), __order, _Sco{}));
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_exchange_dispatch(_Sto* __a, _Up __value, memory_order __order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  return ::cuda::std::__atomic_small_from_32<_Tp>(::cuda::std::__atomic_exchange_dispatch(
    ::cuda::std::addressof(__a->__a_value), ::cuda::std::__atomic_small_to_32(__value), __order, _Sco{}));
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API bool __atomic_compare_exchange_weak_dispatch(
  _Sto* __a, _Up* __expected, _Up __value, memory_order __success, memory_order __failure, _Sco = {})
{
  using _Tp            = __atomic_underlying_t<_Sto>;
  auto __temp_expected = ::cuda::std::__atomic_small_to_32(*__expected);
  auto const __ret     = ::cuda::std::__atomic_compare_exchange_weak_dispatch(
    ::cuda::std::addressof(__a->__a_value),
    ::cuda::std::addressof(__temp_expected),
    ::cuda::std::__atomic_small_to_32(__value),
    __success,
    __failure,
    _Sco{});
  if (__ret)
  {
    return true;
  }
  auto const __actual = ::cuda::std::__atomic_small_from_32<_Tp>(__temp_expected);
  if (0 == ::cuda::std::__atomic_memcmp(::cuda::std::addressof(__actual), __expected, sizeof(_Tp)))
  {
    // The stored word holds the expected value, but its bits above _Tp are not the extension of that value: a
    // wrapping fetch_add or fetch_sub leaves them as the carry or borrow left them. Exchange against the stored word.
    if (::cuda::std::__atomic_compare_exchange_weak_dispatch(
          ::cuda::std::addressof(__a->__a_value),
          ::cuda::std::addressof(__temp_expected),
          ::cuda::std::__atomic_small_to_32(__value),
          __success,
          __failure,
          _Sco{}))
    {
      return true;
    }
  }
  *__expected = ::cuda::std::__atomic_small_from_32<_Tp>(__temp_expected);
  return false;
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API bool __atomic_compare_exchange_strong_dispatch(
  _Sto* __a, _Up* __expected, _Up __value, memory_order __success, memory_order __failure, _Sco = {})
{
  using _Tp        = __atomic_underlying_t<_Sto>;
  auto const __old = *__expected;
  while (true)
  {
    if (::cuda::std::__atomic_compare_exchange_weak_dispatch(__a, __expected, __value, __success, __failure, _Sco{}))
    {
      return true;
    }
    if (0 != ::cuda::std::__atomic_memcmp(::cuda::std::addressof(__old), __expected, sizeof(_Tp)))
    {
      return false;
    }
  }
}

template <class _Sto, class _Up, class _Sco, class _Op>
_CCCL_HOST_DEVICE_API auto __atomic_small_fetch_update(_Sto* __a, _Up __val, memory_order __order, _Sco, _Op __op)
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  auto __expected =
    ::cuda::std::__atomic_load_dispatch(::cuda::std::addressof(__a->__a_value), memory_order_relaxed, _Sco{});
  while (true)
  {
    const auto __old     = ::cuda::std::__atomic_small_from_32<_Tp>(__expected);
    const auto __desired = ::cuda::std::__atomic_small_to_32(__op(__val, __old));
    if (::cuda::std::__atomic_compare_exchange_weak_dispatch(
          ::cuda::std::addressof(__a->__a_value),
          ::cuda::std::addressof(__expected),
          __desired,
          __order,
          __order,
          _Sco{}))
    {
      return __old;
    }
  }
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_add_dispatch(_Sto* __a, _Up __delta, memory_order __order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  if constexpr (__atomic_is_small_floating_point_v<_Tp>)
  {
    return ::cuda::std::__atomic_small_fetch_update(__a, __delta, __order, _Sco{}, __cuda_atomic_op_fetch_add{});
  }
  else
  {
    return ::cuda::std::__atomic_small_from_32<_Tp>(::cuda::std::__atomic_fetch_add_dispatch(
      ::cuda::std::addressof(__a->__a_value), ::cuda::std::__atomic_small_to_32(__delta), __order, _Sco{}));
  }
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_sub_dispatch(_Sto* __a, _Up __delta, memory_order __order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  if constexpr (__atomic_is_small_floating_point_v<_Tp>)
  {
    return ::cuda::std::__atomic_small_fetch_update(__a, __delta, __order, _Sco{}, __cuda_atomic_op_fetch_sub{});
  }
  else
  {
    return ::cuda::std::__atomic_small_from_32<_Tp>(::cuda::std::__atomic_fetch_sub_dispatch(
      ::cuda::std::addressof(__a->__a_value), ::cuda::std::__atomic_small_to_32(__delta), __order, _Sco{}));
  }
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_and_dispatch(_Sto* __a, _Up __pattern, memory_order __order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  return ::cuda::std::__atomic_small_from_32<_Tp>(::cuda::std::__atomic_fetch_and_dispatch(
    ::cuda::std::addressof(__a->__a_value), ::cuda::std::__atomic_small_to_32(__pattern), __order, _Sco{}));
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_or_dispatch(_Sto* __a, _Up __pattern, memory_order __order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  return ::cuda::std::__atomic_small_from_32<_Tp>(::cuda::std::__atomic_fetch_or_dispatch(
    ::cuda::std::addressof(__a->__a_value), ::cuda::std::__atomic_small_to_32(__pattern), __order, _Sco{}));
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_xor_dispatch(_Sto* __a, _Up __pattern, memory_order __order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp = __atomic_underlying_t<_Sto>;
  return ::cuda::std::__atomic_small_from_32<_Tp>(::cuda::std::__atomic_fetch_xor_dispatch(
    ::cuda::std::addressof(__a->__a_value), ::cuda::std::__atomic_small_to_32(__pattern), __order, _Sco{}));
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_max_dispatch(_Sto* __a, _Up __val, memory_order __order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp                                             = __atomic_underlying_t<_Sto>;
  constexpr bool __is_supported_extended_floating_point = __is_extended_floating_point_v<_Tp> && sizeof(_Tp) == 2;
  static_assert(is_integral_v<_Tp> || __is_supported_extended_floating_point);
  // Compare as _Tp: a wrapping fetch_add or fetch_sub can leave bits above _Tp in the 32-bit storage, so the 32-bit
  // operation on the stored word would not compare the values
  auto __expected =
    ::cuda::std::__atomic_load_dispatch(::cuda::std::addressof(__a->__a_value), memory_order_relaxed, _Sco{});
  while (true)
  {
    const auto __old     = ::cuda::std::__atomic_small_from_32<_Tp>(__expected);
    const auto __desired = ::cuda::std::__cuda_atomic_less(__old, _Tp(__val)) ? _Tp(__val) : __old;
    if (::cuda::std::__atomic_compare_exchange_strong_dispatch(
          ::cuda::std::addressof(__a->__a_value),
          ::cuda::std::addressof(__expected),
          ::cuda::std::__atomic_small_to_32(__desired),
          __order,
          __order,
          _Sco{}))
    {
      return __old;
    }
  }
}

template <typename _Sto, typename _Up, typename _Sco, __atomic_storage_is_small<_Sto> = 0>
_CCCL_HOST_DEVICE_API auto __atomic_fetch_min_dispatch(_Sto* __a, _Up __val, memory_order __order, _Sco = {})
  -> __atomic_underlying_t<_Sto>
{
  using _Tp                                             = __atomic_underlying_t<_Sto>;
  constexpr bool __is_supported_extended_floating_point = __is_extended_floating_point_v<_Tp> && sizeof(_Tp) == 2;
  static_assert(is_integral_v<_Tp> || __is_supported_extended_floating_point);
  // Compare as _Tp: a wrapping fetch_add or fetch_sub can leave bits above _Tp in the 32-bit storage, so the 32-bit
  // operation on the stored word would not compare the values
  auto __expected =
    ::cuda::std::__atomic_load_dispatch(::cuda::std::addressof(__a->__a_value), memory_order_relaxed, _Sco{});
  while (true)
  {
    const auto __old     = ::cuda::std::__atomic_small_from_32<_Tp>(__expected);
    const auto __desired = ::cuda::std::__cuda_atomic_less(_Tp(__val), __old) ? _Tp(__val) : __old;
    if (::cuda::std::__atomic_compare_exchange_strong_dispatch(
          ::cuda::std::addressof(__a->__a_value),
          ::cuda::std::addressof(__expected),
          ::cuda::std::__atomic_small_to_32(__desired),
          __order,
          __order,
          _Sco{}))
    {
      return __old;
    }
  }
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___ATOMIC_TYPES_SMALL_H
