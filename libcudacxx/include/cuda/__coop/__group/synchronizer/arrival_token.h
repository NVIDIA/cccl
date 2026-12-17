//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_SYNCHRONIZER_ARRIVAL_TOKEN_H
#define _CUDA___COOP___GROUP_SYNCHRONIZER_ARRIVAL_TOKEN_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/std/__utility/exchange.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! @brief The arrival token type for groups that do not support separate arrive and wait operations.
struct _CCCL_TYPE_VISIBILITY_DEFAULT disabled_arrival_token
{
  // An explicit constructor prevents aggregate initialization in C++17.
  explicit disabled_arrival_token()                                = delete;
  disabled_arrival_token(const disabled_arrival_token&)            = delete;
  disabled_arrival_token(disabled_arrival_token&&)                 = delete;
  disabled_arrival_token& operator=(const disabled_arrival_token&) = delete;
  disabled_arrival_token& operator=(disabled_arrival_token&&)      = delete;
};

template <class _Tp, class _SynchronizerInstanceTag>
class __int_arrival_token
{
  _Tp __value_;

public:
  __int_arrival_token() = delete;

  _CCCL_DEVICE_API constexpr __int_arrival_token(_Tp __v)
      : __value_{__v}
  {}

  __int_arrival_token(const __int_arrival_token&) = delete;

  _CCCL_HIDE_FROM_ABI constexpr __int_arrival_token(__int_arrival_token&&) = default;

  __int_arrival_token& operator=(const __int_arrival_token&) = delete;

  _CCCL_HIDE_FROM_ABI constexpr __int_arrival_token& operator=(__int_arrival_token&&) = default;

  [[nodiscard]] _CCCL_DEVICE_API constexpr _Tp __value() const
  {
    return __value_;
  }
};

template <class _SynchronizerInstanceTag>
class __dummy_arrival_token
{
#  ifdef CCCL_ENABLE_DEVICE_ASSERTIONS
  static constexpr ::cuda::std::uint32_t __valid_value   = 0xdead'beef;
  static constexpr ::cuda::std::uint32_t __invalid_value = 0xfeeb'daed;

  ::cuda::std::uint32_t __value_ = __valid_value;
#  endif // CCCL_ENABLE_DEVICE_ASSERTIONS

public:
  _CCCL_HIDE_FROM_ABI explicit constexpr __dummy_arrival_token() = default;

  __dummy_arrival_token(const __dummy_arrival_token&) = delete;

  __dummy_arrival_token& operator=(const __dummy_arrival_token&) = delete;

#  ifdef CCCL_ENABLE_DEVICE_ASSERTIONS
  // NOLINTNEXTLINE(performance-noexcept-move-constructor)
  _CCCL_DEVICE_API constexpr __dummy_arrival_token(__dummy_arrival_token&& __other)
      : __value_{::cuda::std::exchange(__other.__value_, ::cuda::std::uint32_t{__invalid_value})}
  {}

  // NOLINTNEXTLINE(performance-noexcept-move-constructor)
  _CCCL_DEVICE_API constexpr __dummy_arrival_token& operator=(__dummy_arrival_token&& __other)
  {
    __value_ = ::cuda::std::exchange(__other.__value_, ::cuda::std::uint32_t{__invalid_value});
    return *this;
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr bool __is_valid() const
  {
    return __value_ == ::cuda::std::uint32_t{__valid_value};
  }
#  else // ^^^ CCCL_ENABLE_DEVICE_ASSERTIONS ^^^ / vvv !CCCL_ENABLE_DEVICE_ASSERTIONS vvv
  _CCCL_HIDE_FROM_ABI constexpr __dummy_arrival_token(__dummy_arrival_token&&) = default;

  _CCCL_HIDE_FROM_ABI constexpr __dummy_arrival_token& operator=(__dummy_arrival_token&&) = default;

  [[nodiscard]] _CCCL_DEVICE_API constexpr bool __is_valid() const
  {
    return true;
  }
#  endif // ^^^ !CCCL_ENABLE_DEVICE_ASSERTIONS ^^^
};

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___GROUP_SYNCHRONIZER_ARRIVAL_TOKEN_H
