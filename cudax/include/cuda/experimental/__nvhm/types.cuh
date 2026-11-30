//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDAX___NVHM_TYPES_CUH
#define _CUDAX___NVHM_TYPES_CUH

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cccl/prologue.h>

namespace cuda::experimental
{
//! @brief Wraps a sentinel value so that sentinel arguments cannot be passed in the wrong order.
//!
//! @tparam _Tp Type of the sentinel value
template <class _Tp>
struct __nvhm_sentinel
{
  //! @brief Wraps `__value`.
  //!
  //! @param[in] __value Sentinel value
  _CCCL_HOST_API explicit constexpr __nvhm_sentinel(_Tp __value)
      : __value{__value}
  {}

  //! @brief Returns the wrapped sentinel value.
  //!
  //! @return The sentinel value
  _CCCL_HOST_API constexpr operator _Tp() const
  {
    return __value;
  }

  _Tp __value; //!< Sentinel value
};

//! @brief Sentinel for empty key slots, mirroring `cuco::empty_key`.
//!
//! @tparam _Key Key type
template <class _Key>
struct empty_key : __nvhm_sentinel<_Key>
{
  //! @brief Constructs an empty-key sentinel.
  //!
  //! @param[in] __value Sentinel key
  _CCCL_HOST_API explicit constexpr empty_key(_Key __value)
      : __nvhm_sentinel<_Key>(__value)
  {}
};

//! @brief Sentinel for empty mapped values, mirroring `cuco::empty_value`.
//!
//! @tparam _Tp Mapped value type
template <class _Tp>
struct empty_value : __nvhm_sentinel<_Tp>
{
  //! @brief Constructs an empty-value sentinel.
  //!
  //! @param[in] __value Sentinel value
  _CCCL_HOST_API explicit constexpr empty_value(_Tp __value)
      : __nvhm_sentinel<_Tp>(__value)
  {}
};

//! @brief Sentinel for erased key slots, mirroring `cuco::erased_key`.
//!
//! @tparam _Key Key type
template <class _Key>
struct erased_key : __nvhm_sentinel<_Key>
{
  //! @brief Constructs an erased-key sentinel.
  //!
  //! @param[in] __value Sentinel key
  _CCCL_HOST_API explicit constexpr erased_key(_Key __value)
      : __nvhm_sentinel<_Key>(__value)
  {}
};
} // namespace cuda::experimental

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDAX___NVHM_TYPES_CUH
