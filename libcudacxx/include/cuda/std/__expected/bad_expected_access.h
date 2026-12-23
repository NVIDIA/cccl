//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//
#ifndef _CUDA_STD___EXPECTED_BAD_EXPECTED_ACCESS_H
#define _CUDA_STD___EXPECTED_BAD_EXPECTED_ACCESS_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__exception/terminate.h> // IWYU pragma: keep
#include <cuda/std/__utility/forward.h> // IWYU pragma: keep
#include <cuda/std/__utility/move.h>

#include <nv/target>

#if _CCCL_HAS_EXCEPTIONS()
#  if __cpp_lib_expected >= 202202L
#    if _CCCL_HOST_STD_LIB(LIBCXX) && __has_include(<__expected/bad_expected_access.h>)
#      include <__expected/bad_expected_access.h> // for ::std::bad_expected_access
#    else // ^^^ _CCCL_HOST_STD_LIB(LIBCXX) ^^^ / vvv other host standard library vvv
#      include <expected>
#    endif // ^^^ other host standard library ^^^
#  else // ^^^ __cpp_lib_expected >= 202202L ^^^ / vvv __cpp_lib_expected < 202202L vvv
#    include <cuda/std/__host_stdlib/exception>
#  endif // ^^^ __cpp_lib_expected < 202202L ^^^
#endif // !_CCCL_HAS_EXCEPTIONS()

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

#if _CCCL_HAS_EXCEPTIONS()

#  if __cpp_lib_expected >= 202202L

using ::std::bad_expected_access;

#  else // ^^^ __cpp_lib_expected >= 202202L ^^^ / vvv __cpp_lib_expected < 202202L vvv

template <class _Err>
class bad_expected_access;

template <>
class bad_expected_access<void> : public ::std::exception
{
public:
  // The way this has been designed (by using a class template below) means that we'll already
  // have a profusion of these vtables in TUs, and the dynamic linker will already have a bunch
  // of work to do. So it is not worth hiding the <void> specialization in the dylib, given that
  // it adds deployment target restrictions.
  _CCCL_HOST_API const char* what() const noexcept override
  {
    return "bad access to cuda::std::expected";
  }
};

template <class _Err>
class bad_expected_access : public bad_expected_access<void>
{
public:
#    if _CCCL_CUDA_COMPILER(CLANG) // Clang needs this or it breaks with device only types
  _CCCL_HOST_DEVICE
#    endif // _CCCL_CUDA_COMPILER(CLANG)
  _CCCL_HIDE_FROM_ABI explicit bad_expected_access(_Err __e)
      : __unex_(::cuda::std::move(__e))
  {}

#    if _CCCL_CUDA_COMPILER(CLANG) // Clang needs this or it breaks with device only types
  _CCCL_HOST_DEVICE
#    endif // _CCCL_CUDA_COMPILER(CLANG)
  _CCCL_HIDE_FROM_ABI ~bad_expected_access() noexcept override
  {
    __unex_.~_Err();
  }

  _CCCL_API inline _Err& error() & noexcept
  {
    return __unex_;
  }

  _CCCL_API inline const _Err& error() const& noexcept
  {
    return __unex_;
  }

  _CCCL_API inline _Err&& error() && noexcept
  {
    return ::cuda::std::move(__unex_);
  }

  _CCCL_API inline const _Err&& error() const&& noexcept
  {
    return ::cuda::std::move(__unex_);
  }

private:
  _Err __unex_;
};
#  endif // ^^^ __cpp_lib_expected < 202202L ^^^

#endif // _CCCL_HAS_EXCEPTIONS()

template <class _Err, class _Arg>
[[noreturn]] _CCCL_API inline void __throw_bad_expected_access([[maybe_unused]] _Arg&& __arg)
{
#if _CCCL_HAS_EXCEPTIONS()
  NV_IF_ELSE_TARGET(NV_IS_HOST,
                    (throw ::cuda::std::bad_expected_access<_Err>(::cuda::std::forward<_Arg>(__arg));),
                    ((void) __arg; ::cuda::std::terminate();))
#else // ^^^ _CCCL_HAS_EXCEPTIONS() ^^^ / vvv !_CCCL_HAS_EXCEPTIONS() vvv
  ::cuda::std::terminate();
#endif // !_CCCL_HAS_EXCEPTIONS()
}

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___EXPECTED_BAD_EXPECTED_ACCESS_H
