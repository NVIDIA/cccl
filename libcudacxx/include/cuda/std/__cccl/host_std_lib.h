//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CCCL_HOST_STD_LIB_H
#define __CCCL_HOST_STD_LIB_H

#include <cuda/std/__cccl/compiler.h>
#include <cuda/std/__cccl/preprocessor.h>
#include <cuda/std/__cccl/system_header.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#define _CCCL_HOST_STD_LIB_LIBSTDCXX(...) 0
#define _CCCL_HOST_STD_LIB_LIBCXX(...)    0
#define _CCCL_HOST_STD_LIB_STL(...)       0

// include a minimal header
#if __has_include(<version>)
#  include <version>
#elif __has_include(<ciso646>)
#  include <ciso646>
#endif // ^^^ __has_include(<ciso646>) ^^^

#if _CCCL_HOSTED()
#  define _CCCL_HOST_STD_LIB(...) _CCCL_VERSION_COMPARE(_CCCL_HOST_STD_LIB_##__VA_ARGS__)
#  ifdef _MSVC_STL_VERSION
#    undef _CCCL_HOST_STD_LIB_STL
#    define _CCCL_HOST_STD_LIB_STL(_QUERY, ...) _QUERY(_CCCL_MAKE_VERSION, _MSVC_STL_VERSION, 0, __VA_ARGS__)
#  elif defined(__GLIBCXX__)
#    undef _CCCL_HOST_STD_LIB_LIBSTDCXX
#    define _CCCL_HOST_STD_LIB_LIBSTDCXX(_QUERY, ...) _QUERY(_CCCL_MAKE_VERSION, _GLIBCXX_RELEASE, 0, __VA_ARGS__)
#  elif defined(_LIBCPP_VERSION)
#    undef _CCCL_HOST_STD_LIB_LIBCXX
// since llvm-16, the version scheme has been changed from MMppp to MMmmpp
#    if _LIBCPP_VERSION / 10000 < 2
#      define _CCCL_HOST_STD_LIB_LIBCXX(_QUERY, ...) _QUERY(_CCCL_MAKE_VERSION, _LIBCPP_VERSION / 1000, 0, __VA_ARGS__)
#    else
#      define _CCCL_HOST_STD_LIB_LIBCXX(_QUERY, ...) \
        _QUERY(_CCCL_MAKE_VERSION, _LIBCPP_VERSION / 10000, (_LIBCPP_VERSION / 100) % 100, __VA_ARGS__)
#    endif
#  endif // ^^^ _LIBCPP_VERSION ^^^
#else // ^^^ _CCCL_HOSTED() ^^^ / vvv !_CCCL_HOSTED() vvv
// A freestanding environment never detects a host standard library.
#  define _CCCL_HOST_STD_LIB(...) 0
#endif // ^^^ !_CCCL_HOSTED() ^^^

#if _CCCL_HOST_STD_LIB(LIBSTDCXX) || _CCCL_HOST_STD_LIB(LIBCXX) || _CCCL_HOST_STD_LIB(STL)
#  define _CCCL_HAS_HOST_STD_LIB() 1
#else // ^^^ hast host std lib ^^^ / vvv no host std lib vvv
#  define _CCCL_HAS_HOST_STD_LIB() 0
#endif // ^^^ no host std lib ^^^

#endif // __CCCL_HOST_STD_LIB_H
