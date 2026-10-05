// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___THREAD_THREADING_SUPPORT_H
#define _CUDA_STD___THREAD_THREADING_SUPPORT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

// Ticket lock first. With no native mutex this header aliases `__cccl_mutex_lock` to it. Otherwise the platform
// header included below defines `__cccl_mutex_lock` and calls the ticket lock on device.
#include <cuda/std/__thread/threading_support_fallback.h>

// A host mutex, when there is one, comes from the platform header.
#if _CCCL_NATIVE_MUTEX(PTHREAD)
#  include <cuda/std/__thread/threading_support_pthread.h>
#elif _CCCL_NATIVE_MUTEX(SRWLOCK)
#  include <cuda/std/__thread/threading_support_win32.h>
#endif // host mutex

#endif // _CUDA_STD___THREAD_THREADING_SUPPORT_H
