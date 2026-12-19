// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___THREAD_THREADING_SUPPORT_PTHREAD_H
#define _CUDA_STD___THREAD_THREADING_SUPPORT_PTHREAD_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

// Defines `__cccl_mutex_t`. An unknown pthread ABI disables the native lock and selects the ticket lock.
#include <cuda/std/__thread/threading_support_fallback.h>

#if _CCCL_NATIVE_MUTEX(PTHREAD)

#  include <nv/target>

#  include <pthread.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

static_assert(sizeof(__cccl_mutex_t) == sizeof(::pthread_mutex_t), "mutex storage must match pthread_mutex_t");
static_assert(alignof(__cccl_mutex_t) == alignof(::pthread_mutex_t), "mutex storage must match pthread_mutex_t");

_CCCL_HOST_API inline void __cccl_mutex_lock_host(__cccl_mutex_t* __mutex)
{
  ::pthread_mutex_lock(reinterpret_cast<::pthread_mutex_t*>(__mutex));
}

[[nodiscard]] _CCCL_HOST_API inline bool __cccl_mutex_trylock_host(__cccl_mutex_t* __mutex) noexcept
{
  return ::pthread_mutex_trylock(reinterpret_cast<::pthread_mutex_t*>(__mutex)) == 0;
}

_CCCL_HOST_API inline void __cccl_mutex_unlock_host(__cccl_mutex_t* __mutex) noexcept
{
  ::pthread_mutex_unlock(reinterpret_cast<::pthread_mutex_t*>(__mutex));
}

template <thread_scope _Sco>
_CCCL_HOST_DEVICE_API inline void __cccl_mutex_lock(__cccl_mutex_t* __mutex)
{
  NV_IF_ELSE_TARGET(NV_IS_HOST,
                    (__cccl_mutex_lock_host(__mutex);),
                    (__cccl_mutex_lock_atomic<_Sco, __cuda_atomic_device_backend>(__mutex);))
}

template <thread_scope _Sco>
[[nodiscard]] _CCCL_HOST_DEVICE_API inline bool __cccl_mutex_trylock(__cccl_mutex_t* __mutex) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_HOST,
                    (return __cccl_mutex_trylock_host(__mutex);),
                    (return __cccl_mutex_trylock_atomic<_Sco, __cuda_atomic_device_backend>(__mutex);))
}

template <thread_scope _Sco>
_CCCL_HOST_DEVICE_API inline void __cccl_mutex_unlock(__cccl_mutex_t* __mutex) noexcept
{
  NV_IF_ELSE_TARGET(NV_IS_HOST,
                    (__cccl_mutex_unlock_host(__mutex);),
                    (__cccl_mutex_unlock_atomic<_Sco, __cuda_atomic_device_backend>(__mutex);))
}

_CCCL_END_NAMESPACE_CUDA_STD

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_NATIVE_MUTEX(PTHREAD)

#endif // _CUDA_STD___THREAD_THREADING_SUPPORT_PTHREAD_H
