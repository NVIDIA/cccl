// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! Device-scope atomic operations on plain objects in global memory.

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

#if !_CCCL_HAS_NV_ATOMIC_BUILTINS()
#  include <cuda/__atomic/atomic.h>
#  include <cuda/std/__atomic/order.h>
#  include <cuda/std/__atomic/scopes.h>
#endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()

CUB_NAMESPACE_BEGIN

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document

namespace detail
{
// These functions use the compiler built-ins where available, because those compile a lot faster than <cuda/atomic>.
template <typename T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T atomic_load_acquire(T* ptr) noexcept
{
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  T res;
  __nv_atomic_load(ptr, &res, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
  return res;
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  return ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.load(::cuda::std::memory_order_acquire);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

template <typename T>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void atomic_store_relaxed(T* ptr, T val) noexcept
{
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  __nv_atomic_store(ptr, &val, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.store(val, ::cuda::std::memory_order_relaxed);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

template <typename T>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void atomic_store_release(T* ptr, T val) noexcept
{
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  __nv_atomic_store(ptr, &val, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.store(val, ::cuda::std::memory_order_release);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

template <typename T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T atomic_fetch_add_relaxed(T* ptr, T val) noexcept
{
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  return __nv_atomic_fetch_add(ptr, val, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  return ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.fetch_add(val, ::cuda::std::memory_order_relaxed);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

template <typename T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T atomic_fetch_add_acq_rel(T* ptr, T val) noexcept
{
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  return __nv_atomic_fetch_add(ptr, val, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  return ::cuda::atomic_ref<T, ::cuda::std::thread_scope_device>{*ptr}.fetch_add(val, ::cuda::std::memory_order_acq_rel);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}
} // namespace detail

#endif // _CCCL_DOXYGEN_INVOKED

CUB_NAMESPACE_END
