//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___BARRIER_SHARED_MBARRIER_H
#define _CUDA___BARRIER_SHARED_MBARRIER_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC) && _CCCL_CUDACC_AT_LEAST(13, 4)
#  include <cuda/__memory/address_space.h>
#  include <cuda/__ptx/instructions/mbarrier_arrive.h>
#  include <cuda/__ptx/instructions/mbarrier_complete_tx.h>
#  include <cuda/__ptx/instructions/mbarrier_expect_tx.h>
#  include <cuda/__ptx/instructions/mbarrier_init.h>
#  include <cuda/__ptx/instructions/mbarrier_inval.h>
#  include <cuda/__ptx/instructions/mbarrier_wait.h>
#  include <cuda/__ptx/ptx_dot_variants.h>
#  include <cuda/__ptx/ptx_helper_functions.h>
#  include <cuda/std/__atomic/scopes.h>
#  include <cuda/std/__cccl/assert.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/cstdint>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

template <thread_scope _Scope>
class __shared_mbarrier_impl
{
  static_assert(_Scope == thread_scope_block || _Scope == thread_scope_cluster,
                "shared_memory_barrier supports only block or cluster scope");
  ::cuda::std::uint64_t __barrier_;

  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr auto __scope() noexcept
    -> ::cuda::ptx::scope_t<_Scope == thread_scope_block ? ::cuda::ptx::dot_scope::cta : ::cuda::ptx::dot_scope::cluster>
  {
    return {};
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint64_t* __local_native_handle() const noexcept
  {
    // Cluster synchronization scope does not make .shared::cta instructions legal on a remote barrier.
    _CCCL_ASSERT(::cuda::device::is_object_from(__barrier_, ::cuda::device::address_space::shared),
                 "shared_memory_barrier operation requires shared memory in the calling block");
    return __native_handle();
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint64_t* __cluster_native_handle() const noexcept
  {
    _CCCL_ASSERT(::cuda::device::is_object_from(__barrier_, ::cuda::device::address_space::cluster_shared),
                 "remote shared_memory_barrier operation requires shared memory in the calling cluster");
    return __native_handle();
  }

public:
  struct __wait_status
  {
    bool __complete;
    bool __report_predicate;
    ::cuda::std::uint8_t __report_value;
  };

  using __arrival_token = ::cuda::std::uint64_t;

  _CCCL_HIDE_FROM_ABI __shared_mbarrier_impl() = default;

  [[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::std::uint64_t& __storage_ref() noexcept
  {
    return __barrier_;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API const ::cuda::std::uint64_t& __storage_ref() const noexcept
  {
    return __barrier_;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::std::uint64_t* __native_handle() noexcept
  {
    return &__barrier_;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API ::cuda::std::uint64_t* __native_handle() const noexcept
  {
    return const_cast<::cuda::std::uint64_t*>(&__barrier_);
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __init_status_reporting(::cuda::std::uint32_t __count)
  {
    ::cuda::ptx::mbarrier_init(::cuda::ptx::layout_v1, __local_native_handle(), __count);
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __inval()
  {
    ::cuda::ptx::mbarrier_inval(__local_native_handle());
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __arrival_token __arrive(::cuda::std::ptrdiff_t __update)
  {
    return ::cuda::ptx::mbarrier_arrive(
      ::cuda::ptx::sem_release,
      __scope(),
      ::cuda::ptx::space_shared,
      __local_native_handle(),
      static_cast<::cuda::std::uint32_t>(__update));
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __remote_arrive(::cuda::std::ptrdiff_t __update)
  {
    ::cuda::ptx::mbarrier_arrive(
      ::cuda::ptx::sem_release,
      ::cuda::ptx::scope_cluster,
      ::cuda::ptx::space_cluster,
      __cluster_native_handle(),
      static_cast<::cuda::std::uint32_t>(__update));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __test_wait(__arrival_token __token) const
  {
    return ::cuda::ptx::mbarrier_test_wait(::cuda::ptx::sem_acquire, __scope(), __local_native_handle(), __token);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __try_wait(__arrival_token __token) const
  {
    return ::cuda::ptx::mbarrier_try_wait(::cuda::ptx::sem_acquire, __scope(), __local_native_handle(), __token);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __try_wait(__arrival_token __token, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    return ::cuda::ptx::mbarrier_try_wait(
      ::cuda::ptx::sem_acquire, __scope(), __local_native_handle(), __token, __suspend_time_hint);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __wait_status __test_wait_status(__arrival_token __token) const
  {
    bool __report_predicate             = false;
    ::cuda::std::uint8_t __report_value = 0;
    const bool __complete               = ::cuda::ptx::mbarrier_test_wait(
      ::cuda::ptx::mbarrier_phase_primary,
      ::cuda::ptx::sem_acquire,
      __scope(),
      __report_predicate,
      __report_value,
      __local_native_handle(),
      __token);
    return {__complete, __report_predicate, __report_value};
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __wait_status __try_wait_status(__arrival_token __token) const
  {
    bool __report_predicate             = false;
    ::cuda::std::uint8_t __report_value = 0;
    const bool __complete               = ::cuda::ptx::mbarrier_try_wait(
      ::cuda::ptx::mbarrier_phase_primary,
      ::cuda::ptx::sem_acquire,
      __scope(),
      __report_predicate,
      __report_value,
      __local_native_handle(),
      __token);
    return {__complete, __report_predicate, __report_value};
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __wait_status
  __try_wait_status(__arrival_token __token, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    bool __report_predicate             = false;
    ::cuda::std::uint8_t __report_value = 0;
    const bool __complete               = ::cuda::ptx::mbarrier_try_wait(
      ::cuda::ptx::mbarrier_phase_primary,
      ::cuda::ptx::sem_acquire,
      __scope(),
      __report_predicate,
      __report_value,
      __local_native_handle(),
      __token,
      __suspend_time_hint);
    return {__complete, __report_predicate, __report_value};
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __test_wait_phase(::cuda::std::uint32_t __phase) const
  {
    return ::cuda::ptx::mbarrier_test_wait_parity(::cuda::ptx::sem_acquire, __scope(), __local_native_handle(), __phase);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __try_wait_phase(::cuda::std::uint32_t __phase) const
  {
    return ::cuda::ptx::mbarrier_try_wait_parity(::cuda::ptx::sem_acquire, __scope(), __local_native_handle(), __phase);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __try_wait_phase(::cuda::std::uint32_t __phase, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    return ::cuda::ptx::mbarrier_try_wait_parity(
      ::cuda::ptx::sem_acquire, __scope(), __local_native_handle(), __phase, __suspend_time_hint);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __wait_status
  __test_wait_phase_status(::cuda::std::uint32_t __phase) const
  {
    bool __report_predicate             = false;
    ::cuda::std::uint8_t __report_value = 0;
    const bool __complete               = ::cuda::ptx::mbarrier_test_wait_parity(
      ::cuda::ptx::mbarrier_phase_primary,
      ::cuda::ptx::sem_acquire,
      __scope(),
      __report_predicate,
      __report_value,
      __local_native_handle(),
      __phase);
    return {__complete, __report_predicate, __report_value};
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __wait_status
  __try_wait_phase_status(::cuda::std::uint32_t __phase) const
  {
    bool __report_predicate             = false;
    ::cuda::std::uint8_t __report_value = 0;
    const bool __complete               = ::cuda::ptx::mbarrier_try_wait_parity(
      ::cuda::ptx::mbarrier_phase_primary,
      ::cuda::ptx::sem_acquire,
      __scope(),
      __report_predicate,
      __report_value,
      __local_native_handle(),
      __phase);
    return {__complete, __report_predicate, __report_value};
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __wait_status
  __try_wait_phase_status(::cuda::std::uint32_t __phase, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    bool __report_predicate             = false;
    ::cuda::std::uint8_t __report_value = 0;
    const bool __complete               = ::cuda::ptx::mbarrier_try_wait_parity(
      ::cuda::ptx::mbarrier_phase_primary,
      ::cuda::ptx::sem_acquire,
      __scope(),
      __report_predicate,
      __report_value,
      __local_native_handle(),
      __phase,
      __suspend_time_hint);
    return {__complete, __report_predicate, __report_value};
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __test_wait_conditional_phase(::cuda::std::uint32_t __phase) const
  {
    return ::cuda::ptx::mbarrier_test_wait_parity(
      ::cuda::ptx::mbarrier_phase_conditional, ::cuda::ptx::sem_acquire, __scope(), __local_native_handle(), __phase);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __try_wait_conditional_phase(::cuda::std::uint32_t __phase) const
  {
    return ::cuda::ptx::mbarrier_try_wait_parity(
      ::cuda::ptx::mbarrier_phase_conditional, ::cuda::ptx::sem_acquire, __scope(), __local_native_handle(), __phase);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __try_wait_conditional_phase(::cuda::std::uint32_t __phase, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    return ::cuda::ptx::mbarrier_try_wait_parity(
      ::cuda::ptx::mbarrier_phase_conditional,
      ::cuda::ptx::sem_acquire,
      __scope(),
      __local_native_handle(),
      __phase,
      __suspend_time_hint);
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __arrive_and_drop()
  {
    (void) ::cuda::ptx::mbarrier_arrive_drop(
      ::cuda::ptx::sem_release, __scope(), ::cuda::ptx::space_shared, __local_native_handle(), 1);
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __expect_tx(::cuda::std::ptrdiff_t __transaction_count_update)
  {
    ::cuda::ptx::mbarrier_expect_tx(
      ::cuda::ptx::sem_relaxed,
      __scope(),
      ::cuda::ptx::space_shared,
      __local_native_handle(),
      static_cast<::cuda::std::uint32_t>(__transaction_count_update));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __arrival_token
  __arrive_tx(::cuda::std::ptrdiff_t __arrive_count_update, ::cuda::std::ptrdiff_t __transaction_count_update)
  {
    if (__arrive_count_update == 1)
    {
      return ::cuda::ptx::mbarrier_arrive_expect_tx(
        ::cuda::ptx::sem_release,
        __scope(),
        ::cuda::ptx::space_shared,
        __local_native_handle(),
        static_cast<::cuda::std::uint32_t>(__transaction_count_update));
    }

    __expect_tx(__transaction_count_update);
    return __arrive(__arrive_count_update);
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __remote_expect_tx(::cuda::std::ptrdiff_t __transaction_count_update)
  {
    ::cuda::ptx::mbarrier_expect_tx(
      ::cuda::ptx::sem_relaxed,
      ::cuda::ptx::scope_cluster,
      ::cuda::ptx::space_cluster,
      __cluster_native_handle(),
      static_cast<::cuda::std::uint32_t>(__transaction_count_update));
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  __remote_arrive_tx(::cuda::std::ptrdiff_t __arrive_count_update, ::cuda::std::ptrdiff_t __transaction_count_update)
  {
    auto* __handle = __cluster_native_handle();
    if (__arrive_count_update == 1)
    {
      ::cuda::ptx::mbarrier_arrive_expect_tx(
        ::cuda::ptx::sem_release,
        ::cuda::ptx::scope_cluster,
        ::cuda::ptx::space_cluster,
        __handle,
        static_cast<::cuda::std::uint32_t>(__transaction_count_update));
    }
    else
    {
      ::cuda::ptx::mbarrier_expect_tx(
        ::cuda::ptx::sem_relaxed,
        ::cuda::ptx::scope_cluster,
        ::cuda::ptx::space_cluster,
        __handle,
        static_cast<::cuda::std::uint32_t>(__transaction_count_update));
      ::cuda::ptx::mbarrier_arrive(
        ::cuda::ptx::sem_release,
        ::cuda::ptx::scope_cluster,
        ::cuda::ptx::space_cluster,
        __handle,
        static_cast<::cuda::std::uint32_t>(__arrive_count_update));
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __complete_tx(::cuda::std::ptrdiff_t __transaction_count_update)
  {
    ::cuda::ptx::mbarrier_complete_tx(
      ::cuda::ptx::sem_relaxed,
      __scope(),
      ::cuda::ptx::space_shared,
      __local_native_handle(),
      static_cast<::cuda::std::uint32_t>(__transaction_count_update));
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __remote_complete_tx(::cuda::std::ptrdiff_t __transaction_count_update)
  {
    ::cuda::ptx::mbarrier_complete_tx(
      ::cuda::ptx::sem_relaxed,
      ::cuda::ptx::scope_cluster,
      ::cuda::ptx::space_cluster,
      __cluster_native_handle(),
      static_cast<::cuda::std::uint32_t>(__transaction_count_update));
  }
};

static_assert(sizeof(__shared_mbarrier_impl<thread_scope_block>) == sizeof(::cuda::std::uint64_t),
              "shared mbarrier implementation must remain a single mbarrier word");
static_assert(alignof(__shared_mbarrier_impl<thread_scope_block>) == alignof(::cuda::std::uint64_t),
              "shared mbarrier implementation must keep uint64_t alignment");

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC) && _CCCL_CUDACC_AT_LEAST(13, 4)

#endif // _CUDA___BARRIER_SHARED_MBARRIER_H
