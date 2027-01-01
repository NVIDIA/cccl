//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___BARRIER_SHARED_MEMORY_BARRIER_H
#define _CUDA___BARRIER_SHARED_MEMORY_BARRIER_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if defined(_CCCL_DOXYGEN_INVOKED) \
  || (_CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC) && _CCCL_CUDACC_AT_LEAST(13, 4))
#  include <cuda/__barrier/shared_mbarrier.h>
#  include <cuda/__fwd/barrier.h>
#  include <cuda/__memory/address_space.h>
#  include <cuda/__utility/status_policy.h>
#  include <cuda/std/__atomic/scopes.h>
#  include <cuda/std/__chrono/duration.h>
#  include <cuda/std/__chrono/high_resolution_clock.h>
#  include <cuda/std/__chrono/time_point.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__exception/terminate.h>
#  include <cuda/std/__limits/numeric_limits.h>
#  include <cuda/std/__memory/addressof.h>
#  include <cuda/std/__utility/exchange.h>
#  include <cuda/std/cstdint>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_DEVICE
//! @brief Returns the native shared-memory mbarrier address for a `cuda::shared_memory_barrier`.
template <::cuda::thread_scope _Scope>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint64_t* barrier_native_handle(::cuda::shared_memory_barrier<_Scope>& __b);
_CCCL_END_NAMESPACE_CUDA_DEVICE

_CCCL_BEGIN_NAMESPACE_CUDA

//! @brief A shared-memory barrier backed by an mbarrier layout-v1 object.
//!
//! `cuda::shared_memory_barrier` is a device-side barrier type for local shared-memory storage. It exposes the common
//! `cuda::barrier<cuda::thread_scope_block>` arrival and wait operations, plus layout-v1 status-reporting waits,
//! conditional-phase waits, and transaction-count operations.
//!
//! The object must be placed in local shared memory and initialized with `cuda::init`. Host and non-shared-memory
//! fallback behavior is not provided by this type. Cluster scope does not change this local-storage requirement.
//! Cluster-scoped barriers additionally provide explicit remote arrivals to initialized barriers in cluster shared
//! memory. Waiting, initialization, and invalidation must still be performed by threads in the owning block.
//!
//! @tparam _Scope Synchronization scope: `cuda::thread_scope_block` (the default) or `cuda::thread_scope_cluster`.
template <thread_scope _Scope>
class shared_memory_barrier : private ::cuda::__shared_mbarrier_impl<_Scope>
{
  _CCCL_DEVICE_API friend ::cuda::std::uint64_t* ::cuda::device::_LIBCUDACXX_ABI_NAMESPACE::barrier_native_handle<
    _Scope>(::cuda::shared_memory_barrier<_Scope>& __b);

public:
  //! @brief The thread scope of the barrier.
  static constexpr thread_scope scope = _Scope;

  //! @brief Result of a status-bearing wait operation.
  //!
  //! An `operation_status` records whether the waited phase completed and whether a status report was produced. If a
  //! report is present, the report must be inspected with `has_report`, `get_error_count`, `for_each_error`, or
  //! `classify` before the object is destroyed or overwritten.
  class operation_status
  {
    bool __complete_                     = false;
    bool __report_predicate_             = false;
    mutable bool __report_inspected_     = false;
    ::cuda::std::uint8_t __report_value_ = 0;

    _CCCL_HOST_DEVICE_API constexpr operation_status(
      bool __complete, bool __report_predicate, ::cuda::std::uint8_t __report_value) noexcept
        : __complete_(__complete)
        , __report_predicate_(__complete && __report_predicate)
        , __report_value_(__complete ? __report_value : 0)
    {}

    _CCCL_HOST_DEVICE_API constexpr operation_status(
      typename ::cuda::__shared_mbarrier_impl<_Scope>::__wait_status __result) noexcept
        : __complete_(__result.__complete)
        // PTX leaves both report outputs undefined until the phase completes.
        , __report_predicate_(__result.__complete && __result.__report_predicate)
        , __report_value_(__result.__complete ? __result.__report_value : 0)
    {}

    friend class shared_memory_barrier;

    _CCCL_HOST_DEVICE_API void __verify_report_inspected() const noexcept
    {
      _CCCL_VERIFY(!__report_predicate_ || __report_inspected_,
                   "shared_memory_barrier operation_status report was not inspected");
    }

  public:
    //! @brief Constructs an incomplete status with no report.
    _CCCL_HOST_DEVICE_API constexpr operation_status() noexcept {}

    operation_status(const operation_status&)            = delete;
    operation_status& operator=(const operation_status&) = delete;

    //! @brief Move-constructs an operation status.
    _CCCL_HOST_DEVICE_API operation_status(operation_status&& __other) noexcept
        : __complete_(::cuda::std::exchange(__other.__complete_, false))
        , __report_predicate_(::cuda::std::exchange(__other.__report_predicate_, false))
        , __report_inspected_(::cuda::std::exchange(__other.__report_inspected_, true))
        , __report_value_(::cuda::std::exchange(__other.__report_value_, ::cuda::std::uint8_t{0}))
    {}

    //! @brief Move-assigns an operation status.
    //!
    //! If this object currently owns an uninspected report, the assignment traps on device.
    _CCCL_HOST_DEVICE_API operation_status& operator=(operation_status&& __other) noexcept
    {
      if (this == ::cuda::std::addressof(__other))
      {
        return *this;
      }
      __verify_report_inspected();
      __complete_         = ::cuda::std::exchange(__other.__complete_, false);
      __report_predicate_ = ::cuda::std::exchange(__other.__report_predicate_, false);
      __report_inspected_ = ::cuda::std::exchange(__other.__report_inspected_, true);
      __report_value_     = ::cuda::std::exchange(__other.__report_value_, ::cuda::std::uint8_t{0});
      return *this;
    }

    //! @brief Destroys an operation status.
    //!
    //! If this object owns an uninspected report, the destructor traps on device.
    _CCCL_HOST_DEVICE_API ~operation_status() noexcept
    {
      __verify_report_inspected();
    }

    //! @brief Checks whether the wait operation completed.
    //!
    //! This does not inspect any status report.
    [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool complete() const noexcept
    {
      return __complete_;
    }

    //! @brief Checks whether the completed wait produced a status report.
    //!
    //! If a report is present, this marks the report as inspected.
    [[nodiscard]] _CCCL_HOST_DEVICE_API bool has_report() const noexcept
    {
      __report_inspected_ = __report_predicate_;
      return __report_predicate_;
    }

  private:
    _CCCL_DEVICE_API static void __verify_fabric_status(::cudaError_t __status) noexcept
    {
      _CCCL_VERIFY(__status == ::cudaSuccess, "failed to decode shared_memory_barrier status");
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API static bool __encodes_fabric_errors(status_source __source) noexcept
    {
      switch (__source)
      {
        case status_source::generic_fabric:
          return true;
      }
      _CCCL_UNREACHABLE();
      return false; // NVCC with MSVC does not treat __assume(0) as a terminating path.
    }

    [[nodiscard]] _CCCL_DEVICE_API static ::cudaFabricOpStatusSource
    __cuda_status_source(status_source __source) noexcept
    {
      switch (__source)
      {
        case status_source::generic_fabric:
          return ::cudaFabricOpStatusSourceMbarrierV1;
      }
      _CCCL_UNREACHABLE();
      return ::cudaFabricOpStatusSource{}; // NVCC with MSVC requires a return after __assume(0).
    }

    [[nodiscard]] _CCCL_DEVICE_API unsigned int __error_count(status_source __source) const noexcept
    {
      // A completed wait without a report carries no error status, so there is nothing to decode. Skipping the decoder
      // also keeps this path working on devices and drivers that do not support fabric status decoding.
      if (!__report_predicate_ || !__encodes_fabric_errors(__source))
      {
        return 0;
      }
      unsigned int __count = 0;
      auto __report_value  = __report_value_;
      __verify_fabric_status(::cudaFabricOpErrorStatusCount(&__report_value, __cuda_status_source(__source), &__count));
      return __count;
    }

    [[nodiscard]] _CCCL_DEVICE_API ::cudaFabricOpStatusInfo
    __error_status(status_source __source, unsigned int __status_index) const noexcept
    {
      _CCCL_ASSERT(__encodes_fabric_errors(__source),
                   "shared_memory_barrier status source does not encode fabric errors");
      ::cudaFabricOpStatusInfo __status_info{};
      auto __report_value = __report_value_;
      __verify_fabric_status(
        ::cudaFabricOpErrorStatusGet(&__report_value, __cuda_status_source(__source), __status_index, &__status_info));
      return __status_info;
    }

  public:
    //! @brief Returns the number of decoded errors for a status source.
    //!
    //! Marks the report as inspected.
    [[nodiscard]] _CCCL_DEVICE_API unsigned int get_error_count(status_source __source) const noexcept
    {
      __report_inspected_ = true;
      return __error_count(__source);
    }

    //! @brief Invokes `__fn` once for each decoded error for a status source.
    //!
    //! Marks the report as inspected.
    template <class _Fn>
    _CCCL_DEVICE_API void for_each_error(status_source __source, _Fn __fn) const noexcept
    {
      __report_inspected_        = true;
      const unsigned int __count = __error_count(__source);
      for (unsigned int __index = 0; __index != __count; ++__index)
      {
        // TODO: Consider wrapping cudaFabricOpStatusInfo before making this API public.
        __fn(__error_status(__source, __index));
      }
    }

    //! @brief Classifies a status report as a retryable or abort condition for a status source.
    //!
    //! Marks the report as inspected. Calling this function without a report is a programming error.
    [[nodiscard]] _CCCL_DEVICE_API status_action classify(status_source __source) const noexcept
    {
      __report_inspected_ = true;
      _CCCL_VERIFY(__report_predicate_, "cannot classify a shared_memory_barrier operation_status without a report");
      return __error_count(__source) == 0 ? status_action::retry : status_action::abort;
    }
  };

  //! @brief Opaque token identifying a barrier phase to wait on.
  //!
  //! Tokens are returned by `arrive` and `arrive_tx`. They are intended to be passed to wait operations by the same
  //! thread that performed the arrival.
  class arrival_token
  {
    ::cuda::std::uint64_t __token_ = 0;

    _CCCL_HOST_DEVICE_API explicit constexpr arrival_token(::cuda::std::uint64_t __token) noexcept
        : __token_(__token)
    {}

    friend class shared_memory_barrier;

  public:
    //! @brief Constructs a token with no associated arrival.
    _CCCL_HOST_DEVICE_API constexpr arrival_token() noexcept {}
  };

  //! @brief Constructs an uninitialized `shared_memory_barrier` object.
  //!
  //! The object must be initialized with `cuda::init` before use.
  _CCCL_HIDE_FROM_ABI shared_memory_barrier() = default;

  shared_memory_barrier(const shared_memory_barrier&)            = delete;
  shared_memory_barrier& operator=(const shared_memory_barrier&) = delete;

private:
  [[noreturn]] _CCCL_HOST_DEVICE_API static void __unsupported_storage() noexcept
  {
    _CCCL_VERIFY(false, "shared_memory_barrier requires local shared memory and mbarrier layout v1 support");
    _CCCL_UNREACHABLE();
  }

  // TODO: Add a public layout-aware count-limit query once the layout-v0 exposure story is settled.
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr ::cuda::std::ptrdiff_t __max_expected_count() noexcept
  {
    return (1 << 9) - 1;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr ::cuda::std::ptrdiff_t __max_transaction_count_update() noexcept
  {
    return (1 << 20) - 1;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr ::cuda::std::uint64_t
  __token_value(arrival_token __token) noexcept
  {
    return __token.__token_;
  }

  struct __conditional_phase
  {
    ::cuda::std::uint32_t __phase;
  };

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __assert_supported_storage() const
  {
    if (!::cuda::device::is_object_from(this->__storage_ref(), ::cuda::device::address_space::shared))
    {
      NV_IF_TARGET(
        NV_PROVIDES_SM_90,
        (_CCCL_ASSERT(
           !::cuda::device::is_object_from(this->__storage_ref(), ::cuda::device::address_space::cluster_shared),
           "shared_memory_barrier must not be in another block's cluster shared memory");))
      __unsupported_storage();
    }
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE operation_status __poll_test_wait_status(arrival_token __token) const
  {
    return operation_status(this->__test_wait_status(__token_value(__token)));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE operation_status
  __poll_test_wait_status(::cuda::std::uint32_t __phase) const
  {
    return operation_status(this->__test_wait_phase_status(__phase));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE operation_status __poll_try_wait_status(arrival_token __token) const
  {
    return operation_status(this->__try_wait_status(__token_value(__token)));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE operation_status
  __poll_try_wait_status(::cuda::std::uint32_t __phase) const
  {
    return operation_status(this->__try_wait_phase_status(__phase));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE operation_status
  __poll_try_wait_status(arrival_token __token, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    return operation_status(this->__try_wait_status(__token_value(__token), __suspend_time_hint));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE operation_status
  __poll_try_wait_status(::cuda::std::uint32_t __phase, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    return operation_status(this->__try_wait_phase_status(__phase, __suspend_time_hint));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __poll_test_wait_ignoring_status(arrival_token __token) const
  {
    return this->__test_wait(__token_value(__token));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __poll_test_wait_ignoring_status(::cuda::std::uint32_t __phase) const
  {
    return this->__test_wait_phase(__phase);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __poll_test_wait_ignoring_status(__conditional_phase __phase) const
  {
    return this->__test_wait_conditional_phase(__phase.__phase);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __poll_try_wait_ignoring_status(arrival_token __token) const
  {
    return this->__try_wait(__token_value(__token));
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __poll_try_wait_ignoring_status(::cuda::std::uint32_t __phase) const
  {
    return this->__try_wait_phase(__phase);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __poll_try_wait_ignoring_status(__conditional_phase __phase) const
  {
    return this->__try_wait_conditional_phase(__phase.__phase);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __poll_try_wait_ignoring_status(arrival_token __token, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    return this->__try_wait(__token_value(__token), __suspend_time_hint);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __poll_try_wait_ignoring_status(::cuda::std::uint32_t __phase, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    return this->__try_wait_phase(__phase, __suspend_time_hint);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __poll_try_wait_ignoring_status(__conditional_phase __phase, ::cuda::std::uint32_t __suspend_time_hint) const
  {
    return this->__try_wait_conditional_phase(__phase.__phase, __suspend_time_hint);
  }

  template <class _WaitArg>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE operation_status __spin_wait_status(_WaitArg __wait_arg) const
  {
    auto __result = __poll_try_wait_status(__wait_arg);
    while (!__result.complete())
    {
      __result = __poll_try_wait_status(__wait_arg);
    }
    return __result;
  }

  template <class _WaitArg>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __spin_wait_ignoring_status(_WaitArg __wait_arg) const
  {
    while (!__poll_try_wait_ignoring_status(__wait_arg))
    {
    }
  }

  template <class _WaitArg>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE operation_status
  __spin_try_wait_for_status(_WaitArg __wait_arg, ::cuda::std::chrono::nanoseconds __nanosec) const
  {
    auto __result = __poll_try_wait_status(__wait_arg, static_cast<::cuda::std::uint32_t>(__nanosec.count()));
    const ::cuda::std::chrono::high_resolution_clock::time_point __start =
      ::cuda::std::chrono::high_resolution_clock::now();
    ::cuda::std::chrono::nanoseconds __elapsed = ::cuda::std::chrono::high_resolution_clock::now() - __start;
    while (!__result.complete() && (__nanosec > __elapsed))
    {
      const ::cuda::std::uint32_t __wait_nsec = static_cast<::cuda::std::uint32_t>((__nanosec - __elapsed).count());
      __result                                = __poll_try_wait_status(__wait_arg, __wait_nsec);
      __elapsed                               = ::cuda::std::chrono::high_resolution_clock::now() - __start;
    }
    return __result;
  }

  template <class _WaitArg>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
  __spin_try_wait_for_ignoring_status(_WaitArg __wait_arg, ::cuda::std::chrono::nanoseconds __nanosec) const
  {
    bool __complete =
      __poll_try_wait_ignoring_status(__wait_arg, static_cast<::cuda::std::uint32_t>(__nanosec.count()));
    const ::cuda::std::chrono::high_resolution_clock::time_point __start =
      ::cuda::std::chrono::high_resolution_clock::now();
    ::cuda::std::chrono::nanoseconds __elapsed = ::cuda::std::chrono::high_resolution_clock::now() - __start;
    while (!__complete && (__nanosec > __elapsed))
    {
      const ::cuda::std::uint32_t __wait_nsec = static_cast<::cuda::std::uint32_t>((__nanosec - __elapsed).count());
      __complete                              = __poll_try_wait_ignoring_status(__wait_arg, __wait_nsec);
      __elapsed                               = ::cuda::std::chrono::high_resolution_clock::now() - __start;
    }
    return __complete;
  }

  template <class _WaitArg>
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status __wait_status([[maybe_unused]] _WaitArg __wait_arg) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return __spin_wait_status(__wait_arg);))

    __unsupported_storage();
  }

  template <class _WaitArg>
  _CCCL_HOST_DEVICE_API void __wait_ignoring_status([[maybe_unused]] _WaitArg __wait_arg) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (__spin_wait_ignoring_status(__wait_arg); return;))

    __unsupported_storage();
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API bool __test_wait_ignoring_status(arrival_token __token) const
  {
    return test_wait(__token, ignore_status);
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API bool __test_wait_ignoring_status(::cuda::std::uint32_t __phase) const
  {
    return test_wait(__phase, ignore_status);
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  __test_wait_ignoring_status([[maybe_unused]] __conditional_phase __phase) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return __poll_test_wait_ignoring_status(__phase);))

    __unsupported_storage();
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr ::cuda::std::uint32_t
  __suspend_time_hint(::cuda::std::chrono::nanoseconds __hint) noexcept
  {
    constexpr auto __max_hint = (::cuda::std::numeric_limits<::cuda::std::uint32_t>::max)();
    _CCCL_ASSERT(__hint.count() <= __max_hint, "Suspension-time hint must fit in a 32-bit unsigned nanosecond count.");
    return static_cast<::cuda::std::uint32_t>(__hint.count());
  }

  template <class _WaitArg>
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status
  __try_wait_with_hint_status(_WaitArg __wait_arg, ::cuda::std::chrono::nanoseconds __hint) const
  {
    if (__hint.count() <= 0)
    {
      return test_wait(__wait_arg, return_status);
    }

    NV_IF_TARGET(NV_PROVIDES_SM_90, (return __poll_try_wait_status(__wait_arg, __suspend_time_hint(__hint));))

    __unsupported_storage();
  }

  template <class _WaitArg>
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  __try_wait_with_hint_ignoring_status(_WaitArg __wait_arg, ::cuda::std::chrono::nanoseconds __hint) const
  {
    if (__hint.count() <= 0)
    {
      return __test_wait_ignoring_status(__wait_arg);
    }

    NV_IF_TARGET(NV_PROVIDES_SM_90, (return __poll_try_wait_ignoring_status(__wait_arg, __suspend_time_hint(__hint));))

    __unsupported_storage();
  }

  template <class _WaitArg, class _Rep, class _Period>
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status
  __try_wait_for_status(_WaitArg __wait_arg, const ::cuda::std::chrono::duration<_Rep, _Period>& __dur) const
  {
    const auto __nanosec = ::cuda::std::chrono::duration_cast<::cuda::std::chrono::nanoseconds>(__dur);
    if (__nanosec.count() <= 0)
    {
      return test_wait(__wait_arg, return_status);
    }

    NV_IF_TARGET(NV_PROVIDES_SM_90, (return __spin_try_wait_for_status(__wait_arg, __nanosec);))

    __unsupported_storage();
  }

  template <class _WaitArg, class _Rep, class _Period>
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  __try_wait_for_ignoring_status(_WaitArg __wait_arg, const ::cuda::std::chrono::duration<_Rep, _Period>& __dur) const
  {
    const auto __nanosec = ::cuda::std::chrono::duration_cast<::cuda::std::chrono::nanoseconds>(__dur);
    if (__nanosec.count() <= 0)
    {
      return __test_wait_ignoring_status(__wait_arg);
    }

    NV_IF_TARGET(NV_PROVIDES_SM_90, (return __spin_try_wait_for_ignoring_status(__wait_arg, __nanosec);))

    __unsupported_storage();
  }

public:
  //! @brief Destroys the mbarrier object.
  //!
  //! The storage must not be reused for another purpose until the mbarrier object is invalidated.
  _CCCL_HOST_DEVICE_API ~shared_memory_barrier()
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (this->__inval(); return;))

    __unsupported_storage();
  }

  //! @brief Initializes a `shared_memory_barrier`.
  //!
  //! @param __b Pointer to a `shared_memory_barrier` object in local shared memory.
  //! @param __expected Expected arrival count for each phase.
  _CCCL_HOST_DEVICE_API friend void
  init([[maybe_unused]] shared_memory_barrier* __b, [[maybe_unused]] ::cuda::std::ptrdiff_t __expected)
  {
    _CCCL_ASSERT(1 <= __expected, "Expected arrival count must be at least one.");
    _CCCL_ASSERT(__expected <= __max_expected_count(),
                 "Expected arrival count cannot exceed the shared_memory_barrier layout-v1 limit.");

    NV_IF_TARGET(
      NV_PROVIDES_SM_90,
      (__b->__assert_supported_storage(); __b->__init_status_reporting(static_cast<::cuda::std::uint32_t>(__expected));
       return;))

    __unsupported_storage();
  }

  //! @brief Arrives at the current barrier phase.
  //!
  //! The returned token may be discarded when waits use an explicitly tracked phase number.
  //!
  //! @param __update Arrival count update.
  //! @return An arrival token that can be waited on.
  _CCCL_HOST_DEVICE_API arrival_token arrive([[maybe_unused]] ::cuda::std::ptrdiff_t __update = 1)
  {
    _CCCL_ASSERT(1 <= __update, "Arrival count update must be at least one.");
    _CCCL_ASSERT(__update <= __max_expected_count(),
                 "Arrival count update cannot exceed the shared_memory_barrier layout-v1 limit.");

    NV_IF_TARGET(NV_PROVIDES_SM_90, (return arrival_token(this->__arrive(__update));))

    __unsupported_storage();
  }

  //! @brief Arrives at a cluster-shared barrier without returning an arrival token.
  //!
  //! This operation is available only for `cuda::thread_scope_cluster`. The target must be an initialized barrier
  //! in shared memory of the calling cluster; it may belong to the calling block or another block. The owning block
  //! must publish initialization before remote arrivals and keep the storage alive until those arrivals complete.
  //! The operation has release semantics at cluster scope. Wait operations remain local to the owning block.
  //!
  //! @param[in] __update Arrival count update.
  _CCCL_HOST_DEVICE_API void remote_arrive([[maybe_unused]] ::cuda::std::ptrdiff_t __update = 1)
  {
    static_assert(_Scope == thread_scope_cluster, "remote_arrive requires cluster scope");
    _CCCL_ASSERT(1 <= __update, "Arrival count update must be at least one.");
    _CCCL_ASSERT(__update <= __max_expected_count(),
                 "Arrival count update cannot exceed the shared_memory_barrier layout-v1 limit.");

    NV_IF_TARGET(NV_PROVIDES_SM_90, (this->__remote_arrive(__update); return;))

    __unsupported_storage();
  }

  //! @brief Increases the expected transaction count for the current phase.
  //!
  //! @param __transaction_count_update Transaction count update.
  _CCCL_HOST_DEVICE_API void expect_tx([[maybe_unused]] ::cuda::std::ptrdiff_t __transaction_count_update)
  {
    _CCCL_ASSERT(0 <= __transaction_count_update, "Transaction count update must be non-negative.");
    _CCCL_ASSERT(__transaction_count_update <= __max_transaction_count_update(),
                 "Transaction count update cannot exceed the mbarrier transaction count limit.");

    NV_IF_TARGET(NV_PROVIDES_SM_90, (this->__expect_tx(__transaction_count_update); return;))

    __unsupported_storage();
  }

  //! @brief Increases the expected transaction count of a cluster-shared barrier.
  //!
  //! This operation has the same cluster-scope and storage-lifetime requirements as `remote_arrive`. It has relaxed
  //! semantics at cluster scope and does not perform an arrival. The expectation must be established before the
  //! barrier phase completes.
  //!
  //! @param[in] __transaction_count_update Transaction count update.
  _CCCL_HOST_DEVICE_API void remote_expect_tx([[maybe_unused]] ::cuda::std::ptrdiff_t __transaction_count_update)
  {
    static_assert(_Scope == thread_scope_cluster, "remote_expect_tx requires cluster scope");
    _CCCL_ASSERT(0 <= __transaction_count_update, "Transaction count update must be non-negative.");
    _CCCL_ASSERT(__transaction_count_update <= __max_transaction_count_update(),
                 "Transaction count update cannot exceed the mbarrier transaction count limit.");

    NV_IF_TARGET(NV_PROVIDES_SM_90, (this->__remote_expect_tx(__transaction_count_update); return;))

    __unsupported_storage();
  }

  //! @brief Arrives at the current phase and increases the expected transaction count.
  //!
  //! The returned token may be discarded when waits use an explicitly tracked phase number.
  //!
  //! @param __arrive_count_update Arrival count update.
  //! @param __transaction_count_update Transaction count update.
  //! @return An arrival token that can be waited on.
  _CCCL_HOST_DEVICE_API arrival_token arrive_tx([[maybe_unused]] ::cuda::std::ptrdiff_t __arrive_count_update,
                                                [[maybe_unused]] ::cuda::std::ptrdiff_t __transaction_count_update)
  {
    _CCCL_ASSERT(1 <= __arrive_count_update, "Arrival count update must be at least one.");
    _CCCL_ASSERT(__arrive_count_update <= __max_expected_count(),
                 "Arrival count update cannot exceed the shared_memory_barrier layout-v1 limit.");
    _CCCL_ASSERT(0 <= __transaction_count_update, "Transaction count update must be non-negative.");
    _CCCL_ASSERT(__transaction_count_update <= __max_transaction_count_update(),
                 "Transaction count update cannot exceed the mbarrier transaction count limit.");

    NV_IF_TARGET(NV_PROVIDES_SM_90,
                 (return arrival_token(this->__arrive_tx(__arrive_count_update, __transaction_count_update));))

    __unsupported_storage();
  }

  //! @brief Arrives at a cluster-shared barrier and increases its expected transaction count without returning a token.
  //!
  //! This operation has the same cluster-scope and storage-lifetime requirements as `remote_arrive`. The transaction
  //! expectation is updated before arrival. Arrival has release semantics at cluster scope.
  //!
  //! @param[in] __arrive_count_update Arrival count update.
  //! @param[in] __transaction_count_update Transaction count update.
  _CCCL_HOST_DEVICE_API void remote_arrive_tx([[maybe_unused]] ::cuda::std::ptrdiff_t __arrive_count_update,
                                              [[maybe_unused]] ::cuda::std::ptrdiff_t __transaction_count_update)
  {
    static_assert(_Scope == thread_scope_cluster, "remote_arrive_tx requires cluster scope");
    _CCCL_ASSERT(1 <= __arrive_count_update, "Arrival count update must be at least one.");
    _CCCL_ASSERT(__arrive_count_update <= __max_expected_count(),
                 "Arrival count update cannot exceed the shared_memory_barrier layout-v1 limit.");
    _CCCL_ASSERT(0 <= __transaction_count_update, "Transaction count update must be non-negative.");
    _CCCL_ASSERT(__transaction_count_update <= __max_transaction_count_update(),
                 "Transaction count update cannot exceed the mbarrier transaction count limit.");

    NV_IF_TARGET(NV_PROVIDES_SM_90,
                 (this->__remote_arrive_tx(__arrive_count_update, __transaction_count_update); return;))

    __unsupported_storage();
  }

  //! @brief Signals transaction completion on a cluster-shared barrier.
  //!
  //! This operation has the same cluster-scope and storage-lifetime requirements as `remote_arrive`. It has relaxed
  //! semantics at cluster scope and does not perform an arrival. It only updates the transaction count; it does not
  //! wait for or order memory operations. Transactions completed by hardware must not also be completed by this call.
  //!
  //! @param[in] __transaction_count_update Number of completed transactions.
  _CCCL_HOST_DEVICE_API void remote_complete_tx([[maybe_unused]] ::cuda::std::ptrdiff_t __transaction_count_update)
  {
    static_assert(_Scope == thread_scope_cluster, "remote_complete_tx requires cluster scope");
    _CCCL_ASSERT(0 <= __transaction_count_update, "Transaction count update must be non-negative.");
    _CCCL_ASSERT(__transaction_count_update <= __max_transaction_count_update(),
                 "Transaction count update cannot exceed the mbarrier transaction count limit.");

    NV_IF_TARGET(NV_PROVIDES_SM_90, (this->__remote_complete_tx(__transaction_count_update); return;))

    __unsupported_storage();
  }

  //! @brief Tests whether an arrival token's phase completed and returns the status.
  //!
  //! This checks completion without waiting for an incomplete phase to complete. Use `try_wait` to allow a bounded
  //! wait.
  //!
  //! @param __token Arrival token to test.
  //! @return Completion and report status for the wait operation.
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status
  test_wait([[maybe_unused]] arrival_token __token, return_status_t) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return operation_status(this->__test_wait_status(__token_value(__token)));))

    __unsupported_storage();
  }

  //! @brief Tests whether an arrival token's phase completed and ignores any status report.
  //!
  //! This checks completion without waiting for an incomplete phase to complete. Use `try_wait` to allow a bounded
  //! wait.
  //!
  //! @param __token Arrival token to test.
  //! @return `true` if the phase completed, otherwise `false`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool test_wait([[maybe_unused]] arrival_token __token, ignore_status_t) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return this->__test_wait(__token_value(__token));))

    __unsupported_storage();
  }

  //! @brief Tries to wait for an arrival token's phase to complete and returns the status.
  //!
  //! This may wait for an implementation-defined bounded interval, then return even if the phase is incomplete.
  //! Use the duration-hint overload to suggest a wait duration, or `try_wait_for` to wait until completion or timeout.
  //!
  //! @param __token Arrival token to wait on.
  //! @return Completion and report status for the wait operation.
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status
  try_wait([[maybe_unused]] arrival_token __token, return_status_t) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return operation_status(this->__try_wait_status(__token_value(__token)));))

    __unsupported_storage();
  }

  //! @brief Tries to wait for an arrival token's phase to complete and ignores any status report.
  //!
  //! This may wait for an implementation-defined bounded interval, then return even if the phase is incomplete.
  //! Use the duration-hint overload to suggest a wait duration, or `try_wait_for` to wait until completion or timeout.
  //!
  //! @param __token Arrival token to wait on.
  //! @return `true` if the phase completed, otherwise `false`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool try_wait([[maybe_unused]] arrival_token __token, ignore_status_t) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return this->__try_wait(__token_value(__token));))

    __unsupported_storage();
  }

  //! @brief Tries to wait for an arrival token's phase using a duration hint and returns the status.
  //!
  //! This provides a lower-overhead alternative to `try_wait_for` when the caller does not need timeout enforcement.
  //! The implementation may ignore `__hint`: the wait can end before or after the hinted duration, even if the phase
  //! remains incomplete. Use `try_wait_for` to keep waiting until completion or timeout.
  //! A nonpositive hint performs a single `test_wait` check instead.
  //!
  //! @pre `__hint.count() <= UINT32_MAX`.
  //! @param __token Arrival token to wait on.
  //! @param __hint Suggested wait duration in nanoseconds, not a timeout.
  //! @return Completion and report status for the wait attempt.
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status
  try_wait(arrival_token __token, ::cuda::std::chrono::nanoseconds __hint, return_status_t) const
  {
    return __try_wait_with_hint_status(__token, __hint);
  }

  //! @brief Tries to wait for an arrival token's phase using a duration hint and ignores status.
  //!
  //! This provides a lower-overhead alternative to `try_wait_for` when the caller does not need timeout enforcement.
  //! The implementation may ignore `__hint`: the wait can end before or after the hinted duration, even if the phase
  //! remains incomplete. Use `try_wait_for` to keep waiting until completion or timeout.
  //! A nonpositive hint performs a single `test_wait` check instead.
  //!
  //! @pre `__hint.count() <= UINT32_MAX`.
  //! @param __token Arrival token to wait on.
  //! @param __hint Suggested wait duration in nanoseconds, not a timeout.
  //! @return `true` if the phase completed, otherwise `false`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  try_wait(arrival_token __token, ::cuda::std::chrono::nanoseconds __hint, ignore_status_t) const
  {
    return __try_wait_with_hint_ignoring_status(__token, __hint);
  }

  //! @brief Waits until an arrival token's phase completes and returns the status.
  //!
  //! @param __token Arrival token to wait on.
  //! @return Completed operation status for the waited phase.
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status wait(arrival_token __token, return_status_t) const
  {
    return __wait_status(__token);
  }

  //! @brief Waits until an arrival token's phase completes and ignores any status report.
  //!
  //! @param __token Arrival token to wait on.
  _CCCL_HOST_DEVICE_API void wait(arrival_token __token, ignore_status_t) const
  {
    __wait_ignoring_status(__token);
  }

  //! @brief Arrives at the barrier and waits for the resulting phase to complete with status.
  //!
  //! @return Completed operation status for the waited phase.
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status arrive_and_wait(return_status_t)
  {
    return wait(arrive(), return_status);
  }

  //! @brief Arrives at the barrier and waits for the resulting phase to complete, ignoring status.
  _CCCL_HOST_DEVICE_API void arrive_and_wait(ignore_status_t)
  {
    wait(arrive(), ignore_status);
  }

  //! @brief Arrives at the barrier and removes one expected arrival from subsequent phases.
  _CCCL_HOST_DEVICE_API void arrive_and_drop()
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (this->__arrive_and_drop(); return;))

    __unsupported_storage();
  }

  //! @brief Tests whether a primary phase completed and returns the status.
  //!
  //! This checks completion without waiting for an incomplete phase to complete. Use `try_wait` to allow a bounded
  //! wait.
  //!
  //! @param __phase Primary phase value to test.
  //! @return Completion and report status for the wait operation.
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status
  test_wait([[maybe_unused]] ::cuda::std::uint32_t __phase, return_status_t) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return operation_status(this->__test_wait_phase_status(__phase));))

    __unsupported_storage();
  }

  //! @brief Tests whether a primary phase completed and ignores any status report.
  //!
  //! This checks completion without waiting for an incomplete phase to complete. Use `try_wait` to allow a bounded
  //! wait.
  //!
  //! @param __phase Primary phase value to test.
  //! @return `true` if the phase completed, otherwise `false`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  test_wait([[maybe_unused]] ::cuda::std::uint32_t __phase, ignore_status_t) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return this->__test_wait_phase(__phase);))

    __unsupported_storage();
  }

  //! @brief Tries to wait for a primary phase to complete and returns the status.
  //!
  //! This may wait for an implementation-defined bounded interval, then return even if the phase is incomplete.
  //! Use the duration-hint overload to suggest a wait duration, or `try_wait_for` to wait until completion or timeout.
  //!
  //! @param __phase Primary phase value to wait on.
  //! @return Completion and report status for the wait operation.
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status
  try_wait([[maybe_unused]] ::cuda::std::uint32_t __phase, return_status_t) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return operation_status(this->__try_wait_phase_status(__phase));))

    __unsupported_storage();
  }

  //! @brief Tries to wait for a primary phase to complete and ignores any status report.
  //!
  //! This may wait for an implementation-defined bounded interval, then return even if the phase is incomplete.
  //! Use the duration-hint overload to suggest a wait duration, or `try_wait_for` to wait until completion or timeout.
  //!
  //! @param __phase Primary phase value to wait on.
  //! @return `true` if the phase completed, otherwise `false`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  try_wait([[maybe_unused]] ::cuda::std::uint32_t __phase, ignore_status_t) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return this->__try_wait_phase(__phase);))

    __unsupported_storage();
  }

  //! @brief Tries to wait for a primary phase using a duration hint and returns the status.
  //!
  //! This provides a lower-overhead alternative to `try_wait_for` when the caller does not need timeout enforcement.
  //! The implementation may ignore `__hint`: the wait can end before or after the hinted duration, even if the phase
  //! remains incomplete. Use `try_wait_for` to keep waiting until completion or timeout.
  //! A nonpositive hint performs a single `test_wait` check instead.
  //!
  //! @pre `__hint.count() <= UINT32_MAX`.
  //! @param __phase Primary phase value to wait on.
  //! @param __hint Suggested wait duration in nanoseconds, not a timeout.
  //! @return Completion and report status for the wait attempt.
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status
  try_wait(::cuda::std::uint32_t __phase, ::cuda::std::chrono::nanoseconds __hint, return_status_t) const
  {
    return __try_wait_with_hint_status(__phase, __hint);
  }

  //! @brief Tries to wait for a primary phase using a duration hint and ignores status.
  //!
  //! This provides a lower-overhead alternative to `try_wait_for` when the caller does not need timeout enforcement.
  //! The implementation may ignore `__hint`: the wait can end before or after the hinted duration, even if the phase
  //! remains incomplete. Use `try_wait_for` to keep waiting until completion or timeout.
  //! A nonpositive hint performs a single `test_wait` check instead.
  //!
  //! @pre `__hint.count() <= UINT32_MAX`.
  //! @param __phase Primary phase value to wait on.
  //! @param __hint Suggested wait duration in nanoseconds, not a timeout.
  //! @return `true` if the phase completed, otherwise `false`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  try_wait(::cuda::std::uint32_t __phase, ::cuda::std::chrono::nanoseconds __hint, ignore_status_t) const
  {
    return __try_wait_with_hint_ignoring_status(__phase, __hint);
  }

  //! @brief Waits until a primary phase completes and returns the status.
  //!
  //! @param __phase Primary phase value to wait on.
  //! @return Completed operation status for the waited phase.
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status wait(::cuda::std::uint32_t __phase, return_status_t) const
  {
    return __wait_status(__phase);
  }

  //! @brief Waits until a primary phase completes and ignores any status report.
  //!
  //! @param __phase Primary phase value to wait on.
  _CCCL_HOST_DEVICE_API void wait(::cuda::std::uint32_t __phase, ignore_status_t) const
  {
    __wait_ignoring_status(__phase);
  }

  //! @brief Tests whether a conditional phase completed.
  //!
  //! For layout v1, the conditional phase advances only when the primary phase completes without a report.
  //! This checks completion without waiting for an incomplete phase to complete.
  //!
  //! @param __phase Conditional phase value to test.
  //! @return `true` if the conditional phase completed, otherwise `false`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  test_wait_conditional_phase([[maybe_unused]] ::cuda::std::uint32_t __phase) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return this->__test_wait_conditional_phase(__phase);))

    __unsupported_storage();
  }

  //! @brief Tries to wait for a conditional phase to complete.
  //!
  //! For layout v1, the conditional phase advances only when the primary phase completes without a report.
  //! This may wait for an implementation-defined bounded interval, then return even if the phase is incomplete.
  //! Use the duration-hint overload to suggest a wait duration, or `try_wait_conditional_phase_for` to wait until
  //! completion or timeout.
  //!
  //! @param __phase Conditional phase value to wait on.
  //! @return `true` if the conditional phase completed, otherwise `false`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  try_wait_conditional_phase([[maybe_unused]] ::cuda::std::uint32_t __phase) const
  {
    NV_IF_TARGET(NV_PROVIDES_SM_90, (return this->__try_wait_conditional_phase(__phase);))

    __unsupported_storage();
  }

  //! @brief Tries to wait for a conditional phase using a duration hint.
  //!
  //! The conditional phase advances only when the primary phase completes without a report.
  //! This provides a lower-overhead alternative to `try_wait_conditional_phase_for` when the caller does not need
  //! timeout enforcement. The implementation may ignore `__hint`: the wait can end before or after the hinted
  //! duration, even if the phase remains incomplete. Use `try_wait_conditional_phase_for` to keep waiting until
  //! completion or timeout.
  //! A nonpositive hint performs a single `test_wait_conditional_phase` check instead.
  //!
  //! @pre `__hint.count() <= UINT32_MAX`.
  //! @param __phase Conditional phase value to wait on.
  //! @param __hint Suggested wait duration in nanoseconds, not a timeout.
  //! @return `true` if the conditional phase completed, otherwise `false`.
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  try_wait_conditional_phase(::cuda::std::uint32_t __phase, ::cuda::std::chrono::nanoseconds __hint) const
  {
    return __try_wait_with_hint_ignoring_status(__conditional_phase{__phase}, __hint);
  }

  //! @brief Waits until a conditional phase completes.
  //!
  //! For layout v1, the conditional phase advances only when the primary phase completes without a report.
  //!
  //! @param __phase Conditional phase value to wait on.
  _CCCL_HOST_DEVICE_API void wait_conditional_phase(::cuda::std::uint32_t __phase) const
  {
    __wait_ignoring_status(__conditional_phase{__phase});
  }

  //! @brief Tries to wait for a conditional phase to complete before a relative timeout.
  //!
  //! Unlike `try_wait_conditional_phase` with a duration hint, this keeps waiting until completion or timeout.
  //! It may repeat wait attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of
  //! `try_wait_conditional_phase` when timeout enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! If `__dur` is nonpositive, this performs a single `test_wait_conditional_phase` check.
  //!
  //! @param __phase Conditional phase value to wait on.
  //! @param __dur Relative timeout.
  //! @return `true` if the conditional phase completed before the timeout, otherwise `false`.
  template <class _Rep, class _Period>
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool try_wait_conditional_phase_for(
    ::cuda::std::uint32_t __phase, const ::cuda::std::chrono::duration<_Rep, _Period>& __dur) const
  {
    return __try_wait_for_ignoring_status(__conditional_phase{__phase}, __dur);
  }

  //! @brief Tries to wait for a conditional phase to complete before an absolute timeout.
  //!
  //! Unlike `try_wait_conditional_phase` with a duration hint, this keeps waiting until completion or timeout.
  //! It may repeat wait attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of
  //! `try_wait_conditional_phase` when timeout enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! @param __phase Conditional phase value to wait on.
  //! @param __time Absolute timeout.
  //! @return `true` if the conditional phase completed before the timeout, otherwise `false`.
  template <class _Clock, class _Duration>
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool try_wait_conditional_phase_until(
    ::cuda::std::uint32_t __phase, const ::cuda::std::chrono::time_point<_Clock, _Duration>& __time) const
  {
    return try_wait_conditional_phase_for(__phase, (__time - _Clock::now()));
  }

  //! @brief Tries to wait for an arrival token's phase to complete before a relative timeout and returns the status.
  //!
  //! Unlike `try_wait` with a duration hint, this keeps waiting until completion or timeout. It may repeat wait
  //! attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of `try_wait` when timeout
  //! enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! If `__dur` is nonpositive, this performs a single `test_wait` check.
  //!
  //! @param __token Arrival token to wait on.
  //! @param __dur Relative timeout.
  //! @return Completion and report status for the wait operation.
  template <class _Rep, class _Period>
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status
  try_wait_for(arrival_token __token, const ::cuda::std::chrono::duration<_Rep, _Period>& __dur, return_status_t) const
  {
    return __try_wait_for_status(__token, __dur);
  }

  //! @brief Tries to wait for an arrival token's phase to complete before a relative timeout and ignores status.
  //!
  //! Unlike `try_wait` with a duration hint, this keeps waiting until completion or timeout. It may repeat wait
  //! attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of `try_wait` when timeout
  //! enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! If `__dur` is nonpositive, this performs a single `test_wait` check.
  //!
  //! @param __token Arrival token to wait on.
  //! @param __dur Relative timeout.
  //! @return `true` if the phase completed before the timeout, otherwise `false`.
  template <class _Rep, class _Period>
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool
  try_wait_for(arrival_token __token, const ::cuda::std::chrono::duration<_Rep, _Period>& __dur, ignore_status_t) const
  {
    return __try_wait_for_ignoring_status(__token, __dur);
  }

  //! @brief Tries to wait for an arrival token's phase to complete before an absolute timeout and returns the status.
  //!
  //! Unlike `try_wait` with a duration hint, this keeps waiting until completion or timeout. It may repeat wait
  //! attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of `try_wait` when timeout
  //! enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! @param __token Arrival token to wait on.
  //! @param __time Absolute timeout.
  //! @return Completion and report status for the wait operation.
  template <class _Clock, class _Duration>
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status try_wait_until(
    arrival_token __token, const ::cuda::std::chrono::time_point<_Clock, _Duration>& __time, return_status_t) const
  {
    return try_wait_for(__token, (__time - _Clock::now()), return_status);
  }

  //! @brief Tries to wait for an arrival token's phase to complete before an absolute timeout and ignores status.
  //!
  //! Unlike `try_wait` with a duration hint, this keeps waiting until completion or timeout. It may repeat wait
  //! attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of `try_wait` when timeout
  //! enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! @param __token Arrival token to wait on.
  //! @param __time Absolute timeout.
  //! @return `true` if the phase completed before the timeout, otherwise `false`.
  template <class _Clock, class _Duration>
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool try_wait_until(
    arrival_token __token, const ::cuda::std::chrono::time_point<_Clock, _Duration>& __time, ignore_status_t) const
  {
    return try_wait_for(__token, (__time - _Clock::now()), ignore_status);
  }

  //! @brief Tries to wait for a primary phase to complete before a relative timeout and returns the status.
  //!
  //! Unlike `try_wait` with a duration hint, this keeps waiting until completion or timeout. It may repeat wait
  //! attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of `try_wait` when timeout
  //! enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! If `__dur` is nonpositive, this performs a single `test_wait` check.
  //!
  //! @param __phase Primary phase value to wait on.
  //! @param __dur Relative timeout.
  //! @return Completion and report status for the wait operation.
  template <class _Rep, class _Period>
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status try_wait_for(
    ::cuda::std::uint32_t __phase, const ::cuda::std::chrono::duration<_Rep, _Period>& __dur, return_status_t) const
  {
    return __try_wait_for_status(__phase, __dur);
  }

  //! @brief Tries to wait for a primary phase to complete before a relative timeout and ignores status.
  //!
  //! Unlike `try_wait` with a duration hint, this keeps waiting until completion or timeout. It may repeat wait
  //! attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of `try_wait` when timeout
  //! enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! If `__dur` is nonpositive, this performs a single `test_wait` check.
  //!
  //! @param __phase Primary phase value to wait on.
  //! @param __dur Relative timeout.
  //! @return `true` if the phase completed before the timeout, otherwise `false`.
  template <class _Rep, class _Period>
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool try_wait_for(
    ::cuda::std::uint32_t __phase, const ::cuda::std::chrono::duration<_Rep, _Period>& __dur, ignore_status_t) const
  {
    return __try_wait_for_ignoring_status(__phase, __dur);
  }

  //! @brief Tries to wait for a primary phase to complete before an absolute timeout and returns the status.
  //!
  //! Unlike `try_wait` with a duration hint, this keeps waiting until completion or timeout. It may repeat wait
  //! attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of `try_wait` when timeout
  //! enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! @param __phase Primary phase value to wait on.
  //! @param __time Absolute timeout.
  //! @return Completion and report status for the wait operation.
  template <class _Clock, class _Duration>
  [[nodiscard]] _CCCL_HOST_DEVICE_API operation_status try_wait_until(
    ::cuda::std::uint32_t __phase,
    const ::cuda::std::chrono::time_point<_Clock, _Duration>& __time,
    return_status_t) const
  {
    return try_wait_for(__phase, (__time - _Clock::now()), return_status);
  }

  //! @brief Tries to wait for a primary phase to complete before an absolute timeout and ignores status.
  //!
  //! Unlike `try_wait` with a duration hint, this keeps waiting until completion or timeout. It may repeat wait
  //! attempts and check elapsed time to enforce the timeout. Use the duration-hint overload of `try_wait` when timeout
  //! enforcement is unnecessary.
  //! Scheduling or other implementation overhead may delay returning after the timeout.
  //!
  //! @param __phase Primary phase value to wait on.
  //! @param __time Absolute timeout.
  //! @return `true` if the phase completed before the timeout, otherwise `false`.
  template <class _Clock, class _Duration>
  [[nodiscard]] _CCCL_HOST_DEVICE_API bool try_wait_until(
    ::cuda::std::uint32_t __phase,
    const ::cuda::std::chrono::time_point<_Clock, _Duration>& __time,
    ignore_status_t) const
  {
    return try_wait_for(__phase, (__time - _Clock::now()), ignore_status);
  }
};

_CCCL_END_NAMESPACE_CUDA

//! @cond
_CCCL_BEGIN_NAMESPACE_CUDA_DEVICE

//! @brief Returns the native shared-memory mbarrier address for a `cuda::shared_memory_barrier`.
template <::cuda::thread_scope _Scope>
[[nodiscard]] _CCCL_DEVICE_API inline ::cuda::std::uint64_t*
barrier_native_handle(::cuda::shared_memory_barrier<_Scope>& __b)
{
  return __b.__native_handle();
}

_CCCL_END_NAMESPACE_CUDA_DEVICE
//! @endcond

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_DOXYGEN_INVOKED || (CUDA 13.4+ compilation outside NVRTC)

#endif // _CUDA___BARRIER_SHARED_MEMORY_BARRIER_H
