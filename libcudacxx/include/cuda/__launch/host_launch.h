//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___LAUNCH_HOST_LAUNCH_H
#define _CUDA___LAUNCH_HOST_LAUNCH_H

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK() && !_CCCL_CUDA_COMPILER(NVRTC)

#  include <cuda/__driver/driver_api.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/std/__functional/invoke.h>
#  include <cuda/std/__fwd/reference_wrapper.h>
#  include <cuda/std/__memory/addressof.h>
#  include <cuda/std/__type_traits/is_function.h>
#  include <cuda/std/__type_traits/is_move_constructible.h>
#  include <cuda/std/__type_traits/is_pointer.h>
#  include <cuda/std/__utility/forward.h>
#  include <cuda/std/__utility/move.h>
#  include <cuda/std/__utility/pod_tuple.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

template <class _Callable>
_CCCL_HOST_API void CUDA_CB __host_func_launcher(void* __callable_ptr)
{
  (*static_cast<_Callable*>(__callable_ptr))();
}

template <class _Callable, class... _Args>
struct __stream_callback_data
{
  _Callable __callable_;
  ::cuda::std::__tuple<_Args...> __args_;

  // Clang 18 and earlier can crash on nested aggregate initialization of an empty [[no_unique_address]] argument.
  [[nodiscard]] _CCCL_HOST_API static ::cuda::std::__tuple<_Args...> __make_args(_Args&&... __args)
  {
    if constexpr (sizeof...(_Args) <= 8)
    {
      return {::cuda::std::move(__args)...};
    }
    else
    {
      // Larger __tuples store each argument in a separate base. Avoid implicit conversions to these bases.
      return {{{::cuda::std::move(__args)}...}};
    }
  }

  [[nodiscard]] _CCCL_HOST_API static __stream_callback_data* __create(_Callable&& __callable, _Args&&... __args)
  {
    return new __stream_callback_data{::cuda::std::move(__callable), __make_args(::cuda::std::move(__args)...)};
  }

  // NVCC ignores the host annotation on an explicitly defaulted destructor.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_HOST_API ~__stream_callback_data() {} // NOLINT(modernize-use-equals-default)
};

// Stream callbacks consume their arguments, while graph callbacks can replay them.
struct __invoke_host_callback
{
  template <class _Callable, class... _Args>
  _CCCL_HOST_API void operator()(_Callable& __callable, _Args&&... __args) const
  {
    static_cast<void>(::cuda::std::__invoke(__callable, ::cuda::std::forward<_Args>(__args)...));
  }
};

// Keep ownership during registration and callback execution without instantiating
// unique_ptr and its deleter for each callable.
template <class _CallbackData>
struct __stream_callback_guard
{
  _CallbackData* __data_;

  _CCCL_HOST_API explicit __stream_callback_guard(_CallbackData* __data) noexcept
      : __data_{__data}
  {}

  __stream_callback_guard(const __stream_callback_guard&)            = delete;
  __stream_callback_guard& operator=(const __stream_callback_guard&) = delete;

  _CCCL_HOST_API ~__stream_callback_guard() noexcept
  {
    delete __data_;
  }
};

template <class _CallbackData>
_CCCL_HOST_API void CUDA_CB __stream_callback_launcher(::CUstream, ::CUresult __status, void* __data_ptr)
{
  auto* const __casted_data_ptr = static_cast<_CallbackData*>(__data_ptr);
  const __stream_callback_guard<_CallbackData> __guard{__casted_data_ptr};

  if (__status == ::CUDA_SUCCESS)
  {
    ::cuda::std::__apply(
      __invoke_host_callback{}, ::cuda::std::move(__casted_data_ptr->__args_), __casted_data_ptr->__callable_);
  }
}

//! @brief Launches a host callable to be executed in stream order on the provided stream
//!
//! Callable and arguments are copied into an internal dynamic allocation to preserve them
//! until the asynchronous call happens. Lambda capture or reference_wrapper can be used if
//! there is a need to pass something by reference.
//!
//! Callable must not call any APIs from cuda, thrust or cub namespaces.
//! It must not call into CUDA Runtime or Driver APIs. It also can't depend on another
//! thread that might block on any asynchronous CUDA work.
//!
//! @param __stream Stream to launch the host function on
//! @param __callable Host function or callable object to call in stream order
//! @param __args Arguments to call the supplied callable with
template <class _Callable, class... _Args>
_CCCL_HOST_API void host_launch(stream_ref __stream, _Callable __callable, _Args... __args)
{
  static_assert(::cuda::std::is_invocable_v<_Callable, _Args...>,
                "Callable can't be called with the supplied arguments");
  static_assert(::cuda::std::is_move_constructible_v<_Callable>, "The callable must be move constructible");
  static_assert((::cuda::std::is_move_constructible_v<_Args> && ...),
                "All callback arguments must be move constructible");

  constexpr auto __has_args = sizeof...(_Args) > 0;

  if constexpr (!__has_args && ::cuda::std::is_function_v<_Callable> && ::cuda::std::is_pointer_v<_Callable>)
  {
    ::cuda::__driver::__launchHostFunc(
      __stream.get(), ::cuda::__host_func_launcher<_Callable>, static_cast<void*>(__callable));
  }
  else if constexpr (!__has_args && ::cuda::std::__is_cuda_std_reference_wrapper_v<_Callable>)
  {
    ::cuda::__driver::__launchHostFunc(
      __stream.get(),
      ::cuda::__host_func_launcher<typename _Callable::type>,
      static_cast<void*>(::cuda::std::addressof(__callable.get())));
  }
  else
  {
    using _CallbackData = __stream_callback_data<_Callable, _Args...>;
    __stream_callback_guard<_CallbackData> __guard{
      _CallbackData::__create(::cuda::std::move(__callable), ::cuda::std::move(__args)...),
    };

    // We use the callback here to have it execute even on stream error, because it needs to free the above allocation
    ::cuda::__driver::__streamAddCallback(
      __stream.get(), ::cuda::__stream_callback_launcher<_CallbackData>, __guard.__data_);
    // The callback owns the allocation only after registration succeeds.
    __guard.__data_ = nullptr;
  }
}

_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK() && !_CCCL_CUDA_COMPILER(NVRTC)

#endif // !_CUDA___LAUNCH_HOST_LAUNCH_H
