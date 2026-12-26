//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___DRIVER_DRIVER_API_H
#define _CUDA___DRIVER_DRIVER_API_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK() && !_CCCL_CUDA_COMPILER(NVRTC)

#  include <cuda/std/__bit/bit_cast.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__exception/cuda_error.h>
#  include <cuda/std/__exception/exception_macros.h>
#  include <cuda/std/__exception/throw_error.h>
#  include <cuda/std/__internal/namespaces.h>
#  include <cuda/std/__limits/numeric_limits.h>
#  include <cuda/std/__type_traits/always_false.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/source_location>

#  include <cuda.h>
#  include <cudaTypedefs.h>

#  include <cuda/std/__cccl/prologue.h>

#  define _CCCL_TRY_DRIVER_API(_NAME, _MSG, ...)                                                                   \
    do                                                                                                             \
    {                                                                                                              \
      const auto __cccl_try_driver_api_status = ::cuda::__driver::__driver_api_status(_NAME(__VA_ARGS__), #_NAME); \
      ::cuda::__driver::__throw_if_failed(__cccl_try_driver_api_status, _MSG);                                     \
    } while (0)

#  define _CCCL_ASSERT_DRIVER_API(_NAME, _MSG, ...)                                                                 \
    do                                                                                                              \
    {                                                                                                               \
      [[maybe_unused]] const auto __cccl_assert_driver_api_status = static_cast<::cudaError_t>(_NAME(__VA_ARGS__)); \
      _CCCL_ASSERT(__cccl_assert_driver_api_status == ::cudaSuccess, _MSG);                                         \
    } while (0)

// Keep lookup checking separate from invocation to avoid spurious uninitialized-output warnings.
#  define _CCCLRT_TRY_DRIVER_FUNCTION(_FN, _MSG, ...)                                          \
    do                                                                                         \
    {                                                                                          \
      const auto& __cccl_driver_function = (_FN);                                              \
      ::cuda::__driver::__throw_if_failed(__cccl_driver_function.__status_, _MSG);             \
      ::cuda::__driver::__throw_if_failed(                                                     \
        ::cuda::__driver::__driver_api_status(                                                 \
          __cccl_driver_function.__fn_(__VA_ARGS__), __cccl_driver_function.__status_.__api_), \
        _MSG);                                                                                 \
    } while (0)

_CCCL_BEGIN_NAMESPACE_CUDA_DRIVER

// Isolate the status-returning driver APIs from the earlier pointer/error-code-returning ABI which was publicly
// visible.
_CCCL_BEGIN_NAMESPACE_ABI_VER4_BUMP

_CCCL_HOST_API inline void __throw_if_failed(
  __driver_status __status,
  const char* __operation_msg,
  const ::cuda::std::source_location& __loc = ::cuda::std::source_location::current())
{
  if (__status.__ok())
  {
    return;
  }

  const char* __msg = __status.__source_ == __driver_error_source::__api_call ? __operation_msg : __status.__message_;
  __msg             = __msg != nullptr ? __msg : __operation_msg;

  switch (__status.__source_)
  {
    case __driver_error_source::__driver_load:
      if (__status.__status_ == ::CUDA_ERROR_NOT_INITIALIZED)
      {
        ::cuda::__throw_cuda_error<::cudaErrorInitializationError>(__msg, __status.__api_, __loc);
      }
      ::cuda::__throw_cuda_error<::cudaErrorUnknown>(__msg, __status.__api_, __loc);
    case __driver_error_source::__entry_point_lookup:
      if (__status.__status_ == ::CUDA_ERROR_INVALID_VALUE)
      {
        ::cuda::__throw_cuda_error<::cudaErrorInvalidValue>(__msg, __status.__api_, __loc);
      }
      if (__status.__status_ == ::CUDA_ERROR_NOT_SUPPORTED)
      {
        ::cuda::__throw_cuda_error<::cudaErrorNotSupported>(__msg, __status.__api_, __loc);
      }
      ::cuda::__throw_cuda_error<::cudaErrorUnknown>(__msg, __status.__api_, __loc);
    case __driver_error_source::__driver_init:
    case __driver_error_source::__api_call:
      ::cuda::__throw_cuda_error(__status.__status_, __msg, __status.__api_, __loc);
    case __driver_error_source::__success:
      ::cuda::__throw_cuda_error<::cudaErrorUnknown>(__msg, __status.__api_, __loc);
  }
  ::cuda::__throw_cuda_error<::cudaErrorUnknown>(__msg, __status.__api_, __loc);
}

//! @brief Converts CUdevice to ordinal device id.
//!
//! @note Currently, CUdevice value is the same as the ordinal device id. But that might change in the future.
[[nodiscard]] _CCCL_HOST_API inline int __cudevice_to_ordinal(::CUdevice __dev) noexcept
{
  return static_cast<int>(__dev);
}

// Version management

[[nodiscard]] _CCCL_HOST_API inline int __getVersion()
{
  static const int __version = []() {
    int __v;
    auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDriverGetVersion);
    _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to check CUDA driver version", &__v);
    return __v;
  }();
  return __version;
}

[[nodiscard]] _CCCL_HOST_API inline bool __version_at_least(int __major, int __minor)
{
  return ::cuda::__driver::__getVersion() >= ::cuda::__driver::__make_version(__major, __minor);
}

[[nodiscard]] _CCCL_HOST_API inline bool __version_below(int __major, int __minor)
{
  return ::cuda::__driver::__getVersion() < ::cuda::__driver::__make_version(__major, __minor);
}

// Device management

[[nodiscard]] _CCCL_HOST_API inline ::CUdevice __deviceGet(int __ordinal)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDeviceGet);
  ::CUdevice __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get device", &__result, __ordinal);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__deviceGetAttributeNoThrow(int& __result, ::CUdevice_attribute __attr, ::CUdevice __device) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDeviceGetAttribute);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__result, __attr, __device);
}

[[nodiscard]] _CCCL_HOST_API inline int __deviceGetAttribute(::CUdevice_attribute __attr, ::CUdevice __device)
{
  int __result;
  _CCCL_TRY_DRIVER_API(
    ::cuda::__driver::__deviceGetAttributeNoThrow, "Failed to get device attribute", __result, __attr, __device);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline int __deviceGetCount()
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDeviceGetCount);
  int __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get device count", &__result);
  return __result;
}

_CCCL_HOST_API inline void __deviceGetName(char* __name_out, int __len, int __ordinal)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDeviceGetName);

  // TODO CUdevice is just an int, we probably could just cast, but for now do the safe thing
  const ::CUdevice __dev = ::cuda::__driver::__deviceGet(__ordinal);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to query the name of a device", __name_out, __len, __dev);
}

[[nodiscard]] _CCCL_HOST_API inline ::cuda::std::size_t __deviceTotalMem(int __ordinal)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDeviceTotalMem);
  ::std::size_t __result;
  const ::CUdevice __dev = ::cuda::__driver::__deviceGet(__ordinal);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to query total memory of a device", &__result, __dev);
  return static_cast<::cuda::std::size_t>(__result);
}

#  if _CCCL_CTK_AT_LEAST(12, 4)
[[nodiscard]] _CCCL_HOST_API inline ::CUdevResource __deviceGetDevResource(::CUdevice __dev, ::CUdevResourceType __type)
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuDeviceGetDevResource, cuDeviceGetDevResource, 12, 4);
  ::CUdevResource __resource{};

  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to query the device SM resource", __dev, &__resource, __type);
  return __resource;
}
#  endif // _CCCL_CTK_AT_LEAST(12, 4)

#  if _CCCL_CTK_AT_LEAST(13, 1)
// Note: this function doesn't need to be [[nodiscard]]. The returned remainder is technically
// an optional output (and can be NULL in the actual driver call), the true return value is
// __groups.
[[nodiscard]] _CCCL_HOST_API inline ::CUdevResource __devSmResourceSplit(
  ::CUdevResource* __groups,
  unsigned int __n_groups,
  const ::CUdevResource& __in_resource,
  ::CU_DEV_SM_RESOURCE_GROUP_PARAMS* __params)
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuDevSmResourceSplit, cuDevSmResourceSplit, 13, 1);
  ::CUdevResource __remainder{};

  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn,
    "Failed to split the SM resource",
    __groups,
    __n_groups,
    &__in_resource,
    &__remainder,
    /*__flags*/ 0U,
    __params);
  return __remainder;
}
#  endif // _CCCL_CTK_AT_LEAST(13, 1)

#  if _CCCL_CTK_AT_LEAST(12, 4)
[[nodiscard]] _CCCL_HOST_API inline ::CUdevResourceDesc
__devResourceGenerateDesc(::CUdevResource* __resources, unsigned int __num_resources)
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuDevResourceGenerateDesc, cuDevResourceGenerateDesc, 12, 4);
  ::CUdevResourceDesc __ret{};

  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn, "Failed to generate a resource descriptor", &__ret, __resources, __num_resources);
  return __ret;
}
#  endif // _CCCL_CTK_AT_LEAST(12, 5)

// Primary context management

[[nodiscard]] _CCCL_HOST_API inline ::CUcontext __primaryCtxRetain(::CUdevice __dev)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDevicePrimaryCtxRetain);
  ::CUcontext __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to retain context for a device", &__result, __dev);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __primaryCtxReleaseNoThrow(::CUdevice __dev) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDevicePrimaryCtxRelease);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __dev);
}

[[nodiscard]] _CCCL_HOST_API inline bool __isPrimaryCtxActive(::CUdevice __dev)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDevicePrimaryCtxGetState);
  int __result;
  unsigned int __dummy;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to check the primary ctx state", __dev, &__dummy, &__result);
  return __result == 1;
}

// Context management

_CCCL_HOST_API inline void __ctxPush(::CUcontext __ctx)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuCtxPushCurrent);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to push context", __ctx);
}

_CCCL_HOST_API inline ::CUcontext __ctxPop()
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuCtxPopCurrent);
  ::CUcontext __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to pop context", &__result);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __ctxGetCurrentNoThrow(::CUcontext& __ctx) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuCtxGetCurrent);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__ctx);
}

[[nodiscard]] _CCCL_HOST_API inline ::CUcontext __ctxGetCurrent()
{
  ::CUcontext __result;
  _CCCL_TRY_DRIVER_API(::cuda::__driver::__ctxGetCurrentNoThrow, "Failed to get current context", __result);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline ::CUdevice __ctxGetDevice()
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuCtxGetDevice);
  ::CUdevice __result{};
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get current context's device", &__result);
  return __result;
}

// Best-effort diagnostic probe; do not use this to select or retain a context.
[[nodiscard]] _CCCL_HOST_API inline bool __has_no_current_context() noexcept
{
  ::CUcontext __ctx = nullptr;
  return ::cuda::__driver::__ctxGetCurrentNoThrow(__ctx) == ::cudaSuccess && __ctx == nullptr;
}

[[nodiscard]] _CCCL_HOST_API inline bool __is_default_stream_without_current_context(::CUstream __stream) noexcept
{
  return (__stream == nullptr || __stream == CU_STREAM_LEGACY || __stream == CU_STREAM_PER_THREAD)
      && ::cuda::__driver::__has_no_current_context();
}

#  define _CCCLRT_DEFAULT_STREAM_WITHOUT_CONTEXT_MESSAGE(_MSG)                                                       \
    _MSG ". The NULL/default stream requires a current CUDA context. Set the current device or make a CUDA context " \
         "current before using the NULL/default stream."

#  define _CCCLRT_STREAM_ERROR_MESSAGE(_STREAM, _MSG)                       \
    (::cuda::__driver::__is_default_stream_without_current_context(_STREAM) \
       ? _CCCLRT_DEFAULT_STREAM_WITHOUT_CONTEXT_MESSAGE(_MSG)               \
       : _MSG)

#  define _CCCLRT_CALL_STREAM_DRIVER_FN(_FN, _DIAGNOSTIC_STREAM, _MSG, ...)                                    \
    do                                                                                                         \
    {                                                                                                          \
      const auto& __cccl_stream_driver_function = (_FN);                                                       \
      ::cuda::__driver::__throw_if_failed(__cccl_stream_driver_function.__status_, _MSG);                      \
      const auto __status = ::cuda::__driver::__driver_api_status(                                             \
        __cccl_stream_driver_function.__fn_(__VA_ARGS__), __cccl_stream_driver_function.__status_.__api_);     \
      if (!__status.__ok())                                                                                    \
      {                                                                                                        \
        ::cuda::__driver::__throw_if_failed(__status, _CCCLRT_STREAM_ERROR_MESSAGE(_DIAGNOSTIC_STREAM, _MSG)); \
      }                                                                                                        \
    } while (0)

// Memory management

_CCCL_HOST_API inline void
__memcpyAsync(void* __dst, const void* __src, ::cuda::std::size_t __count, ::CUstream __stream)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemcpyAsync);
  _CCCLRT_CALL_STREAM_DRIVER_FN(
    __driver_fn,
    __stream,
    "Failed to perform a memcpy",
    reinterpret_cast<::CUdeviceptr>(__dst),
    reinterpret_cast<::CUdeviceptr>(__src),
    __count,
    __stream);
}

#  if _CCCL_CTK_AT_LEAST(13, 0)
_CCCL_HOST_API inline void __streamSynchronize(::CUstream __stream);
[[nodiscard]] _CCCL_HOST_API inline __driver_status
__streamIsCapturingNoThrow(::CUstream __stream, ::CUstreamCaptureStatus& __status) noexcept;

_CCCL_HOST_API inline void __memcpyAsyncWithAttributes(
  void* __dst, const void* __src, ::cuda::std::size_t __count, ::CUstream __stream, ::CUmemcpyAttributes __attributes)
{
  if (__count == 0)
  {
    return;
  }

  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuMemcpyBatchAsync, cuMemcpyBatchAsync, 13, 0);
  // cuMemcpyBatchAsync rejects the legacy default stream and requires a CUDA 13.0+ driver.
  if (__driver_fn.__status_.__ok() && __stream != nullptr && __stream != CU_STREAM_LEGACY)
  {
    ::cuda::std::size_t __zero = 0;
    const auto __status        = ::cuda::__driver::__driver_api_status(
      __driver_fn.__fn_(
        reinterpret_cast<::CUdeviceptr*>(&__dst),
        reinterpret_cast<::CUdeviceptr*>(&__src),
        &__count,
        1,
        &__attributes,
        &__zero,
        1,
        __stream),
      __driver_fn.__status_.__api_);
    if (__status.__ok())
    {
      return;
    }

    // Drivers before CUDA 13.5 cannot capture cuMemcpyBatchAsync; fall back to cuMemcpyAsync
    // during active capture when stream-ordered or relaxed source access is requested.
    if (__status.__status_ == ::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
        && __attributes.srcAccessOrder != ::CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL)
    {
      ::CUstreamCaptureStatus __capture_status = ::CU_STREAM_CAPTURE_STATUS_NONE;
      const auto __capture_query = ::cuda::__driver::__streamIsCapturingNoThrow(__stream, __capture_status);
      if (__capture_query.__ok() && __capture_status == ::CU_STREAM_CAPTURE_STATUS_ACTIVE)
      {
        ::cuda::__driver::__memcpyAsync(__dst, __src, __count, __stream);
        return;
      }
    }

    ::cuda::__driver::__throw_if_failed(
      __status, _CCCLRT_STREAM_ERROR_MESSAGE(__stream, "Failed to perform a memcpy with attributes"));
  }

  ::cuda::__driver::__memcpyAsync(__dst, __src, __count, __stream);
  if (__attributes.srcAccessOrder == ::CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL)
  {
    ::cuda::__driver::__streamSynchronize(__stream);
  }
}

_CCCL_HOST_API inline void __memcpyBatchAsync(
  void** __dsts,
  const void** __srcs,
  const ::cuda::std::size_t* __sizes,
  ::cuda::std::size_t __count,
  ::CUmemcpyAttributes* __attributes,
  ::cuda::std::size_t* __attribute_indices,
  ::cuda::std::size_t __num_attributes,
  ::CUstream __stream)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuMemcpyBatchAsync, cuMemcpyBatchAsync, 13, 0);
  _CCCLRT_CALL_STREAM_DRIVER_FN(
    __driver_fn,
    __stream,
    "Failed to perform a memcpy with attributes",
    reinterpret_cast<::CUdeviceptr*>(__dsts),
    reinterpret_cast<::CUdeviceptr*>(__srcs),
    const_cast<::cuda::std::size_t*>(__sizes),
    __count,
    __attributes,
    __attribute_indices,
    __num_attributes,
    __stream);
}

#  endif // _CCCL_CTK_AT_LEAST(13, 0)

template <typename _Tp>
_CCCL_CONCEPT __cu_driver_memsetable = sizeof(_Tp) == 1 || sizeof(_Tp) == 2 || sizeof(_Tp) == 4;

template <typename _Tp>
_CCCL_HOST_API void __memsetAsync(void* __dst, _Tp __value, ::cuda::std::size_t __count, ::CUstream __stream)
{
  static_assert(__cu_driver_memsetable<_Tp>, "Unsupported type for memset");
  if constexpr (sizeof(_Tp) == 1)
  {
    static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemsetD8Async);
    auto __bits                   = ::cuda::std::bit_cast<unsigned char>(__value);
    _CCCLRT_CALL_STREAM_DRIVER_FN(
      __driver_fn,
      __stream,
      "Failed to perform a memset",
      reinterpret_cast<::CUdeviceptr>(__dst),
      __bits,
      __count,
      __stream);
  }
  else if constexpr (sizeof(_Tp) == 2)
  {
    static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemsetD16Async);
    auto __bits                   = ::cuda::std::bit_cast<unsigned short>(__value);
    _CCCLRT_CALL_STREAM_DRIVER_FN(
      __driver_fn,
      __stream,
      "Failed to perform a memset",
      reinterpret_cast<::CUdeviceptr>(__dst),
      __bits,
      __count,
      __stream);
  }
  else if constexpr (sizeof(_Tp) == 4)
  {
    static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemsetD32Async);
    auto __bits                   = ::cuda::std::bit_cast<unsigned int>(__value);
    _CCCLRT_CALL_STREAM_DRIVER_FN(
      __driver_fn,
      __stream,
      "Failed to perform a memset",
      reinterpret_cast<::CUdeviceptr>(__dst),
      __bits,
      __count,
      __stream);
  }
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__mempoolCreateNoThrow(::CUmemoryPool* __pool, ::CUmemPoolProps* __props) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemPoolCreate);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __pool, __props);
}

_CCCL_HOST_API inline void __mempoolSetAttribute(::CUmemoryPool __pool, ::CUmemPool_attribute __attr, void* __value)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemPoolSetAttribute);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to set attribute for a memory pool", __pool, __attr, __value);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__mempoolGetAttributeNoThrow(::CUmemoryPool __pool, ::CUmemPool_attribute __attr, void* __value) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemPoolGetAttribute);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __pool, __attr, __value);
}

_CCCL_HOST_API inline void __mempoolGetAttributeImpl(::CUmemoryPool __pool, ::CUmemPool_attribute __attr, void* __value)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemPoolGetAttribute);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get attribute for a memory pool", __pool, __attr, __value);
}

template <class _Tp>
_CCCL_HOST_API inline _Tp __mempoolGetAttribute(::CUmemoryPool __pool, ::CUmemPool_attribute __attr)
{
  _Tp __value{};
  ::cuda::__driver::__mempoolGetAttributeImpl(__pool, __attr, &__value);
  return __value;
}

_CCCL_HOST_API inline __driver_status __mempoolDestroyNoThrow(::CUmemoryPool __pool) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemPoolDestroy);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __pool);
}

_CCCL_HOST_API inline void __mempoolDestroy(::CUmemoryPool __pool)
{
  _CCCL_TRY_DRIVER_API(::cuda::__driver::__mempoolDestroyNoThrow, "Failed to destroy a memory pool", __pool);
}

_CCCL_HOST_API inline ::CUdeviceptr
__mallocFromPoolAsync(::cuda::std::size_t __bytes, ::CUmemoryPool __pool, ::CUstream __stream)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemAllocFromPoolAsync);
  ::CUdeviceptr __result        = 0;
  _CCCLRT_CALL_STREAM_DRIVER_FN(
    __driver_fn, __stream, "Failed to allocate memory from a memory pool", &__result, __bytes, __pool, __stream);
  return __result;
}

_CCCL_HOST_API inline void __mempoolTrimTo(::CUmemoryPool __pool, ::cuda::std::size_t __min_bytes_to_keep)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemPoolTrimTo);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to trim a memory pool", __pool, __min_bytes_to_keep);
}

// NOLINTBEGIN(bugprone-exception-escape)
_CCCL_HOST_API inline __driver_status __freeAsyncNoThrow(::CUdeviceptr __dptr, ::CUstream __stream) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemFreeAsync);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __dptr, __stream);
}
// NOLINTEND(bugprone-exception-escape)

_CCCL_HOST_API inline void
__mempoolSetAccess(::CUmemoryPool __pool, ::CUmemAccessDesc* __descs, ::cuda::std::size_t __count)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemPoolSetAccess);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to set access of a memory pool", __pool, __descs, __count);
}

_CCCL_HOST_API inline ::CUmemAccess_flags __mempoolGetAccess(::CUmemoryPool __pool, ::CUmemLocation* __location)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemPoolGetAccess);
  ::CUmemAccess_flags __flags;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get access of a memory pool", &__flags, __pool, __location);
  return __flags;
}

_CCCL_HOST_API inline __driver_status
__mempoolGetAccessNoThrow(::CUmemAccess_flags& __flags, ::CUmemoryPool __pool, ::CUmemLocation* __location) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemPoolGetAccess);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__flags, __pool, __location);
}

#  if _CCCL_CTK_AT_LEAST(13, 0)
_CCCL_HOST_API inline ::CUmemoryPool
__getDefaultMemPool(::CUmemLocation __location, ::CUmemAllocationType_enum __allocation_type)
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuMemGetDefaultMemPool, cuMemGetDefaultMemPool, 13, 0);
  ::CUmemoryPool __result = nullptr;
  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn, "Failed to get default memory pool", &__result, &__location, __allocation_type);
  return __result;
}
#  else // ^^^ _CCCL_CTK_AT_LEAST(13, 0) ^^^ / vvv _CCCL_CTK_BELOW(13, 0) vvv
_CCCL_HOST_API inline ::CUmemoryPool __deviceGetDefaultMemPool(::CUdevice __device)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDeviceGetDefaultMemPool);
  ::CUmemoryPool __result       = nullptr;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get default memory pool", &__result, __device);
  return __result;
}
#  endif // ^^^ _CCCL_CTK_BELOW(13, 0) ^^^

_CCCL_HOST_API inline ::CUdeviceptr __mallocManaged(::cuda::std::size_t __bytes, unsigned int __flags)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemAllocManaged);
  ::CUdeviceptr __result        = 0;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to allocate managed memory", &__result, __bytes, __flags);
  return __result;
}

_CCCL_HOST_API inline void* __mallocHost(::cuda::std::size_t __bytes)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemAllocHost);
  void* __result                = nullptr;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to allocate host memory", &__result, __bytes);
  return __result;
}

_CCCL_HOST_API inline __driver_status __freeNoThrow(::CUdeviceptr __dptr) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemFree);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __dptr);
}

_CCCL_HOST_API inline __driver_status __freeHostNoThrow(void* __dptr) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuMemFreeHost);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __dptr);
}

// Unified Addressing

// TODO: we don't want to have these functions here, refactoring expected
template <::CUpointer_attribute _Attr>
[[nodiscard]] _CCCL_API _CCCL_CONSTEVAL auto __pointer_attribute_value_type_t_impl() noexcept
{
  if constexpr (_Attr == ::CU_POINTER_ATTRIBUTE_CONTEXT)
  {
    return ::CUcontext{};
  }
  else if constexpr (_Attr == ::CU_POINTER_ATTRIBUTE_MEMORY_TYPE)
  {
    return ::CUmemorytype{};
  }
  else if constexpr (_Attr == ::CU_POINTER_ATTRIBUTE_DEVICE_POINTER || _Attr == ::CU_POINTER_ATTRIBUTE_HOST_POINTER)
  {
    return static_cast<void*>(nullptr);
  }
  else if constexpr (_Attr == ::CU_POINTER_ATTRIBUTE_IS_MANAGED || _Attr == ::CU_POINTER_ATTRIBUTE_MAPPED)
  {
    return bool{};
  }
  else if constexpr (_Attr == ::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL)
  {
    return int{};
  }
  else if constexpr (_Attr == ::CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES)
  {
    return ::CUmemAllocationHandleType{};
  }
  else if constexpr (_Attr == ::CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE)
  {
    return ::CUmemoryPool{};
  }
  else
  {
    static_assert(::cuda::std::__always_false_v<decltype(_Attr)>, "not implemented attribute");
  }
}

template <::CUpointer_attribute _Attr>
using __pointer_attribute_value_type_t _CCCL_NODEBUG =
  decltype(::cuda::__driver::__pointer_attribute_value_type_t_impl<_Attr>());

template <::CUpointer_attribute _Attr>
[[nodiscard]] _CCCL_HOST_API inline __driver_status
__pointerGetAttributeNoThrow(__pointer_attribute_value_type_t<_Attr>& __result, const void* __ptr) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuPointerGetAttribute);
  __driver_status __status      = ::cuda::__driver::__driver_success("cuPointerGetAttribute");
  if constexpr (::cuda::std::is_same_v<__pointer_attribute_value_type_t<_Attr>, bool>)
  {
    int __result2{};
    __status = _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__result2, _Attr, reinterpret_cast<::CUdeviceptr>(__ptr));
    if (__status == ::cudaSuccess)
    {
      __result = static_cast<bool>(__result2);
    }
  }
  else
  {
    __status =
      _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, (void*) &__result, _Attr, reinterpret_cast<::CUdeviceptr>(__ptr));
  }
  return __status;
}

template <::CUpointer_attribute _Attr>
[[nodiscard]] _CCCL_HOST_API __pointer_attribute_value_type_t<_Attr> __pointerGetAttribute(const void* __ptr)
{
  __pointer_attribute_value_type_t<_Attr> __result;
  _CCCL_TRY_DRIVER_API(
    ::cuda::__driver::__pointerGetAttributeNoThrow<_Attr>, "Failed to get attribute of a pointer", __result, __ptr);
  return __result;
}

template <::cuda::std::size_t _Np>
[[nodiscard]] _CCCL_HOST_API inline __driver_status __pointerGetAttributesNoThrow(
  ::CUpointer_attribute (&__attrs)[_Np], void* (&__results)[_Np], const void* __ptr) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuPointerGetAttributes);
  return _CCCLRT_CALL_DRIVER_FUNCTION(
    __driver_fn, static_cast<unsigned>(_Np), __attrs, __results, reinterpret_cast<::CUdeviceptr>(__ptr));
}

// Stream management

_CCCL_HOST_API inline void
__streamAddCallback(::CUstream __stream, ::CUstreamCallback __cb, void* __data, unsigned __flags = 0)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamAddCallback);
  _CCCLRT_CALL_STREAM_DRIVER_FN(
    __driver_fn, __stream, "Failed to add a stream callback", __stream, __cb, __data, __flags);
}

[[nodiscard]] _CCCL_HOST_API inline ::CUstream __streamCreateWithPriority(unsigned __flags, int __priority)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamCreateWithPriority);
  ::CUstream __stream;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to create a stream", &__stream, __flags, __priority);
  return __stream;
}

_CCCL_HOST_API inline __driver_status __streamSynchronizeNoThrow(::CUstream __stream) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamSynchronize);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __stream);
}

_CCCL_HOST_API inline void __streamSynchronize(::CUstream __stream)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamSynchronize);
  _CCCLRT_CALL_STREAM_DRIVER_FN(__driver_fn, __stream, "Failed to synchronize a stream", __stream);
}

[[nodiscard]] _CCCL_HOST_API inline ::CUcontext __streamGetCtx(::CUstream __stream)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamGetCtx);
  ::CUcontext __result;
  _CCCLRT_CALL_STREAM_DRIVER_FN(__driver_fn, __stream, "Failed to get context from a stream", __stream, &__result);
  return __result;
}

#  if _CCCL_CTK_AT_LEAST(12, 5)
struct __ctx_from_stream
{
  enum class __kind
  {
    __device,
    __green
  };

  __kind __ctx_kind_;
  ::CUcontext __ctx_device_;
  ::CUgreenCtx __ctx_green_;
};

[[nodiscard]] _CCCL_HOST_API inline __ctx_from_stream __streamGetCtx_v2(::CUstream __stream)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuStreamGetCtx, cuStreamGetCtx_v2, 12, 5);

  __ctx_from_stream __result{};

  _CCCLRT_CALL_STREAM_DRIVER_FN(
    __driver_fn,
    __stream,
    "Failed to get context from a stream",
    __stream,
    &__result.__ctx_device_,
    &__result.__ctx_green_);

  if (__result.__ctx_green_)
  {
    __result.__ctx_kind_ = __ctx_from_stream::__kind::__green;
  }
  else
  {
    __result.__ctx_kind_ = __ctx_from_stream::__kind::__device;
  }
  return __result;
}
#  endif // _CCCL_CTK_AT_LEAST(12, 5)

// TODO: make this available since CUDA 12.8
#  if _CCCL_CTK_AT_LEAST(13, 0)
[[nodiscard]] _CCCL_HOST_API inline ::CUdevice __streamGetDevice(::CUstream __stream)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuStreamGetDevice, cuStreamGetDevice, 12, 8);
  ::CUdevice __result{};
  _CCCLRT_CALL_STREAM_DRIVER_FN(__driver_fn, __stream, "Failed to get the device of the stream", __stream, &__result);
  return __result;
}
#  endif // _CCCL_CTK_AT_LEAST(13, 0)

_CCCL_HOST_API inline void __streamWaitEvent(::CUstream __stream, ::CUevent __evnt)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamWaitEvent);
  _CCCLRT_CALL_STREAM_DRIVER_FN(
    __driver_fn, __stream, "Failed to make a stream wait for an event", __stream, __evnt, ::CU_EVENT_WAIT_DEFAULT);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __streamQueryNoThrow(::CUstream __stream) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamQuery);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __stream);
}

[[nodiscard]] _CCCL_HOST_API inline bool __streamQuery(::CUstream __stream)
{
  const auto __status = ::cuda::__driver::__streamQueryNoThrow(__stream);
  switch (static_cast<::cudaError_t>(__status))
  {
    case ::cudaErrorNotReady:
      return false;
    case ::cudaSuccess:
      return true;
    default:
      ::cuda::__driver::__throw_if_failed(__status, _CCCLRT_STREAM_ERROR_MESSAGE(__stream, "Failed to query stream"));
      return false;
  }
}

[[nodiscard]] _CCCL_HOST_API inline int __streamGetPriority(::CUstream __stream)
{
  int __priority;
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamGetPriority);
  _CCCLRT_CALL_STREAM_DRIVER_FN(__driver_fn, __stream, "Failed to get the priority of a stream", __stream, &__priority);
  return __priority;
}

[[nodiscard]] _CCCL_HOST_API inline unsigned long long __streamGetId(::CUstream __stream)
{
  unsigned long long __id;
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamGetId);
  _CCCLRT_CALL_STREAM_DRIVER_FN(__driver_fn, __stream, "Failed to get the ID of a stream", __stream, &__id);
  return __id;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __streamDestroyNoThrow(::CUstream __stream) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamDestroy);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __stream);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__threadExchangeStreamCaptureModeNoThrow(::CUstreamCaptureMode& __mode) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuThreadExchangeStreamCaptureMode);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__mode);
}

_CCCL_HOST_API inline void __threadExchangeStreamCaptureMode(::CUstreamCaptureMode& __mode)
{
  _CCCL_TRY_DRIVER_API(::cuda::__driver::__threadExchangeStreamCaptureModeNoThrow,
                       "Failed to exchange the thread's stream capture mode",
                       __mode);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__streamIsCapturingNoThrow(::CUstream __stream, ::CUstreamCaptureStatus& __status) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamIsCapturing);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __stream, &__status);
}

[[nodiscard]] _CCCL_HOST_API inline ::CUstreamCaptureStatus __streamIsCapturing(::CUstream __stream)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuStreamIsCapturing);
  ::CUstreamCaptureStatus __ret{};

  _CCCLRT_CALL_STREAM_DRIVER_FN(__driver_fn, __stream, "Failed to get the capture status of a stream", __stream, &__ret);
  return __ret;
}

// Event management

[[nodiscard]] _CCCL_HOST_API inline ::CUevent __eventCreate(unsigned __flags)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuEventCreate);
  ::CUevent __evnt;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to create a CUDA event", &__evnt, __flags);
  return __evnt;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __eventDestroyNoThrow(::CUevent __evnt) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuEventDestroy);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __evnt);
}

[[nodiscard]] _CCCL_HOST_API inline float __eventElapsedTime(::CUevent __start, ::CUevent __end)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuEventElapsedTime);
  float __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get event elapsed time", &__result, __start, __end);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __eventQueryNoThrow(::CUevent __evnt) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuEventQuery);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __evnt);
}

_CCCL_HOST_API inline void __eventRecord(::CUevent __evnt, ::CUstream __stream)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuEventRecord);
  _CCCLRT_CALL_STREAM_DRIVER_FN(__driver_fn, __stream, "Failed to record an event", __evnt, __stream);
}

_CCCL_HOST_API inline void __eventSynchronize(::CUevent __evnt)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuEventSynchronize);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to synchronize an event", __evnt);
}

// Library management

[[nodiscard]] _CCCL_HOST_API inline ::CUfunction __kernelGetFunction(::CUkernel __kernel)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuKernelGetFunction);
  ::CUfunction __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get kernel function", &__result, __kernel);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline int
__kernelGetAttribute(::CUfunction_attribute __attr, ::CUkernel __kernel, ::CUdevice __dev)
{
  int __value;
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuKernelGetAttribute);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get kernel attribute", &__value, __attr, __kernel, __dev);
  return __value;
}

#  if _CCCL_CTK_AT_LEAST(12, 3)
[[nodiscard]] _CCCL_HOST_API inline const char* __kernelGetName(::CUkernel __kernel)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuKernelGetName, cuKernelGetName, 12, 3);
  const char* __name;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get kernel name", &__name, __kernel);
  return __name;
}
#  endif // _CCCL_CTK_AT_LEAST(12, 3)

[[nodiscard]] _CCCL_HOST_API inline ::CUlibrary __libraryLoadData(
  const void* __code,
  ::CUjit_option* __jit_opts,
  void** __jit_opt_vals,
  unsigned __njit_opts,
  ::CUlibraryOption* __lib_opts,
  void** __lib_opt_vals,
  unsigned __nlib_opts)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuLibraryLoadData);
  ::CUlibrary __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn,
    "Failed to load a library from data",
    &__result,
    __code,
    __jit_opts,
    __jit_opt_vals,
    __njit_opts,
    __lib_opts,
    __lib_opt_vals,
    __nlib_opts);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline ::CUkernel __libraryGetKernel(::CUlibrary __library, const char* __name)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuLibraryGetKernel);
  ::CUkernel __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get kernel from library", &__result, __library, __name);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __libraryUnloadNoThrow(::CUlibrary __library) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuLibraryUnload);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __library);
}

#  if _CCCL_CTK_AT_LEAST(12, 5)
[[nodiscard]] _CCCL_HOST_API inline ::CUlibrary __kernelGetLibrary(::CUkernel __kernel)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuKernelGetLibrary, cuKernelGetLibrary, 12, 5);
  ::CUlibrary __lib;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get the library from kernel", &__lib, __kernel);
  return __lib;
}
#  endif // _CCCL_CTK_AT_LEAST(12, 5)

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__libraryGetKernelNoThrow(::CUkernel& __kernel, ::CUlibrary __lib, const char* __name) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuLibraryGetKernel);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__kernel, __lib, __name);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __libraryGetGlobalNoThrow(
  ::CUdeviceptr& __dptr, ::cuda::std::size_t& __nbytes, ::CUlibrary __lib, const char* __name) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuLibraryGetGlobal);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__dptr, &__nbytes, __lib, __name);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __libraryGetManagedNoThrow(
  ::CUdeviceptr& __dptr, ::cuda::std::size_t& __nbytes, ::CUlibrary __lib, const char* __name) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuLibraryGetManaged);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__dptr, &__nbytes, __lib, __name);
}

// Execution control

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__functionGetAttributeNoThrow(int& __value, ::CUfunction_attribute __attr, ::CUfunction __kernel) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuFuncGetAttribute);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__value, __attr, __kernel);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __functionLoadNoThrow(::CUfunction __kernel) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_TYPED(::CUresult(CUDAAPI*)(::CUfunction), "cuFuncLoad", 12, 4);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __kernel);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__functionSetAttributeNoThrow(::CUfunction __kernel, ::CUfunction_attribute __attr, int __value) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuFuncSetAttribute);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __kernel, __attr, __value);
}

_CCCL_HOST_API inline void __launchHostFunc(::CUstream __stream, ::CUhostFn __fn, void* __data)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuLaunchHostFunc);
  _CCCLRT_CALL_STREAM_DRIVER_FN(__driver_fn, __stream, "Failed to launch host function", __stream, __fn, __data);
}

_CCCL_HOST_API inline void
__launchKernel(::CUlaunchConfig& __config, ::CUfunction __kernel, void* __args[], void* __extra[] = nullptr)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuLaunchKernelEx);
  _CCCLRT_CALL_STREAM_DRIVER_FN(
    __driver_fn, __config.hStream, "Failed to launch kernel", &__config, __kernel, __args, __extra);
}

// Graph management

[[nodiscard]] _CCCL_HOST_API inline ::CUgraphNode __graphAddKernelNode(
  ::CUgraph __graph, const ::CUgraphNode __deps[], ::cuda::std::size_t __ndeps, ::CUDA_KERNEL_NODE_PARAMS& __node_params)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuGraphAddKernelNode);
  ::CUgraphNode __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn, "Failed to add a node to a graph", &__result, __graph, __deps, __ndeps, &__node_params);
  return __result;
}

_CCCL_HOST_API inline void
__graphKernelNodeSetAttribute(::CUgraphNode __node, ::CUkernelNodeAttrID __id, const ::CUkernelNodeAttrValue& __value)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuGraphKernelNodeSetAttribute);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to set kernel node parameters", __node, __id, &__value);
}

// Peer Context Memory Access

[[nodiscard]] _CCCL_HOST_API inline bool __deviceCanAccessPeer(::CUdevice __dev, ::CUdevice __peer_dev)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDeviceCanAccessPeer);
  int __result;
  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn, "Failed to query if device can access peer's memory", &__result, __dev, __peer_dev);
  return static_cast<bool>(__result);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__deviceCanAccessPeerNoThrow(int& __result, ::CUdevice __dev, ::CUdevice __peer_dev) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuDeviceCanAccessPeer);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__result, __dev, __peer_dev);
}

// Logical endpoints

#  if _CCCL_CTK_AT_LEAST(13, 3)
[[nodiscard]]
_CCCL_HOST_API inline __driver_status
__logicalEndpointIdReserveNoThrow(::CUlogicalEndpointId* __base_le_id, ::cuda::std::uint32_t __count) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointIdReserve, cuLogicalEndpointIdReserve, 13, 3);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __base_le_id, static_cast<::cuuint32_t>(__count));
}

[[nodiscard]] _CCCL_HOST_API inline ::CUlogicalEndpointId __logicalEndpointIdReserve(::cuda::std::uint32_t __count)
{
  ::CUlogicalEndpointId __base_le_id{};
  _CCCL_TRY_DRIVER_API(
    ::cuda::__driver::__logicalEndpointIdReserveNoThrow,
    "Failed to reserve logical endpoint IDs",
    &__base_le_id,
    __count);
  return __base_le_id;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__logicalEndpointIdReleaseNoThrow(::CUlogicalEndpointId __base_le_id, ::cuda::std::uint32_t __count) noexcept
{
  if (__count == 0)
  {
    return ::cuda::__driver::__driver_success("cuLogicalEndpointIdRelease");
  }

  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointIdRelease, cuLogicalEndpointIdRelease, 13, 3);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __base_le_id, static_cast<::cuuint32_t>(__count));
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__logicalEndpointCreateNoThrow(::CUlogicalEndpointId __le_id, const ::CUlogicalEndpointProp* __prop) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointCreate, cuLogicalEndpointCreate, 13, 3);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __le_id, __prop);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__logicalEndpointAddDeviceNoThrow(::CUlogicalEndpointId __le_id, ::CUdevice __device) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointAddDevice, cuLogicalEndpointAddDevice, 13, 3);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __le_id, __device);
}

_CCCL_HOST_API inline void __logicalEndpointAddDevice(::CUlogicalEndpointId __le_id, ::CUdevice __device)
{
  _CCCL_TRY_DRIVER_API(
    ::cuda::__driver::__logicalEndpointAddDeviceNoThrow,
    "Failed to add a device to a logical endpoint",
    __le_id,
    __device);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__logicalEndpointDestroyNoThrow(::CUlogicalEndpointId __le_id) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointDestroy, cuLogicalEndpointDestroy, 13, 3);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __le_id);
}

_CCCL_HOST_API inline void
__logicalEndpointExport(void* __handle, ::CUlogicalEndpointId __le_id, ::CUlogicalEndpointIpcHandleType __handle_type)
{
  if (::cuda::__driver::__version_below(13, 4))
  {
    _CCCL_THROW(
      ::cuda::cuda_error, ::cudaErrorNotSupported, "Logical endpoint fabric IPC export requires a CUDA 13.4 driver");
  }
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointExport, cuLogicalEndpointExport, 13, 4);
  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn, "Failed to export a logical endpoint handle", __handle, __le_id, __handle_type);
}

_CCCL_HOST_API inline void __logicalEndpointImport(
  ::CUlogicalEndpointId __le_id, const void* __handle, ::CUlogicalEndpointIpcHandleType __handle_type)
{
  if (::cuda::__driver::__version_below(13, 4))
  {
    _CCCL_THROW(
      ::cuda::cuda_error, ::cudaErrorNotSupported, "Logical endpoint fabric IPC import requires a CUDA 13.4 driver");
  }
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointImport, cuLogicalEndpointImport, 13, 4);
  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn, "Failed to import a logical endpoint handle", __le_id, __handle, __handle_type);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __logicalEndpointBindAddrNoThrow(
  ::CUlogicalEndpointId __le_id,
  ::CUdevice __device,
  ::cuda::std::uint64_t __offset,
  void* __ptr,
  ::cuda::std::uint64_t __bytes,
  unsigned long long __flags = 0) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointBindAddr, cuLogicalEndpointBindAddr, 13, 3);
  return _CCCLRT_CALL_DRIVER_FUNCTION(
    __driver_fn,
    __le_id,
    __device,
    static_cast<::cuuint64_t>(__offset),
    __ptr,
    static_cast<::cuuint64_t>(__bytes),
    __flags);
}

_CCCL_HOST_API inline void __logicalEndpointBindAddr(
  ::CUlogicalEndpointId __le_id,
  ::CUdevice __device,
  ::cuda::std::uint64_t __offset,
  void* __ptr,
  ::cuda::std::uint64_t __bytes,
  unsigned long long __flags = 0)
{
  _CCCL_TRY_DRIVER_API(
    ::cuda::__driver::__logicalEndpointBindAddrNoThrow,
    "Failed to bind a virtual address to a logical endpoint",
    __le_id,
    __device,
    __offset,
    __ptr,
    __bytes,
    __flags);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __logicalEndpointBindMemNoThrow(
  ::CUlogicalEndpointId __le_id,
  ::CUdevice __device,
  ::cuda::std::uint64_t __offset,
  ::CUmemGenericAllocationHandle __handle,
  ::cuda::std::uint64_t __handle_offset,
  ::cuda::std::uint64_t __bytes,
  unsigned long long __flags = 0) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointBindMem, cuLogicalEndpointBindMem, 13, 3);
  return _CCCLRT_CALL_DRIVER_FUNCTION(
    __driver_fn,
    __le_id,
    __device,
    static_cast<::cuuint64_t>(__offset),
    __handle,
    static_cast<::cuuint64_t>(__handle_offset),
    static_cast<::cuuint64_t>(__bytes),
    __flags);
}

_CCCL_HOST_API inline void __logicalEndpointBindMem(
  ::CUlogicalEndpointId __le_id,
  ::CUdevice __device,
  ::cuda::std::uint64_t __offset,
  ::CUmemGenericAllocationHandle __handle,
  ::cuda::std::uint64_t __handle_offset,
  ::cuda::std::uint64_t __bytes,
  unsigned long long __flags = 0)
{
  _CCCL_TRY_DRIVER_API(
    ::cuda::__driver::__logicalEndpointBindMemNoThrow,
    "Failed to bind a memory handle to a logical endpoint",
    __le_id,
    __device,
    __offset,
    __handle,
    __handle_offset,
    __bytes,
    __flags);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __logicalEndpointUnbindNoThrow(
  ::CUlogicalEndpointId __le_id,
  ::CUdevice __device,
  ::cuda::std::uint64_t __offset,
  ::cuda::std::uint64_t __bytes) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointUnbind, cuLogicalEndpointUnbind, 13, 3);
  return _CCCLRT_CALL_DRIVER_FUNCTION(
    __driver_fn, __le_id, __device, static_cast<::cuuint64_t>(__offset), static_cast<::cuuint64_t>(__bytes));
}

_CCCL_HOST_API inline void __logicalEndpointUnbind(
  ::CUlogicalEndpointId __le_id, ::CUdevice __device, ::cuda::std::uint64_t __offset, ::cuda::std::uint64_t __bytes)
{
  _CCCL_TRY_DRIVER_API(
    ::cuda::__driver::__logicalEndpointUnbindNoThrow,
    "Failed to unbind a logical endpoint range",
    __le_id,
    __device,
    __offset,
    __bytes);
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __logicalEndpointGetLimitsNoThrow(
  ::cuda::std::uint64_t& __bind_alignment,
  ::cuda::std::uint64_t& __max_size,
  const ::CUlogicalEndpointProp* __prop) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointGetLimits, cuLogicalEndpointGetLimits, 13, 3);
  ::cuuint64_t __native_bind_alignment{};
  ::cuuint64_t __native_max_size{};
  const auto __status = _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, &__native_bind_alignment, &__native_max_size, __prop);
  if (__status.__ok())
  {
    __bind_alignment = static_cast<::cuda::std::uint64_t>(__native_bind_alignment);
    __max_size       = static_cast<::cuda::std::uint64_t>(__native_max_size);
  }
  return __status;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status
__logicalEndpointQueryNoThrow(bool& __result, ::CUlogicalEndpointId __le_id, ::cuda::std::uint32_t __count) noexcept
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuLogicalEndpointQuery, cuLogicalEndpointQuery, 13, 3);
  int __query_status{};
  const auto __status =
    _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __le_id, static_cast<::cuuint32_t>(__count), &__query_status);
  if (__status == ::cudaSuccess)
  {
    __result = __query_status != 0;
  }
  return __status;
}

[[nodiscard]] _CCCL_HOST_API inline bool
__logicalEndpointQuery(::CUlogicalEndpointId __le_id, ::cuda::std::uint32_t __count)
{
  bool __result{};
  _CCCL_TRY_DRIVER_API(
    ::cuda::__driver::__logicalEndpointQueryNoThrow,
    "Failed to query logical endpoint readiness",
    __result,
    __le_id,
    __count);
  return __result;
}
#  endif // _CCCL_CTK_AT_LEAST(13, 3)

// Green contexts

#  if _CCCL_CTK_AT_LEAST(12, 5)
// Add actual resource description input once exposure is ready
[[nodiscard]] _CCCL_HOST_API inline ::CUgreenCtx
__greenCtxCreate(::CUdevice __dev, ::CUdevResourceDesc __descriptor = nullptr)
{
  ::CUgreenCtx __result;
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuGreenCtxCreate, cuGreenCtxCreate, 12, 5);
  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn, "Failed to create a green context", &__result, __descriptor, __dev, ::CU_GREEN_CTX_DEFAULT_STREAM);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline __driver_status __greenCtxDestroyNoThrow(::CUgreenCtx __green_ctx) noexcept
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuGreenCtxDestroy, cuGreenCtxDestroy, 12, 5);
  return _CCCLRT_CALL_DRIVER_FUNCTION(__driver_fn, __green_ctx);
}

[[nodiscard]] _CCCL_HOST_API inline ::CUdevResource __ctxGetDevResource(::CUcontext __ctx, ::CUdevResourceType __type)
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuCtxGetDevResource, cuCtxGetDevResource, 12, 5);
  ::CUdevResource __result{};

  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to query a device resource of a context", __ctx, &__result, __type);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline ::CUcontext __ctxFromGreenCtx(::CUgreenCtx __green_ctx)
{
  ::CUcontext __result;
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuCtxFromGreenCtx, cuCtxFromGreenCtx, 12, 5);
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to convert a green context", &__result, __green_ctx);
  return __result;
}

[[nodiscard]] _CCCL_HOST_API inline ::CUstream
__greenCtxStreamCreate(::CUgreenCtx __green_ctx, unsigned int __flags, int __priority)
{
  static const auto __driver_fn =
    _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuGreenCtxStreamCreate, cuGreenCtxStreamCreate, 12, 5);
  ::CUstream __result{};

  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn,
    "Failed to create a stream from a green context",
    &__result,
    __green_ctx,
    // From the driver docs (as of 13.3.1):
    //
    // > The supported values for flags are:
    // >
    // > - CU_STREAM_NON_BLOCKING: This must be specified
    __flags | ::CU_STREAM_NON_BLOCKING,
    __priority);
  return __result;
}

#  endif // _CCCL_CTK_AT_LEAST(12, 5)

#  if _CCCL_CTK_AT_LEAST(13, 0)
[[nodiscard]] _CCCL_HOST_API inline unsigned long long __greenCtxGetId(::CUgreenCtx __green_ctx)
{
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED(cuGreenCtxGetId, cuGreenCtxGetId, 13, 0);
  unsigned long long __id;
  _CCCLRT_TRY_DRIVER_FUNCTION(__driver_fn, "Failed to get the ID of a green context", __green_ctx, &__id);
  return __id;
}
#  endif // _CCCL_CTK_AT_LEAST(13, 0)

[[nodiscard]] _CCCL_HOST_API inline ::cuda::std::size_t
__cutensormap_size_bytes(::cuda::std::size_t __num_items, ::CUtensorMapDataType __data_type)
{
  constexpr auto __max_size = (::cuda::std::numeric_limits<::cuda::std::size_t>::max)();
  switch (__data_type)
  {
    case ::CU_TENSOR_MAP_DATA_TYPE_UINT8:
#  if _CCCL_CTK_AT_LEAST(12, 8)
    case ::CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B:
#  endif // _CCCL_CTK_AT_LEAST(12, 8)
      return __num_items;
    case ::CU_TENSOR_MAP_DATA_TYPE_UINT16:
    case ::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16:
    case ::CU_TENSOR_MAP_DATA_TYPE_FLOAT16:
      if (__num_items > __max_size / 2)
      {
        _CCCL_THROW_STD(invalid_argument, "Number of items must be less than or equal to 2^64 / 2");
      }
      return __num_items * 2;
    case ::CU_TENSOR_MAP_DATA_TYPE_INT32:
    case ::CU_TENSOR_MAP_DATA_TYPE_UINT32:
    case ::CU_TENSOR_MAP_DATA_TYPE_FLOAT32:
    case ::CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ:
    case ::CU_TENSOR_MAP_DATA_TYPE_TFLOAT32:
    case ::CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ:
      if (__num_items > __max_size / 4)
      {
        _CCCL_THROW_STD(invalid_argument, "Number of items must be less than or equal to 2^64 / 4");
      }
      return __num_items * 4;
    case ::CU_TENSOR_MAP_DATA_TYPE_INT64:
    case ::CU_TENSOR_MAP_DATA_TYPE_UINT64:
    case ::CU_TENSOR_MAP_DATA_TYPE_FLOAT64:
      if (__num_items > __max_size / 8)
      {
        _CCCL_THROW_STD(invalid_argument, "Number of items must be less than or equal to 2^64 / 8");
      }
      return __num_items * 8;
#  if _CCCL_CTK_AT_LEAST(12, 8)
    case ::CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B:
    case ::CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B:
      return __num_items / 2;
#  endif // _CCCL_CTK_AT_LEAST(12, 8)
  }
  return 0; // MSVC workaround
}

[[nodiscard]] _CCCL_HOST_API inline ::CUtensorMap __tensorMapEncodeTiled(
  ::CUtensorMapDataType __tensorDataType,
  ::cuda::std::uint32_t __tensorRank,
  void* __globalAddress,
  const ::cuda::std::uint64_t* __globalDim,
  const ::cuda::std::uint64_t* __globalStrides,
  const ::cuda::std::uint32_t* __boxDim,
  const ::cuda::std::uint32_t* __elementStrides,
  ::CUtensorMapInterleave __interleave,
  ::CUtensorMapSwizzle __swizzle,
  ::CUtensorMapL2promotion __l2Promotion,
  ::CUtensorMapFloatOOBfill __oobFill)
{
  ::CUtensorMap __tensorMap{};
  static const auto __driver_fn = _CCCLRT_GET_DRIVER_FUNCTION(cuTensorMapEncodeTiled);
  _CCCLRT_TRY_DRIVER_FUNCTION(
    __driver_fn,
    "Failed to encode TMA descriptor",
    &__tensorMap,
    __tensorDataType,
    __tensorRank,
    __globalAddress,
    __globalDim,
    __globalStrides,
    __boxDim,
    __elementStrides,
    __interleave,
    __swizzle,
    __l2Promotion,
    __oobFill);
  // workaround for nvbug 5736804
  if (::cuda::__driver::__version_below(13, 2))
  {
    const auto __tensor_req_size                = __globalDim[__tensorRank - 1] * __globalStrides[__tensorRank - 1];
    ::cuda::std::size_t __tensor_req_size_bytes = 0;
    __tensor_req_size_bytes   = ::cuda::__driver::__cutensormap_size_bytes(__tensor_req_size, __tensorDataType);
    const auto __tensorMapPtr = reinterpret_cast<::cuda::std::uint64_t*>(&__tensorMap);
    if (__tensor_req_size_bytes < 128 * 1024) // 128 KiB
    {
      __tensorMapPtr[1] &= ~(::cuda::std::uint64_t{1} << 21); // clear the bit
    }
    else
    {
      __tensorMapPtr[1] |= ::cuda::std::uint64_t{1} << 21; // set the bit
    }
  }
  return __tensorMap;
}

#  undef _CCCLRT_GET_DRIVER_FUNCTION
#  undef _CCCLRT_GET_DRIVER_FUNCTION_VERSIONED
#  undef _CCCLRT_DEFAULT_STREAM_WITHOUT_CONTEXT_MESSAGE
#  undef _CCCLRT_STREAM_ERROR_MESSAGE
#  undef _CCCLRT_CALL_STREAM_DRIVER_FN

_CCCL_END_NAMESPACE_ABI_VER4_BUMP

_CCCL_END_NAMESPACE_CUDA_DRIVER

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK() && !_CCCL_CUDA_COMPILER(NVRTC)

#endif // _CUDA___DRIVER_DRIVER_API_H
