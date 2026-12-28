// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/util_debug.cuh> // IWYU pragma: keep
#include <cub/util_namespace.cuh>

#include <cuda/__device/compute_capability.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__host_stdlib/cstdarg>
#include <cuda/std/__host_stdlib/cstdio> // IWYU pragma: keep
#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_pointer.h>
#include <cuda/std/cstdlib>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

#ifdef _CCCL_DOXYGEN_INVOKED
//! When defined, disables all logging code in CCCL
#  define CCCL_DISABLE_LOGGING
#endif // _CCCL_DOXYGEN_INVOKED

CUB_NAMESPACE_BEGIN
namespace detail
{
//! Returns if logging is enabled via the CCCL_EXPERIMENTAL_LOGGING env variable (always false in device code)
[[nodiscard]] _CCCL_HOST_DEVICE_API inline bool logging_enabled() noexcept
{
#if _CCCL_HOSTED() && !defined(CCCL_DISABLE_LOGGING)
  NV_IF_TARGET(NV_IS_HOST,
               ({
                 _CCCL_DIAG_PUSH
                 _CCCL_DIAG_SUPPRESS_MSVC(4996) // 'getenv': This function or variable may be unsafe.
                 static const bool enabled = [] {
                   const char* const env = ::std::getenv("CCCL_EXPERIMENTAL_LOGGING");
                   return env != nullptr && ::std::atoi(env) != 0;
                 }();
                 _CCCL_DIAG_POP
                 return enabled;
               }),
               ({ return false; }));
#else // _CCCL_HOSTED() && !defined(CCCL_DISABLE_LOGGING)
  return false;
#endif // _CCCL_HOSTED() && !defined(CCCL_DISABLE_LOGGING)
}

//! Logs the message when called from host code, independently of whether logging is enabled via the
//! CCCL_EXPERIMENTAL_LOGGING env variable
_CCCL_ATTRIBUTE_FORMAT(__printf__, 1, 2)
_CCCL_HOST_DEVICE_API inline void log_always([[maybe_unused]] const char* fmt, ...) noexcept
{
#if _CCCL_HOSTED() && !defined(CCCL_DISABLE_LOGGING)
  NV_IF_TARGET(NV_IS_HOST, ({
                 ::std::va_list args;
                 va_start(args, fmt);
                 ::vprintf(fmt, args);
                 va_end(args);
               }));
#endif // _CCCL_HOSTED() && !defined(CCCL_DISABLE_LOGGING)
}

//! Logs the message when called from host code and logging is enabled
_CCCL_ATTRIBUTE_FORMAT(__printf__, 1, 2)
_CCCL_HOST_DEVICE_API inline void log([[maybe_unused]] const char* fmt, ...) noexcept
{
#if _CCCL_HOSTED() && !defined(CCCL_DISABLE_LOGGING)
  NV_IF_TARGET(NV_IS_HOST, ({
                 if (_CUB::detail::logging_enabled())
                 {
                   ::std::va_list args;
                   va_start(args, fmt);
                   ::vprintf(fmt, args);
                   va_end(args);
                 }
               }));

#endif // _CCCL_HOSTED() && !defined(CCCL_DISABLE_LOGGING)
}

#if _CCCL_HOSTED() && (defined(CUB_DEBUG_LOG) || !defined(CCCL_DISABLE_LOGGING))
//! Character traits that select the specialization of ::std::basic_ostream below.
struct log_stream_traits;

//! A minimal output stream that formats into a fixed size character array. The tuning policies provide
//! `operator<<` for any ::std::basic_ostream<CharT, Traits>, so they can be written to this stream without including
//! <ostream> or <sstream>.
using log_stream = ::std::basic_ostream<char, log_stream_traits>;
#endif // _CCCL_HOSTED() && (CUB_DEBUG_LOG || !CCCL_DISABLE_LOGGING)
} // namespace detail
CUB_NAMESPACE_END

#if _CCCL_HOSTED() && (defined(CUB_DEBUG_LOG) || !defined(CCCL_DISABLE_LOGGING))
// CUB only includes <iosfwd>, so the stream that formats the tuning policies cannot be a standard one. The standard
// allows specializing a standard library class template for a program-defined type, here the traits. Output that does
// not fit into the buffer is cut off and ends in "...".
_CCCL_BEGIN_NAMESPACE_STD

template <>
class basic_ostream<char, _CUB::detail::log_stream_traits>
{
  static constexpr ::cuda::std::size_t __capacity = 4096;

  char __buffer_[__capacity + 1];
  ::cuda::std::size_t __size_ = 0;

  _CCCL_HOST_API basic_ostream& __append(const char* __str) noexcept
  {
    for (; *__str != '\0' && __size_ < __capacity; ++__str)
    {
      __buffer_[__size_++] = *__str;
    }
    if (*__str != '\0')
    {
      __buffer_[__capacity - 3] = __buffer_[__capacity - 2] = __buffer_[__capacity - 1] = '.';
    }
    __buffer_[__size_] = '\0';
    return *this;
  }

public:
  _CCCL_HOST_API basic_ostream() noexcept
  {
    __buffer_[0] = '\0';
  }

  //! The null-terminated text written so far
  [[nodiscard]] _CCCL_HOST_API const char* c_str() const noexcept
  {
    return __buffer_;
  }

  _CCCL_HOST_API basic_ostream& operator<<(const char* __str) noexcept
  {
    return __append(__str);
  }

  _CCCL_HOST_API basic_ostream& operator<<(char __c) noexcept
  {
    const char __str[2] = {__c, '\0'};
    return __append(__str);
  }

#  define _CUB_LOG_STREAM_INSERTER(_TYPE, _FORMAT, _PROMOTED)                     \
    _CCCL_HOST_API basic_ostream& operator<<(_TYPE __value) noexcept              \
    {                                                                             \
      char __str[32];                                                             \
      ::snprintf(__str, sizeof(__str), _FORMAT, static_cast<_PROMOTED>(__value)); \
      return __append(__str);                                                     \
    }

  //! Like the standard streams with std::boolalpha, bool is written as true or false
  _CCCL_HOST_API basic_ostream& operator<<(bool __value) noexcept
  {
    return __append(__value ? "true" : "false");
  }

  _CUB_LOG_STREAM_INSERTER(short, "%d", int)
  _CUB_LOG_STREAM_INSERTER(unsigned short, "%u", unsigned)
  _CUB_LOG_STREAM_INSERTER(int, "%d", int)
  _CUB_LOG_STREAM_INSERTER(unsigned, "%u", unsigned)
  _CUB_LOG_STREAM_INSERTER(long, "%ld", long)
  _CUB_LOG_STREAM_INSERTER(unsigned long, "%lu", unsigned long)
  _CUB_LOG_STREAM_INSERTER(long long, "%lld", long long)
  _CUB_LOG_STREAM_INSERTER(unsigned long long, "%llu", unsigned long long)
  _CUB_LOG_STREAM_INSERTER(double, "%g", double)

#  undef _CUB_LOG_STREAM_INSERTER

  //! Any other arithmetic or pointer type would silently convert to one of the types above, e.g. a pointer to bool
  template <class T, ::cuda::std::enable_if_t<::cuda::std::is_arithmetic_v<T> || ::cuda::std::is_pointer_v<T>, int> = 0>
  basic_ostream& operator<<(T) = delete;
};

_CCCL_END_NAMESPACE_STD
#endif // _CCCL_HOSTED() && (CUB_DEBUG_LOG || !CCCL_DISABLE_LOGGING)

CUB_NAMESPACE_BEGIN
namespace detail
{
#if _CCCL_HOSTED() && (defined(CUB_DEBUG_LOG) || !defined(CCCL_DISABLE_LOGGING))
template <typename Policy>
_CCCL_HOST_API void
log_dispatch_impl(const char* device_alg, ::cuda::compute_capability cc, const Policy& active_policy) noexcept
{
  log_stream tuning;
  tuning << active_policy;
#  ifdef CUB_DEBUG_LOG
  _CubLog("Dispatching %s on compute capability %d.%d with tuning: %s\n",
          device_alg,
          cc.major_cap(),
          cc.minor_cap(),
          tuning.c_str());
#  else // ^^^ CUB_DEBUG_LOG ^^^ / vvv !CUB_DEBUG_LOG vvv
  _CUB::detail::log_always(
    "Dispatching %s on compute capability %d.%d with tuning: %s\n",
    device_alg,
    cc.major_cap(),
    cc.minor_cap(),
    tuning.c_str());
#  endif // !CUB_DEBUG_LOG
}
#endif // _CCCL_HOSTED() && (CUB_DEBUG_LOG || !CCCL_DISABLE_LOGGING)

//! Logs the dispatch of a device algorithm together with the active tuning policy
template <typename Policy>
_CCCL_HOST_DEVICE_API void log_dispatch([[maybe_unused]] const char* device_alg,
                                        [[maybe_unused]] ::cuda::compute_capability cc,
                                        [[maybe_unused]] const Policy& active_policy) noexcept
{
#if _CCCL_HOSTED() && defined(CUB_DEBUG_LOG)
  NV_IF_TARGET(NV_IS_HOST, ({ _CUB::detail::log_dispatch_impl(device_alg, cc, active_policy); }))
#elif _CCCL_HOSTED() && !defined(CCCL_DISABLE_LOGGING)
  NV_IF_TARGET(NV_IS_HOST, ({
                 if (_CUB::detail::logging_enabled())
                 {
                   _CUB::detail::log_dispatch_impl(device_alg, cc, active_policy);
                 }
               }))
#endif // _CCCL_HOSTED() && !CUB_DEBUG_LOG && !CCCL_DISABLE_LOGGING
}
} // namespace detail
CUB_NAMESPACE_END

#ifdef CUB_DEBUG_LOG
#  define _CUB_LOG_KERNEL_LAUNCH(                                                             \
    kernel_name, grid_dim_x, grid_dim_y, grid_dim_z, block_dim, smem_bytes, stream, fmt, ...) \
    /* device-side printf does not support %zu */                                             \
    _CubLog("Invoking " kernel_name "<<<{%u, %u, %u}, %u, %llu, %lld>>>()" fmt "\n",          \
            static_cast<unsigned int>(grid_dim_x),                                            \
            static_cast<unsigned int>(grid_dim_y),                                            \
            static_cast<unsigned int>(grid_dim_z),                                            \
            static_cast<unsigned int>(block_dim),                                             \
            static_cast<unsigned long long>(smem_bytes),                                      \
            reinterpret_cast<long long>(stream),                                              \
            ##__VA_ARGS__)
#else // ^^^ CUB_DEBUG_LOG ^^^ / vvv !CUB_DEBUG_LOG vvv
#  define _CUB_LOG_KERNEL_LAUNCH(                                                             \
    kernel_name, grid_dim_x, grid_dim_y, grid_dim_z, block_dim, smem_bytes, stream, fmt, ...) \
    _CUB::detail::log(                                                                        \
      "Invoking " kernel_name "<<<{%u, %u, %u}, %u, %zu, %lld>>>()" fmt "\n",                 \
      static_cast<unsigned int>(grid_dim_x),                                                  \
      static_cast<unsigned int>(grid_dim_y),                                                  \
      static_cast<unsigned int>(grid_dim_z),                                                  \
      static_cast<unsigned int>(block_dim),                                                   \
      static_cast<size_t>(smem_bytes),                                                        \
      reinterpret_cast<long long>(stream),                                                    \
      ##__VA_ARGS__)
#endif // !CUB_DEBUG_LOG

#include <cuda/std/__cccl/epilogue.h>
