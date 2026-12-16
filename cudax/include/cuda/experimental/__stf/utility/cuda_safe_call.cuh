//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @dir utility
 *
 * @brief Utility functions and classes
 */
/**
 * @file
 * @brief Facilities for error detection and error handling
 */

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__exception/exception_macros.h>
#include <cuda/std/__host_stdlib/cstdio>
#include <cuda/std/source_location>
#include <cuda/std/variant>

#include <cuda/experimental/__stf/utility/exception_policy.cuh>
#include <cuda/experimental/__stf/utility/source_location.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include <cuda.h>
#include <cuda_occupancy.h>
#include <cuda_runtime.h> // IWYU pragma: keep

#if __has_include(<cublas_v2.h>)
#  include <cublas_v2.h>
#endif
#if __has_include(<cusolverDn.h>)
#  include <cusolverDn.h> // IWYU pragma: keep
#endif

namespace cuda::experimental::stf
{
#if __has_include(<cusolverDn.h>)
// Undocumented
_CCCL_HOST_API inline const char* cusolverGetErrorString(const cusolverStatus_t status)
{
  switch (status)
  {
    default:
      break;
// NOLINTNEXTLINE(readability-identifier-naming) -- deliberately unpronounceable, undefined after the switch
#  define _b738a2a5fe81ee876deadae4a109521c(x) \
    case x:                                    \
      return #x
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_SUCCESS);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_NOT_INITIALIZED);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_ALLOC_FAILED);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_INVALID_VALUE);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_ARCH_MISMATCH);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_MAPPING_ERROR);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_EXECUTION_FAILED);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_INTERNAL_ERROR);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_NOT_SUPPORTED);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_ZERO_PIVOT);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_INVALID_LICENSE);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_PARAMS_INVALID);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_PARAMS_INVALID_PREC);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_PARAMS_INVALID_REFINE);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_PARAMS_INVALID_MAXITER);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_INTERNAL_ERROR);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_NOT_SUPPORTED);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_OUT_OF_RANGE);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_NRHS_NOT_SUPPORTED_FOR_REFINE_GMRES);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_INFOS_NOT_DESTROYED);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_IRS_MATRIX_SINGULAR);
      _b738a2a5fe81ee876deadae4a109521c(CUSOLVER_STATUS_INVALID_WORKSPACE);
#  undef _b738a2a5fe81ee876deadae4a109521c
  }
  return "Unknown cuSOLVER status";
}
#endif

class cuda_exception;

// Every CUDA success status is zero, which is what lets cuda_status_traits_base::success() be T{}.
static_assert(cudaSuccess == 0 && CUDA_SUCCESS == 0 && CUDA_OCC_SUCCESS == 0
#if __has_include(<cublas_v2.h>)
                && CUBLAS_STATUS_SUCCESS == 0
#endif
#if __has_include(<cusolverDn.h>)
                && CUSOLVER_STATUS_SUCCESS == 0
#endif
              ,
              "a CUDA success status is no longer zero; revise cuda_status_traits_base::success()");

/**
 * @brief The part of @ref status_traits common to the CUDA status types: success is the zero
 * enumerator, and the exception is a @ref cuda_exception. A specialization inherits it and
 * defines only `name`.
 *
 * @tparam T the CUDA status type
 */
template <class T>
struct cuda_status_traits_base
{
  //! @brief The success value, the zero enumerator.
  //! @return `T{}`
  _CCCL_HOST_API static constexpr T success() noexcept
  {
    return T{};
  }

  //! @brief The exception `unwind` throws and exception-only policies receive.
  //! @param[in] status the status
  //! @param[in] loc the location reported in the message
  //! @return `cuda_exception(status, loc)`
  static cuda_exception to_exception(T status, ::cuda::std::source_location loc);
};

/**
 * @brief Makes the CUDA runtime's `cudaError_t` a status for `policy << status`; see
 * @ref status_traits.
 */
template <>
struct status_traits<cudaError_t> : cuda_status_traits_base<cudaError_t>
{
  //! @brief The status's name and description, from `cudaGetErrorName` and `cudaGetErrorString`.
  //! Builds no exception, so it does not query the current device.
  //! @param[in] status the status
  //! @return a string such as "cudaErrorInvalidValue: invalid argument"
  _CCCL_HOST_API static ::std::string name(const cudaError_t status)
  {
    const char* const error_name   = ::cudaGetErrorName(status);
    const char* const error_string = ::cudaGetErrorString(status);
    ::std::string result;
    result.reserve(::std::strlen(error_name) + 2 + ::std::strlen(error_string));
    result.append(error_name).append(": ").append(error_string);
    return result;
  }
};

/**
 * @brief Makes the CUDA driver's `CUresult` a status for `policy << status`; see
 * @ref status_traits.
 */
template <>
struct status_traits<CUresult> : cuda_status_traits_base<CUresult>
{
  //! @brief The status's name and description, from `cuGetErrorName` and `cuGetErrorString`,
  //! with fixed text for a status the driver does not recognize.
  //! @param[in] status the status
  //! @return a string such as "CUDA_ERROR_INVALID_VALUE: invalid argument"
  _CCCL_HOST_API static ::std::string name(const CUresult status)
  {
    const char* error_name = nullptr;
    if (::cuGetErrorName(status, &error_name) != CUDA_SUCCESS || error_name == nullptr)
    {
      error_name = "unrecognized CUresult";
    }
    const char* error_string = nullptr;
    if (::cuGetErrorString(status, &error_string) != CUDA_SUCCESS || error_string == nullptr)
    {
      error_string = "no description available";
    }
    ::std::string result;
    result.reserve(::std::strlen(error_name) + 2 + ::std::strlen(error_string));
    result.append(error_name).append(": ").append(error_string);
    return result;
  }
};

/**
 * @brief Makes the occupancy calculator's `cudaOccError` a status for `policy << status`;
 * see @ref status_traits.
 */
template <>
struct status_traits<cudaOccError> : cuda_status_traits_base<cudaOccError>
{
  //! @brief The status's enumerator name.
  //! @param[in] status the status
  //! @return a string such as "CUDA_OCC_ERROR_INVALID_INPUT"
  // NOLINTNEXTLINE(modernize-use-string-view) all status_traits return std::string
  _CCCL_HOST_API static ::std::string name(const cudaOccError status)
  {
    switch (status)
    {
      case CUDA_OCC_SUCCESS:
        return "CUDA_OCC_SUCCESS";
      case CUDA_OCC_ERROR_INVALID_INPUT:
        return "CUDA_OCC_ERROR_INVALID_INPUT";
      case CUDA_OCC_ERROR_UNKNOWN_DEVICE:
        return "CUDA_OCC_ERROR_UNKNOWN_DEVICE";
    }
    return "unrecognized cudaOccError";
  }
};

#if __has_include(<cublas_v2.h>)
/**
 * @brief Makes cuBLAS's `cublasStatus_t` a status for `policy << status`; see
 * @ref status_traits.
 */
template <>
struct status_traits<cublasStatus_t> : cuda_status_traits_base<cublasStatus_t>
{
  //! @brief The status's name and description, from `cublasGetStatusName` and
  //! `cublasGetStatusString`.
  //! @param[in] status the status
  //! @return a string such as "CUBLAS_STATUS_NOT_INITIALIZED: the library was not initialized"
  _CCCL_HOST_API static ::std::string name(const cublasStatus_t status)
  {
    const char* const status_name   = ::cublasGetStatusName(status);
    const char* const status_string = ::cublasGetStatusString(status);
    ::std::string result;
    result.reserve(::std::strlen(status_name) + 2 + ::std::strlen(status_string));
    result.append(status_name).append(": ").append(status_string);
    return result;
  }
};
#endif // __has_include(<cublas_v2.h>)

#if __has_include(<cusolverDn.h>)
/**
 * @brief Makes cuSOLVER's `cusolverStatus_t` a status for `policy << status`; see
 * @ref status_traits.
 */
template <>
struct status_traits<cusolverStatus_t> : cuda_status_traits_base<cusolverStatus_t>
{
  //! @brief The status's enumerator name, from @ref cusolverGetErrorString.
  //! @param[in] status the status
  //! @return the name
  _CCCL_HOST_API static ::std::string name(const cusolverStatus_t status)
  {
    return ::std::string{cusolverGetErrorString(status)};
  }
};
#endif // __has_include(<cusolverDn.h>)

/**
 * @brief Exception type across CUDA, CUBLAS, and CUSOLVER.
 *
 * @snippet this cuda_exception
 */
class cuda_exception : public ::std::exception
{
public:
  cuda_exception() = delete;
  // TODO (miscco): Why was this not copyable?
  // cuda_exception(const cuda_exception&) = delete;

  /**
   * @brief Constructs an exception object from a status value.
   *
   * If `status` is `0`, the exception is still created with an empty error message. Otherwise, the constructor
   * initializes the error message (later accessible with `what()`): the location and device, then
   * `status_traits<T>::name(status)`.
   *
   * @tparam T status type, can be `cudaError_t`, `CUresult`, `cudaOccError`, `cublasStatus_t`, or `cusolverStatus_t`
   * @param status status value, usually the result of a CUDA API call
   * @param loc location of the call, defaulted
   */
  template <typename T>
  _CCCL_HOST_API
  cuda_exception(const T status, const ::cuda::std::source_location loc = ::cuda::std::source_location::current())
      : stored_status(status)
  {
    // Common early exit test for all cases
    if (status == status_traits<T>::success())
    {
      return;
    }

    int dev = -1;
    static_cast<void>(::cudaGetDevice(&dev));

    // Write the prefix with a literal format string so -Wformat can check it.
    const auto write_prefix = [&](char* buf, ::std::size_t size) {
      return ::std::snprintf(
        buf, size, "%s(%u) [device %d] CUDA error in %s: ", loc.file_name(), loc.line(), dev, loc.function_name());
    };
    // Compute the bytes to be written.
    const int needed = write_prefix(nullptr, 0);
    // Pedantically reserve one extra character for the terminating `\0`.
    msg.resize(needed + 1);
    // This will write `needed` bytes plus a `\0` at the end.
    write_prefix(msg.data(), msg.size());
    // The terminating `\0` is not part of the string's length.
    msg.resize(needed);
    // The name for T only, not a visit over every alternative: that would instantiate every
    // family's name and make each user of this header link against cuBLAS.
    msg.append(status_traits<T>::name(status));
    msg.append(".");
  }

  /**
   * @brief Returns a message describing the error.
   *
   * @return the error message
   */
  _CCCL_HOST_API const char* what() const noexcept override
  {
    return msg.c_str();
  }

  /**
   * @brief Returns the status the exception was built from, so a handler can recover it.
   *
   * `S` must be the type of that status; asking for another of the accepted status types is a
   * programming error, checked with `_CCCL_VERIFY`.
   *
   * @tparam S the status type the exception was built from
   * @return the status
   */
  template <typename S>
  _CCCL_HOST_API S status() const noexcept
  {
    const S* const result = ::cuda::std::get_if<S>(&stored_status);
    _CCCL_VERIFY(result != nullptr,
                 "cuda_exception::status<S>(): S is not the type of the status the exception was built from");
    return *result;
  }

private:
  ::cuda::std::variant<cudaError_t,
                       CUresult,
                       cudaOccError
#if __has_include(<cublas_v2.h>)
                       ,
                       cublasStatus_t
#endif
#if __has_include(<cusolverDn.h>)
                       ,
                       cusolverStatus_t
#endif
                       >
    stored_status;
  ::std::string msg;
};

template <class T>
_CCCL_HOST_API cuda_exception
cuda_status_traits_base<T>::to_exception(const T status, const ::cuda::std::source_location loc)
{
  return cuda_exception(status, loc);
}

#ifdef UNITTESTED_FILE
//! [cuda_exception]
UNITTEST("cuda_exception")
{
  const auto e = cuda_exception(CUDA_SUCCESS);
  EXPECT(e.what()[0] == 0);
#  if __has_include(<cusolverDn.h>)
  auto e1 = cuda_exception(CUSOLVER_STATUS_ZERO_PIVOT);
  EXPECT(strlen(e1.what()) > 0u);
#  endif
};
//! [cuda_exception]
#endif // UNITTESTED_FILE

#ifdef UNITTESTED_FILE
// The error-sink tests in exception_policy.cuh need the specializations above. When that header
// is reached through the include at the top of this one, its tests run before this point and
// skip themselves; they run in exception_policy.cuh's own test, which includes this header.
#  define _CUDAX_STF_CUDA_STATUS_TRAITS_AVAILABLE
#endif // UNITTESTED_FILE

namespace reserved
{
// `void` is the placeholder for "this function has no such parameter": no object has that
// type, so `with_location<void>` is ill-formed and any overload keyed on it is silently
// non-viable rather than a hard error. (A real placeholder type would be nameable, hence
// passable by a caller.)
template <typename, typename = void>
struct first_param_impl
{
  using type _CCCL_NODEBUG = void;
};

template <typename R, typename P, typename... Ps>
struct first_param_impl<R (*)(P, Ps...)>
{
  using type _CCCL_NODEBUG = P;
};

template <typename, typename = void>
struct second_param_impl
{
  using type _CCCL_NODEBUG = void;
};

template <typename R, typename P0, typename P1, typename... Ps>
struct second_param_impl<R (*)(P0, P1, Ps...)>
{
  using type _CCCL_NODEBUG = P1;
};

template <typename...>
struct last_param_impl;

template <typename P>
struct last_param_impl<P>
{
  using type _CCCL_NODEBUG = P;
};

template <typename P, typename... Ps>
struct last_param_impl<P, Ps...> : last_param_impl<Ps...>
{};

template <typename, typename = void>
struct function_last_param_impl
{
  using type _CCCL_NODEBUG = void;
};

template <typename R, typename... Ps>
struct function_last_param_impl<R (*)(Ps...)>
{
  using type _CCCL_NODEBUG = typename last_param_impl<Ps...>::type;
};

// `R (*)()` has no last parameter: the primary template's `void` applies.
template <typename R>
struct function_last_param_impl<R (*)()>
{
  using type _CCCL_NODEBUG = void;
};

// The pointee of a synthesized output parameter: `T*` -> `T`, anything else -> `void`.
template <typename>
struct out_param_impl
{
  using type _CCCL_NODEBUG = void;
};

template <typename T>
struct out_param_impl<T*>
{
  using type _CCCL_NODEBUG = T;
};

/*
`reserved::first_param<fun>` is an alias for the type of `fun`'s first parameter.
*/
template <auto f>
using first_param = typename first_param_impl<decltype(f)>::type;

/*
`reserved::last_param<fun>` is an alias for the type of `fun`'s last parameter.
*/
template <auto f>
using last_param = typename function_last_param_impl<decltype(f)>::type;

/*
`reserved::second_param<fun>` is an alias for the type of `fun`'s second parameter, or
`void` when it has fewer than two.
*/
template <auto f>
using second_param = typename second_param_impl<decltype(f)>::type;

/*
`reserved::out_param<T>` is `T`'s pointee when `T` is a pointer, else `void`. Used to
name the type of a synthesized output argument.
*/
template <typename T>
using out_param = typename out_param_impl<T>::type;

// True when the same user arguments would satisfy BOTH the first-output and the last-output
// synthesis for `fun` (e.g. cudaMemGetInfo(size_t*, size_t*) called with one size_t*). The
// zero-user-argument case is exempt: `fun(&result)` means the same thing either way.
// `Args` are the arguments as the engine will see them, i.e. including the one the front
// took wrapped. Direct invocability is checked FIRST and settles the matter: if `fun(Args...)`
// is a valid call, nothing is synthesized and there is nothing to be ambiguous about. This
// matters because CUDA handle types (cudaStream_t and friends) are themselves pointers, so
// without the direct-form test a call like `cudaFreeAsync(void*, cudaStream_t)` looks like it
// has output pointers at both ends.
template <auto fun, typename... Args>
inline constexpr bool ambiguous_output_forms =
  sizeof...(Args) != 0 && !::cuda::std::is_invocable_v<decltype(fun), Args...>
  && (::cuda::std::is_pointer_v<first_param<fun>> && !::cuda::std::is_const_v<out_param<first_param<fun>>>
      && ::cuda::std::is_invocable_v<decltype(fun), out_param<first_param<fun>>*, Args...>)
  && (::cuda::std::is_pointer_v<last_param<fun>> && !::cuda::std::is_const_v<out_param<last_param<fun>>>
      && ::cuda::std::is_invocable_v<decltype(fun), Args..., out_param<last_param<fun>>*>);

template <typename...>
inline constexpr bool dependent_false = false;
} // namespace reserved

#ifdef UNITTESTED_FILE
UNITTEST("first_last_param")
{
  extern int test1(int);
  static_assert(::cuda::std::is_same_v<reserved::first_param<test1>, int>);
  static_assert(::cuda::std::is_same_v<reserved::last_param<test1>, int>);
  extern int test2(double, int);
  static_assert(::cuda::std::is_same_v<reserved::first_param<test2>, double>);
  static_assert(::cuda::std::is_same_v<reserved::last_param<test2>, int>);
  extern int test3(int&&);
  static_assert(::cuda::std::is_same_v<reserved::first_param<test3>, int&&>);
  static_assert(::cuda::std::is_same_v<reserved::last_param<test3>, int&&>);
};
#endif // UNITTESTED_FILE

/**
 * @brief Enforces successful call of CUDA API functions.
 *
 * If `status` is `0`, the function has no effect. Otherwise, the function prints pertinent error information to
 * `stderr` and aborts the program.
 *
 * @tparam T status type, can be `cudaError_t`, `cublasStatus_t`, or `cusolverStatus_t`
 * @param status status value, usually the result of a CUDA API call
 * @param loc location of the call, defaulted
 *
 * @snippet this cuda_safe_call
 */
template <typename T>
_CCCL_HOST_API void
cuda_safe_call(const T status, const ::cuda::std::source_location loc = ::cuda::std::source_location::current())
{
  // Common early exit test for all cases
  if (status == 0)
  {
    return;
  }
  fprintf(stderr, "%s\n", cuda_exception(status, loc).what());
  abort();
}

#ifdef UNITTESTED_FILE
UNITTEST("cuda_safe_call")
{
  //! [cuda_safe_call]
  ::cuda::experimental::stf::cuda_safe_call(CUDA_SUCCESS); // no effect
  int dev;
  ::cuda::experimental::stf::cuda_safe_call(::cudaGetDevice(&dev)); // continue execution if the call is successful
  // NOLINTNEXTLINE(readability-simplify-boolean-expr)
  if (false)
  {
    ::cuda::experimental::stf::cuda_safe_call(CUDA_ERROR_INVALID_VALUE); // would abort application if called
  }
  //! [cuda_safe_call]
};
#endif // UNITTESTED_FILE

/**
 * @brief Throws a `cuda_exception` if the given `status` is an error code
 *
 * @tparam Status CUDA error code type, such as `cudaError_t`, `cublasStatus_t`, or `cusolverStatus_t`
 * @param status CUDA error code value, usually the result of a CUDA API call
 * @param loc location of the call, defaulted
 *
 * The typical usage is to place a CUDA function call inside `cuda_try`, i.e. `cuda_try(cudaFunc(args))` (the
 * same way `cuda_safe_call` would be called). For example, `cuda_try(cudaCreateStream(&stream))` is equivalent to
 * `cudaCreateStream(&stream)`, with the note that the former call throws an exception in case of error.
 *
 * For the status types that specialize @ref status_traits, `cuda_try(status)` is equivalent to
 * `sump::unwind << status`.
 *
 * @snippet this cuda_try1
 */
template <typename Status>
_CCCL_HOST_API void
cuda_try(Status status, const ::cuda::std::source_location loc = ::cuda::std::source_location::current())
{
  if (status)
  {
    // _CCCL_THROW itself terminates (with a report) when exceptions are disabled.
    _CCCL_THROW(cuda_exception, status, loc);
  }
}

#ifdef UNITTESTED_FILE
UNITTEST("cuda_try1")
{
  //! [cuda_try1]
  ::cuda::experimental::stf::cuda_try(CUDA_SUCCESS); // no effect, returns CUDA_SUCCESS
  int dev;
  ::cuda::experimental::stf::cuda_try(::cudaGetDevice(&dev)); // equivalent to the line above
  try
  {
    ::cuda::experimental::stf::cuda_try(CUDA_ERROR_INVALID_VALUE); // would abort application if called
  }
  catch (...)
  {
    // This point will be reached
    return;
  }
  EXPECT(false, "Should not get here.");
  //! [cuda_try1]
};
#endif // UNITTESTED_FILE

/**
 * @brief Calls a CUDA function with optional output-parameter inference and throws a `cuda_exception` on failure.
 *
 * @tparam fun The CUDA function to invoke. Must not be an overloaded name (templated overloads in
 *             `cuda_runtime.h` such as `cudaMalloc`/`cudaMallocHost`/`cudaMallocAsync` therefore do not work).
 *
 * The arguments are forwarded to @p fun. The return type is `void` when @p fun has no synthesized output
 * parameter (see below), and otherwise the value of the synthesized output parameter.
 *
 * @note This documents an overload set: calls with arguments take their first argument wrapped so that the
 *       caller's `source_location` is captured at the point of conversion, and a separate overload serves
 *       calls with no arguments. All spellings behave identically; the call syntax is `cuda_try<fun>(args...)`.
 *
 * Calls @p fun and translates a non-zero CUDA status into a thrown `cuda_exception`. Three call shapes are
 * supported, selected at compile time in the following order:
 *
 *  1. **Direct form.** If `fun(ps...)` is invocable, the call is made directly and the status is checked. The
 *     return type is `void`.
 *
 *  2. **First-parameter output form.** Otherwise, if @p fun's first parameter is a non-`const` pointer (an output
 *     pointer by CUDA convention) and `fun(&result, ps...)` is invocable, a temporary `result` of the pointee type
 *     is value-initialized, the call is made, and `result` is returned. This matches CUDA APIs like
 *     `cudaStreamCreate(cudaStream_t*)`, `cudaGraphAddEmptyNode(cudaGraphNode_t*, ...)`, and
 *     `cudaDeviceCanAccessPeer(int*, ...)`.
 *
 *  3. **Last-parameter output form.** Otherwise, if @p fun's last parameter is a non-`const` pointer and
 *     `fun(ps..., &result)` is invocable, the temporary is appended instead and returned. This matches CUDA APIs
 *     like `cuStreamGetId(CUstream, unsigned long long*)` and `cuCtxGetId(CUcontext, unsigned long long*)`.
 *
 * If none of the three forms apply, compilation fails with a `static_assert` that says no valid invocation form
 * exists for the given function and arguments.
 *
 * **Ambiguity rejection.** When @p fun has non-`const` pointer parameters in both the first and last positions,
 * the same user arguments can satisfy both the first- and last-parameter output forms with different effects
 * (for example, `cudaMemGetInfo(size_t* free, size_t* total)` called with one user-supplied `size_t*`). In that
 * case a `static_assert` rejects the call with the message:
 *
 *     "Ambiguous cuda_try: both first- and last-output forms apply; call the function explicitly to disambiguate."
 *
 * The single zero-argument case (`cuda_try<fun>()`) is exempt because the synthesized call `fun(&result)` is
 * identical for both interpretations.
 *
 * @par Examples
 * @code
 * auto dev = cuda_try<cudaGetDevice>();                          // first-parameter output form
 * auto id  = cuda_try<cuStreamGetId>(some_cu_stream);            // last-parameter output form
 * cuda_try<cudaSetDevice>(0);                                    // direct form, returns void
 * cuda_try(cudaSetDevice(0));                                    // equivalent runtime-status overload
 * @endcode
 *
 * @par Limitations
 *  - Overloaded functions are not supported. CUDA's templated wrappers in `cuda_runtime.h` (e.g. `cudaMalloc`,
 *    `cudaMallocHost`, `cudaMallocManaged`, `cudaMallocAsync`, `cudaHostAlloc`) are overloads and must be invoked
 *    using the runtime-status overload, e.g. `cuda_try(cudaMalloc(&p, n))`.
 *  - The synthesized output parameter must be a non-`const` pointer; in/out parameters expressed as
 *    pointer-to-existing-storage are not synthesized and must be passed explicitly.
 *  - In ambiguous cases (see above) the call must be written explicitly via the runtime-status overload.
 *
 * @snippet this cuda_try2
 */
#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
namespace reserved
{
// Shared engine for the introspected call forms of `cuda_try<fun>` and `cuda_safe_call<fun>`:
// selects among the direct / first-output / last-output shapes at compile time and hands the
// raw status to `check` (a stateless callable: throw for cuda_try, report-and-abort for
// cuda_safe_call). `loc` is the user's call site, captured by the public fronts (see below).
template <auto fun, typename Check, typename... Ps>
_CCCL_HOST_API auto checked_api_call(Check check, const ::cuda::std::source_location loc, Ps&&... ps)
{
  constexpr bool direct_form = ::cuda::std::is_invocable_v<decltype(fun), Ps...>;

  constexpr bool first_output_form =
    ::cuda::std::is_pointer_v<reserved::first_param<fun>>
    && !::cuda::std::is_const_v<reserved::out_param<reserved::first_param<fun>>>
    && ::cuda::std::is_invocable_v<decltype(fun), reserved::out_param<reserved::first_param<fun>>*, Ps...>;

  constexpr bool last_output_form =
    ::cuda::std::is_pointer_v<reserved::last_param<fun>>
    && !::cuda::std::is_const_v<reserved::out_param<reserved::last_param<fun>>>
    && ::cuda::std::is_invocable_v<decltype(fun), Ps..., reserved::out_param<reserved::last_param<fun>>*>;

  // When no user args are supplied, the first- and last-output forms produce the same call
  // `fun(&result)`, so they are not ambiguous. Otherwise, both matching is a real ambiguity.
  static_assert(!(first_output_form && last_output_form) || sizeof...(Ps) == 0,
                "Ambiguous cuda_try/cuda_safe_call: both first- and last-output forms apply; "
                "call the function explicitly to disambiguate.");

  if constexpr (direct_form)
  {
    check(fun(::cuda::std::forward<Ps>(ps)...), loc);
  }
  else if constexpr (first_output_form)
  {
    reserved::out_param<reserved::first_param<fun>> result{};
    check(fun(&result, ::cuda::std::forward<Ps>(ps)...), loc);
    return result;
  }
  else if constexpr (last_output_form)
  {
    reserved::out_param<reserved::last_param<fun>> result{};
    check(fun(::cuda::std::forward<Ps>(ps)..., &result), loc);
    return result;
  }
  else
  {
    static_assert(reserved::dependent_false<Ps...>,
                  "No valid cuda_try/cuda_safe_call invocation form for this function.");
  }
}
} // namespace reserved
#endif // !_CCCL_DOXYGEN_INVOKED

#if !(_CCCL_CUDA_COMPILER(NVCC) && _CCCL_CTK_BELOW(12, 1))

// The public fronts capture the USER's call site. A single variadic front cannot: a parameter
// pack followed by a defaulted source_location is a non-deduced context. Instead the first
// user argument (when there is one) is taken as `with_location<T>` where T is COMPUTED from
// `fun`'s signature rather than deduced, so the raw argument converts and the conversion
// captures the location. Two argument-taking overloads are needed because the first user
// argument aligns with `fun`'s first parameter for the direct and last-output forms, but with
// its second parameter for the first-output form (where parameter one is the synthesized
// output pointer). `forward<declared type>` preserves the parameter's value category, so
// reference parameters pass through unchanged. Call syntax is unchanged.
template <auto fun>
_CCCL_HOST_API auto cuda_try(const ::cuda::std::source_location loc = ::cuda::std::source_location::current())
{
  return ::cuda::experimental::stf::reserved::checked_api_call<fun>(
    [](auto status, auto l) {
      ::cuda::experimental::stf::cuda_try(status, l);
    },
    loc);
}

_CCCL_TEMPLATE(auto fun, typename... Ps)
_CCCL_REQUIRES((!::cuda::std::is_void_v<reserved::first_param<fun>>) _CCCL_AND(
  !reserved::ambiguous_output_forms<fun, reserved::first_param<fun>, Ps...>)
                 _CCCL_AND(::cuda::std::is_invocable_v<decltype(fun), reserved::first_param<fun>, Ps...>
                           || ::cuda::std::is_invocable_v<decltype(fun),
                                                          reserved::first_param<fun>,
                                                          Ps...,
                                                          reserved::out_param<reserved::last_param<fun>>*>))
_CCCL_HOST_API auto cuda_try(with_location<reserved::first_param<fun>> p0, Ps&&... rest)
{
  return ::cuda::experimental::stf::reserved::checked_api_call<fun>(
    [](auto status, auto l) {
      ::cuda::experimental::stf::cuda_try(status, l);
    },
    p0.loc,
    ::cuda::std::forward<reserved::first_param<fun>>(p0.payload),
    ::cuda::std::forward<Ps>(rest)...);
}

_CCCL_TEMPLATE(auto fun, typename... Ps)
_CCCL_REQUIRES(
  (!::cuda::std::is_void_v<reserved::second_param<fun>>)
    _CCCL_AND(!reserved::ambiguous_output_forms<fun, reserved::second_param<fun>, Ps...>)
  // The same guards the shared engine applies to first_output_form: the synthesized parameter
  // must be a real, writable output pointer. Without the non-const test, `f(const int*, int)`
  // would synthesize a `const int` and return its never-written default value.
  _CCCL_AND(::cuda::std::is_pointer_v<reserved::first_param<fun>>) _CCCL_AND(
    !::cuda::std::is_void_v<reserved::out_param<reserved::first_param<fun>>>)
    _CCCL_AND(!::cuda::std::is_const_v<reserved::out_param<reserved::first_param<fun>>>) _CCCL_AND ::cuda::std::
      is_invocable_v<decltype(fun), reserved::out_param<reserved::first_param<fun>>*, reserved::second_param<fun>, Ps...>)
_CCCL_HOST_API auto cuda_try(with_location<reserved::second_param<fun>> p0, Ps&&... rest)
{
  reserved::out_param<reserved::first_param<fun>> result{};
  ::cuda::experimental::stf::cuda_try(
    fun(&result, ::cuda::std::forward<reserved::second_param<fun>>(p0.payload), ::cuda::std::forward<Ps>(rest)...),
    p0.loc);
  return result;
}

// Ambiguity rejection: when both output-synthesis forms fit the same user arguments, no front
// is viable and this deleted overload is selected, so the diagnostic names the problem instead
// of reporting an overload race.
_CCCL_TEMPLATE(auto fun, typename... Ps)
_CCCL_REQUIRES(reserved::ambiguous_output_forms<fun, Ps...>)
_CCCL_HOST_API void cuda_try(Ps&&...)
{
  static_assert(reserved::dependent_false<Ps...>,
                "Ambiguous cuda_try: both first- and last-output forms apply; "
                "call the function explicitly to disambiguate.");
}

/**
 * @brief As @ref cuda_try with the same three call shapes and the same limitations, but a
 * failing status reports and aborts instead of throwing (the `cuda_safe_call` reaction).
 *
 * The two spellings are deliberately parallel so migrating a call site between the aborting
 * and throwing regimes is a one-token change: `cuda_safe_call<f>(a)` <-> `cuda_try<f>(a)`.
 *
 * @snippet this cuda_safe_call2
 */
template <auto fun>
_CCCL_HOST_API auto cuda_safe_call(const ::cuda::std::source_location loc = ::cuda::std::source_location::current())
{
  return ::cuda::experimental::stf::reserved::checked_api_call<fun>(
    [](auto status, auto l) {
      ::cuda::experimental::stf::cuda_safe_call(status, l);
    },
    loc);
}

_CCCL_TEMPLATE(auto fun, typename... Ps)
_CCCL_REQUIRES((!::cuda::std::is_void_v<reserved::first_param<fun>>) _CCCL_AND(
  !reserved::ambiguous_output_forms<fun, reserved::first_param<fun>, Ps...>)
                 _CCCL_AND(::cuda::std::is_invocable_v<decltype(fun), reserved::first_param<fun>, Ps...>
                           || ::cuda::std::is_invocable_v<decltype(fun),
                                                          reserved::first_param<fun>,
                                                          Ps...,
                                                          reserved::out_param<reserved::last_param<fun>>*>))
_CCCL_HOST_API auto cuda_safe_call(with_location<reserved::first_param<fun>> p0, Ps&&... rest)
{
  return ::cuda::experimental::stf::reserved::checked_api_call<fun>(
    [](auto status, auto l) {
      ::cuda::experimental::stf::cuda_safe_call(status, l);
    },
    p0.loc,
    ::cuda::std::forward<reserved::first_param<fun>>(p0.payload),
    ::cuda::std::forward<Ps>(rest)...);
}

_CCCL_TEMPLATE(auto fun, typename... Ps)
_CCCL_REQUIRES(
  (!::cuda::std::is_void_v<reserved::second_param<fun>>)
    _CCCL_AND(!reserved::ambiguous_output_forms<fun, reserved::second_param<fun>, Ps...>)
  // The same guards the shared engine applies to first_output_form: the synthesized parameter
  // must be a real, writable output pointer. Without the non-const test, `f(const int*, int)`
  // would synthesize a `const int` and return its never-written default value.
  _CCCL_AND(::cuda::std::is_pointer_v<reserved::first_param<fun>>) _CCCL_AND(
    !::cuda::std::is_void_v<reserved::out_param<reserved::first_param<fun>>>)
    _CCCL_AND(!::cuda::std::is_const_v<reserved::out_param<reserved::first_param<fun>>>) _CCCL_AND ::cuda::std::
      is_invocable_v<decltype(fun), reserved::out_param<reserved::first_param<fun>>*, reserved::second_param<fun>, Ps...>)
_CCCL_HOST_API auto cuda_safe_call(with_location<reserved::second_param<fun>> p0, Ps&&... rest)
{
  reserved::out_param<reserved::first_param<fun>> result{};
  ::cuda::experimental::stf::cuda_safe_call(
    fun(&result, ::cuda::std::forward<reserved::second_param<fun>>(p0.payload), ::cuda::std::forward<Ps>(rest)...),
    p0.loc);
  return result;
}

// Ambiguity rejection: when both output-synthesis forms fit the same user arguments, no front
// is viable and this deleted overload is selected, so the diagnostic names the problem instead
// of reporting an overload race.
_CCCL_TEMPLATE(auto fun, typename... Ps)
_CCCL_REQUIRES(reserved::ambiguous_output_forms<fun, Ps...>)
_CCCL_HOST_API void cuda_safe_call(Ps&&...)
{
  static_assert(reserved::dependent_false<Ps...>,
                "Ambiguous cuda_safe_call: both first- and last-output forms apply; "
                "call the function explicitly to disambiguate.");
}

#else // ^^^ everything except nvcc 12.0 ^^^ / vvv nvcc 12.0 vvv

// CTK 12.0 fallback: that toolkit's front end hits an internal codegen error on the
// location-capturing fronts once the full STF header set is in the translation unit (every
// isolated reproduction compiles; the failure needs the whole stack). On 12.0 only, use the
// plain variadic fronts: identical call syntax and semantics, but a failing call reports this
// header's line instead of the caller's. Drop this branch when 12.0 support ends.
template <auto fun, typename... Ps>
auto cuda_try(Ps&&... ps)
{
  return reserved::checked_api_call<fun>(
    [](auto status, auto l) {
      cuda_try(status, l);
    },
    ::cuda::std::source_location::current(),
    ::cuda::std::forward<Ps>(ps)...);
}

template <auto fun, typename... Ps>
auto cuda_safe_call(Ps&&... ps)
{
  return reserved::checked_api_call<fun>(
    [](auto status, auto l) {
      cuda_safe_call(status, l);
    },
    ::cuda::std::source_location::current(),
    ::cuda::std::forward<Ps>(ps)...);
}

#endif // !(_CCCL_CUDA_COMPILER(NVCC) && _CCCL_CTK_BELOW(12, 1))

#ifdef UNITTESTED_FILE
_CCCL_HOST_API inline cudaError_t test_first_output_param(int* out)
{
  *out = 1;
  return cudaSuccess;
}

_CCCL_HOST_API inline cudaError_t test_last_output_param(double in, int* out)
{
  *out = static_cast<int>(in);
  return cudaSuccess;
}

UNITTEST("cuda_try2")
{
  //! [cuda_try2]
  int dev = ::cuda::experimental::stf::cuda_try<cudaGetDevice>(); // continue execution if the call is successful
  ::cuda::experimental::stf::cuda_try(::cudaGetDevice(&dev)); // equivalent to the line above
  EXPECT(::cuda::experimental::stf::cuda_try<test_first_output_param>() == 1);
  EXPECT(::cuda::experimental::stf::cuda_try<test_last_output_param>(2.0) == 2);
  //! [cuda_try2]
};

#  if !(_CCCL_CUDA_COMPILER(NVCC) && _CCCL_CTK_BELOW(12, 1))
_CCCL_HOST_API inline cudaError_t test_failing_direct(int)
{
  return cudaErrorInvalidValue;
}

_CCCL_HOST_API inline cudaError_t test_lvalue_ref_param(int& x)
{
  x = 5;
  return cudaSuccess;
}

UNITTEST("cuda_try location capture")
{
  // The introspected forms report the CALLER's location, not this header's.
  const auto expected_line = ::cuda::std::source_location::current().line() + 3;
  try
  {
    ::cuda::experimental::stf::cuda_try<test_failing_direct>(0);
    EXPECT(false, "should have thrown");
  }
  catch (const cuda_exception& e)
  {
    // The call site is in this same header (the test lives here), so the file name cannot
    // discriminate; the LINE can, and that is the whole claim: the report points at the
    // cuda_try call below, not at the implementation lines above.
    const ::std::string msg = e.what();
    EXPECT(msg.find("(" + ::std::to_string(expected_line) + ")") != ::std::string::npos,
           "the report does not point at the caller's line");
  }

  // Reference parameters keep their value category through the wrapper.
  // NOLINTNEXTLINE(misc-const-correctness) -- mutated through the int& parameter the test propagates
  int v = 0;
  ::cuda::experimental::stf::cuda_try<test_lvalue_ref_param>(v);
  EXPECT(v == 5);
};
#  endif // !(_CCCL_CUDA_COMPILER(NVCC) && _CCCL_CTK_BELOW(12, 1))

UNITTEST("cuda_safe_call2")
{
  //! [cuda_safe_call2]
  int dev = ::cuda::experimental::stf::cuda_safe_call<cudaGetDevice>(); // aborting sibling of cuda_try<cudaGetDevice>()
  ::cuda::experimental::stf::cuda_safe_call(::cudaGetDevice(&dev)); // equivalent to the line above
  EXPECT(::cuda::experimental::stf::cuda_safe_call<test_first_output_param>() == 1);
  EXPECT(::cuda::experimental::stf::cuda_safe_call<test_last_output_param>(2.0) == 2);
  //! [cuda_safe_call2]
};
#endif // UNITTESTED_FILE

// Unused, keep for later
#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
#  define OVERLOADS_UNUSED(f)           \
    ba7b8453f262e429575e23dcb2192b33(   \
      a2bce6d11e8033f5c8d9c9442849656c, \
      f(::cuda::std::forward<decltype(a2bce6d11e8033f5c8d9c9442849656c)>(a2bce6d11e8033f5c8d9c9442849656c)...))
// Unused, keep for later
// NOLINTNEXTLINE(readability-identifier-naming) -- deliberately unpronounceable, see the note above
#  define ba7b8453f262e429575e23dcb2192b33(a, fun_of_a)                   \
    [&](auto&&... a) noexcept(noexcept(fun_of_a)) -> decltype(fun_of_a) { \
      return fun_of_a;                                                    \
    }

// Unused, keep for later
#  define CUDATRY_UNUSED(fun)         \
    a838e9c10e0ded64dff84e7b679d2342( \
      (fun), a2bce6d11e8033f5c8d9c9442849656c, cca0b395150985cb1c6ab3f8032edafa, fef8664203d67fe27b0434c87ce346fb)
// Unused, keep for later
// NOLINTNEXTLINE(readability-identifier-naming) -- deliberately unpronounceable, see the note above
#  define a838e9c10e0ded64dff84e7b679d2342(f, a, status, result)                         \
    [&](auto&&... a) {                                                                   \
      if constexpr (::cuda::std::is_invocable_v<decltype(OVERLOADS(f)), decltype(a)...>) \
      {                                                                                  \
        ::cuda::experimental::stf::cuda_try(f(::cuda::std::forward<decltype(a)>(a)...)); \
      }                                                                                  \
      else                                                                               \
      {                                                                                  \
        ::cuda::std::remove_pointer_t<reserved::first_param<f>> result;                  \
        if (auto status = f(&result, ::cuda::std::forward<decltype(a)>(a)...))           \
        {                                                                                \
          _CCCL_THROW(::cuda::experimental::stf::cuda_exception, status);                \
        }                                                                                \
        return result;                                                                   \
      }                                                                                  \
    } CUDATRY_ACCEPTS_ONLY_FUNCTION_NAMES
// Unused, keep for later
#  define CUDATRY_ACCEPTS_ONLY_FUNCTION_NAMES_UNUSED(...) (__VA_ARGS__)
#endif // !_CCCL_DOXYGEN_INVOKED
} // namespace cuda::experimental::stf
