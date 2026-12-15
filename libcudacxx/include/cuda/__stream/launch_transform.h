//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA__STREAM_LAUNCH_TRANSFORM_H
#define _CUDA__STREAM_LAUNCH_TRANSFORM_H

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK()

#  include <cuda/__stream/stream_ref.h>
#  include <cuda/__type_traits/is_instantiable_with.h>
#  include <cuda/std/__concepts/convertible_to.h>
#  include <cuda/std/__host_stdlib/new> // IWYU pragma: keep
#  include <cuda/std/__tuple_dir/ignore.h>
#  include <cuda/std/__type_traits/is_callable.h>
#  include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#  include <cuda/std/__type_traits/is_reference.h>
#  include <cuda/std/__utility/declval.h>
#  include <cuda/std/__utility/forward.h>
#  include <cuda/std/__utility/move.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA
namespace __detail
{
// This function turns rvalues into prvalues and leaves lvalues as is.
template <typename _Tp>
_CCCL_API constexpr auto __ixnay_xvalue(_Tp&& __value) noexcept(::cuda::std::is_nothrow_move_constructible_v<_Tp>)
  -> _Tp
{
  return ::cuda::std::forward<_Tp>(__value);
}
} // namespace __detail

template <typename _Tp>
using __remove_rvalue_reference_t _CCCL_NODEBUG =
  decltype(::cuda::__detail::__ixnay_xvalue(::cuda::std::declval<_Tp>()) // NOLINT(modernize-type-traits)
  );

namespace __tfx
{
// Launch transform:
//
// The launch transform is a mechanism to transform arguments passed to the
// algorithms prior to actually enqueueing work on a stream. This is useful for
// example, to automatically convert contiguous ranges into spans. It is also
// useful for executing per-argument actions before and after the kernel launch.
// A host_vector might want a pre-launch action to copy data from host to device
// and a post-launch action to copy data back from device to host.
//
// The expression `launch_transform(stream, arg)` is expression-equivalent to
// the first of the following expressions that is valid:
//
// 1. `transform_launch_argument(stream, arg).transformed_argument()`
// 2. `transform_launch_argument(stream, arg)`
// 3. `arg.transformed_argument()`
// 4. `arg`
_CCCL_HOST_API void transform_launch_argument();

struct _CCCL_TYPE_VISIBILITY_DEFAULT __launch_transform_t
{
  // Types that want to customize `launch_transform` should define overloads of
  // transform_launch_argument that are find-able by ADL.
  template <typename _Arg>
  using __transform_result_t _CCCL_NODEBUG =
    __remove_rvalue_reference_t<decltype(transform_launch_argument( // NOLINT(cccl-avoid-adl)
      ::cuda::stream_ref{::cudaStream_t{}},
      ::cuda::std::declval<_Arg>()))>;

  template <typename _Arg>
  using __transformed_argument_t _CCCL_NODEBUG =
    __remove_rvalue_reference_t<decltype(::cuda::std::declval<_Arg>().transformed_argument())>;

  template <class _Tp>
  struct __action_storage
  {
    alignas(_Tp) unsigned char __data_[sizeof(_Tp)];
    _Tp* __action_;

    _CCCL_HOST_API __action_storage() noexcept
        : __action_(nullptr)
    {}

    __action_storage(const __action_storage&)            = delete;
    __action_storage& operator=(const __action_storage&) = delete;

    _CCCL_HOST_API ~__action_storage() noexcept
    {
      if (__action_)
      {
        __action_->~_Tp();
      }
    }
  };

  // Bind a temporary to a reference parameter so the action is destroyed at the end of the
  // caller's full-expression, after the kernel launch ([class.temporary]/6.9). A by-value
  // parameter can be destroyed when the callee returns ([expr.call]/7), as on MSVC.
  _CCCL_TEMPLATE(typename _Stream, typename _Arg)
  _CCCL_REQUIRES(::cuda::std::convertible_to<_Stream, ::cuda::stream_ref> _CCCL_AND(
    !::cuda::std::is_reference_v<__transform_result_t<_Arg>>))
  [[nodiscard]] _CCCL_HOST_API auto
  operator()(_Stream&& __stream, _Arg&& __arg, __action_storage<__transform_result_t<_Arg>>&& __storage = {}) const
    -> decltype(auto)
  {
    // Construct the ADL result directly in the caller's storage, even if it is immovable.
    using _Result = __transform_result_t<_Arg>;
    _CCCL_ASSERT(!__storage.__action_, "launch transform storage already engaged");
    __storage.__action_ = ::new (static_cast<void*>(__storage.__data_))
      _Result(transform_launch_argument(__stream, ::cuda::std::forward<_Arg>(__arg))); // NOLINT(cccl-avoid-adl)
    if constexpr (__is_instantiable_with<__transformed_argument_t, _Result>)
    {
      return ::cuda::std::move(*__storage.__action_).transformed_argument();
    }
    else
    {
      return ::cuda::std::move(*__storage.__action_);
    }
  }

  // A reference returned by transform_launch_argument does not require storage.
  _CCCL_TEMPLATE(typename _Stream, typename _Arg)
  _CCCL_REQUIRES(::cuda::std::convertible_to<_Stream, ::cuda::stream_ref>
                   _CCCL_AND ::cuda::std::is_reference_v<__transform_result_t<_Arg>>)
  [[nodiscard]] _CCCL_HOST_API auto operator()(_Stream&& __stream, _Arg&& __arg) const -> decltype(auto)
  {
    // Calls to transform_launch_argument are intentionally unqualified so as to use ADL.
    if constexpr (__is_instantiable_with<__transformed_argument_t, __transform_result_t<_Arg>>)
    {
      // NOLINTNEXTLINE(cccl-avoid-adl)
      return transform_launch_argument(__stream, ::cuda::std::forward<_Arg>(__arg)).transformed_argument();
    }
    else
    {
      return transform_launch_argument(__stream, ::cuda::std::forward<_Arg>(__arg)); // NOLINT(cccl-avoid-adl)
    }
  }

  template <typename _Arg>
  [[nodiscard]] _CCCL_HOST_API auto operator()(::cuda::std::__ignore_t, _Arg&& __arg) const -> decltype(auto)
  {
    if constexpr (__is_instantiable_with<__transformed_argument_t, _Arg>)
    {
      return ::cuda::std::forward<_Arg>(__arg).transformed_argument();
    }
    else
    {
      return static_cast<_Arg>(::cuda::std::forward<_Arg>(__arg));
    }
  }
};
} // namespace __tfx

_CCCL_GLOBAL_CONSTANT auto launch_transform = __tfx::__launch_transform_t{};

#  ifndef _CCCL_DOXYGEN_INVOKED // Doxygen chokes here
template <typename _Arg>
using transformed_device_argument_t _CCCL_NODEBUG =
  __remove_rvalue_reference_t<::cuda::std::__call_result_t<__tfx::__launch_transform_t, ::cuda::stream_ref, _Arg>>;
#  endif // ^^^ _CCCL_DOXYGEN_INVOKED ^^^
_CCCL_END_NAMESPACE_CUDA

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK()

#endif // _CUDA__STREAM_LAUNCH_TRANSFORM_H
