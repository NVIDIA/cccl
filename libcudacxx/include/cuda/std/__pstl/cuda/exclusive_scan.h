//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___PSTL_CUDA_EXCLUSIVE_SCAN_H
#define _CUDA_STD___PSTL_CUDA_EXCLUSIVE_SCAN_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_BACKEND_CUDA()

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_CLANG("-Wshadow")
_CCCL_DIAG_SUPPRESS_CLANG("-Wunused-local-typedef")
_CCCL_DIAG_SUPPRESS_CLANG("-Wignored-attributes")
_CCCL_DIAG_SUPPRESS_GCC("-Wattributes")
_CCCL_DIAG_SUPPRESS_NVHPC(attribute_requires_external_linkage)

#  include <cub/device/device_scan.cuh>
#  include <cub/util_namespace.cuh>

_CCCL_DIAG_POP

#  include <cuda/__functional/call_or.h>
#  include <cuda/__runtime/api_wrapper.h>
#  include <cuda/__stream/get_stream.h>
#  include <cuda/__stream/stream_ref.h>
#  include <cuda/std/__exception/cuda_error.h>
#  include <cuda/std/__exception/exception_macros.h>
#  include <cuda/std/__fwd/execution_policy.h>
#  include <cuda/std/__iterator/distance.h>
#  include <cuda/std/__iterator/incrementable_traits.h>
#  include <cuda/std/__iterator/iterator_traits.h>
#  include <cuda/std/__limits/numeric_limits.h>
#  include <cuda/std/__numeric/exclusive_scan.h>
#  include <cuda/std/__pstl/cuda/ensure_current_context.h>
#  include <cuda/std/__pstl/dispatch.h>
#  include <cuda/std/__type_traits/always_false.h>
#  include <cuda/std/__utility/move.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_EXECUTION

_CCCL_BEGIN_NAMESPACE_ARCH_DEPENDENT

template <class _Count, class _Launch>
_CCCL_HOST_API constexpr void __pstl_dispatch_exclusive_scan_offset(_Count __count, _Launch&& __launch)
{
  // CUB selects architecture-specific scan policies based on the offset type.
  // Prefer a 32-bit offset when the item count is representable.
  if constexpr (sizeof(_Count) > sizeof(::cuda::std::uint32_t))
  {
    if constexpr (::cuda::std::numeric_limits<_Count>::is_signed)
    {
      if (__count < 0)
      {
        __launch(__count);
        return;
      }
    }

    if (__count <= (::cuda::std::numeric_limits<::cuda::std::uint32_t>::max)())
    {
      __launch(static_cast<::cuda::std::uint32_t>(__count));
    }
    else
    {
      __launch(__count);
    }
  }
  else
  {
    __launch(__count);
  }
}

template <>
struct __pstl_dispatch<__pstl_algorithm::__exclusive_scan, __execution_backend::__cuda>
{
  template <class _Policy, class _InputIterator, class _OutputIterator, class _Tp, class _BinaryOp>
  [[nodiscard]] _CCCL_HOST_API static _OutputIterator __par_impl(
    const _Policy& __policy,
    _InputIterator __first,
    iter_difference_t<_InputIterator> __count,
    _OutputIterator __result,
    _BinaryOp __binary_op,
    _Tp __init)
  {
    const auto __stream = ::cuda::__call_or(::cuda::get_stream, ::cuda::stream_ref{cudaStream_t{}}, __policy);
    const auto __ctx    = ::cuda::std::execution::__pstl_ensure_current_ctx_for(__policy);

    const auto __launch = [&](auto __num_items) {
      _CCCL_TRY_RUNTIME_API(
        CUB_NS_QUALIFIER::DeviceScan::ExclusiveScan,
        "__pstl_cuda_exclusive_scan: kernel launch of cub::DeviceScan::ExclusiveScan failed",
        ::cuda::std::move(__first),
        __result,
        ::cuda::std::move(__binary_op),
        __init,
        __num_items,
        __policy);
    };

    ::cuda::std::execution::__pstl_dispatch_exclusive_scan_offset(__count, __launch);

    __stream.sync();

    return __result + iter_difference_t<_OutputIterator>(__count);
  }

  template <class _Policy, class _InputIterator, class _OutputIterator, class _Tp, class _BinaryOp>
  [[nodiscard]] _CCCL_HOST_API _OutputIterator _CCCL_STATIC_CALL_OPERATOR(
    const _Policy& __policy,
    _InputIterator __first,
    _InputIterator __last,
    _OutputIterator __result,
    _Tp __init,
    _BinaryOp __binary_op)
  {
    if constexpr (::cuda::std::__has_random_access_traversal<_InputIterator>
                  && ::cuda::std::__has_random_access_traversal<_OutputIterator>)
    {
      _CCCL_TRY
      {
        const auto __count = ::cuda::std::distance(__first, __last);
        return __par_impl(
          __policy,
          ::cuda::std::move(__first),
          __count,
          ::cuda::std::move(__result),
          ::cuda::std::move(__binary_op),
          __init);
      }
      _CCCL_CATCH (const ::cuda::cuda_error& __err)
      {
        if (__err.status() == cudaErrorMemoryAllocation)
        {
          _CCCL_THROW(::std::bad_alloc);
        }
        else
        {
          _CCCL_RETHROW;
        }
      }
      _CCCL_CATCH_FALLTHROUGH
    }
    else
    {
      static_assert(__always_false_v<_Policy>,
                    "__pstl_dispatch: CUDA backend of cuda::std::exclusive_scan requires at least random access "
                    "iterators");
      return ::cuda::std::exclusive_scan(
        ::cuda::std::move(__first),
        ::cuda::std::move(__last),
        ::cuda::std::move(__result),
        ::cuda::std::move(__binary_op),
        __init);
    }
  }
};

_CCCL_END_NAMESPACE_ARCH_DEPENDENT

_CCCL_END_NAMESPACE_CUDA_STD_EXECUTION

#  include <cuda/std/__cccl/epilogue.h>

#endif /// _CCCL_HAS_BACKEND_CUDA()

#endif // _CUDA_STD___PSTL_CUDA_EXCLUSIVE_SCAN_H
