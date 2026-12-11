//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___GROUP_INVOKE_ONE_H
#define _CUDA___COOP___GROUP_INVOKE_ONE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#  include <cuda/__coop/__group/concepts.h>
#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/__coop/__group/queries.h>
#  include <cuda/__ptx/instructions/elect_sync.h>
#  include <cuda/hierarchy>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__functional/invoke.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/is_reference.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/is_void.h>
#  include <cuda/std/__type_traits/remove_reference.h>
#  include <cuda/std/__utility/forward.h>
#  include <cuda/std/optional>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <class _Group>
[[nodiscard]] _CCCL_DEVICE_API bool __elect_one(const _Group& __group)
{
  using _Rank = typename _Group::unit_level::__product_type;
  NV_IF_TARGET(
    NV_PROVIDES_SM_90, ({
      if constexpr (__is_this_group_v<_Group> && ::cuda::std::is_same_v<typename _Group::boundary_level, warp_level>)
      {
        return ::cuda::ptx::elect_sync(~0u);
      }
      else if constexpr (!::cuda::std::is_same_v<typename _Group::unit_level, thread_level>)
      {
        // Elect a lane in the root warp so the compiler can use the uniform data path for the callable.
        if (::cuda::__coop::__rank_query_group<_Rank, warp_level>(__group) == 0)
        {
          return ::cuda::ptx::elect_sync(~0u);
        }
        return false;
      }
    }))
  return ::cuda::__coop::__rank_query_group<_Rank, thread_level>(__group) == 0;
}

_CCCL_TEMPLATE(class _Group, class _Callable, class... _Args)
_CCCL_REQUIRES(group<_Group> _CCCL_AND ::cuda::std::is_invocable_v<_Callable, _Args...>
                 _CCCL_AND ::cuda::std::is_void_v<::cuda::std::invoke_result_t<_Callable, _Args...>>)
_CCCL_DEVICE_API void invoke_one(const _Group& __group, _Callable&& __callable, _Args&&... __args)
{
  if (::cuda::__coop::__elect_one(__group))
  {
    ::cuda::std::invoke(::cuda::std::forward<_Callable>(__callable), ::cuda::std::forward<_Args>(__args)...);
  }
}

_CCCL_TEMPLATE(class _Group,
               class _Callable,
               class... _Args,
               class _InvokeResult = ::cuda::std::invoke_result_t<_Callable, _Args...>)
_CCCL_REQUIRES(group<_Group> _CCCL_AND ::cuda::std::is_invocable_v<_Callable, _Args...> _CCCL_AND(
  !::cuda::std::is_void_v<_InvokeResult>))
_CCCL_DEVICE_NODISCARD
_CCCL_DEVICE_API auto invoke_one(const _Group& __group, _Callable&& __callable, _Args&&... __args)
{
  using _Ret = ::cuda::std::optional<::cuda::std::conditional_t<::cuda::std::is_rvalue_reference_v<_InvokeResult>,
                                                                ::cuda::std::remove_reference_t<_InvokeResult>,
                                                                _InvokeResult>>;

  _Ret __ret{};
  if (::cuda::__coop::__elect_one(__group))
  {
    __ret = ::cuda::std::invoke(::cuda::std::forward<_Callable>(__callable), ::cuda::std::forward<_Args>(__args)...);
  }
  return __ret;
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CUDAX_ENABLE_GROUP_FEATURES_IN_LIBCUDACXX)

#endif // _CUDA___COOP___GROUP_INVOKE_ONE_H
