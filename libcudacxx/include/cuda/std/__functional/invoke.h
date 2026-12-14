// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FUNCTIONAL_INVOKE_H
#define _CUDA_STD___FUNCTIONAL_INVOKE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__fwd/reference_wrapper.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_base_of.h>
#include <cuda/std/__type_traits/is_core_convertible.h>
#include <cuda/std/__type_traits/is_function.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_void.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/void_t.h>
#include <cuda/std/__utility/declval.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// [func.require] Use these declarations only for result and exception specification queries.
// Selecting one expression before substitution avoids checking all six member cases for ordinary calls.
struct __invoke_callable
{
  template <class _Fn, class... _Args>
  _CCCL_API static auto
  __call(_Fn&& __f, _Args&&... __args) noexcept(noexcept(static_cast<_Fn&&>(__f)(static_cast<_Args&&>(__args)...)))
    -> decltype(static_cast<_Fn&&>(__f)(static_cast<_Args&&>(__args)...));
};

template <bool _IsFunction>
struct __invoke_direct
{
  template <class _Fn, class _Arg>
  _CCCL_HOST_DEVICE_API static auto __call(_Fn&& __f, _Arg&& __arg) noexcept(noexcept(static_cast<_Arg&&>(__arg).*__f))
    -> decltype(static_cast<_Arg&&>(__arg).*__f);
};

template <>
struct __invoke_direct<true>
{
  template <class _Fn, class _Arg, class... _Args>
  _CCCL_HOST_DEVICE_API static auto __call(_Fn&& __f, _Arg&& __arg, _Args&&... __args) noexcept(
    noexcept((static_cast<_Arg&&>(__arg).*__f)(static_cast<_Args&&>(__args)...)))
    -> decltype((static_cast<_Arg&&>(__arg).*__f)(static_cast<_Args&&>(__args)...));
};

template <bool _IsFunction>
struct __invoke_wrapped
{
  template <class _Fn, class _Arg>
  _CCCL_HOST_DEVICE_API static auto __call(_Fn&& __f, _Arg&& __arg) noexcept(noexcept(__arg.get().*__f))
    -> decltype(__arg.get().*__f);
};

template <>
struct __invoke_wrapped<true>
{
  template <class _Fn, class _Arg, class... _Args>
  _CCCL_HOST_DEVICE_API static auto __call(_Fn&& __f, _Arg&& __arg, _Args&&... __args) noexcept(
    noexcept((__arg.get().*__f)(static_cast<_Args&&>(__args)...)))
    -> decltype((__arg.get().*__f)(static_cast<_Args&&>(__args)...));
};

template <bool _IsFunction>
struct __invoke_indirect
{
  template <class _Fn, class _Arg>
  _CCCL_HOST_DEVICE_API static auto
  __call(_Fn&& __f, _Arg&& __arg) noexcept(noexcept((*static_cast<_Arg&&>(__arg)).*__f))
    -> decltype((*static_cast<_Arg&&>(__arg)).*__f);
};

template <>
struct __invoke_indirect<true>
{
  template <class _Fn, class _Arg, class... _Args>
  _CCCL_HOST_DEVICE_API static auto __call(_Fn&& __f, _Arg&& __arg, _Args&&... __args) noexcept(
    noexcept(((*static_cast<_Arg&&>(__arg)).*__f)(static_cast<_Args&&>(__args)...)))
    -> decltype(((*static_cast<_Arg&&>(__arg)).*__f)(static_cast<_Args&&>(__args)...));
};

template <class _Fn, class... _Args>
struct __invoke_dispatch
{
  using type _CCCL_NODEBUG = __invoke_callable;
};

template <class _Member, class _Class, class _Arg, class... _Args>
struct __invoke_dispatch<_Member _Class::*, _Arg, _Args...>
{
  using _Obj _CCCL_NODEBUG         = remove_cvref_t<_Arg>;
  static constexpr bool __function = is_function_v<_Member>;
  using type _CCCL_NODEBUG         = conditional_t<
    is_same_v<_Class, _Obj> || is_base_of_v<_Class, _Obj>,
    __invoke_direct<__function>,
    conditional_t<__is_cuda_std_reference_wrapper_v<_Obj>, __invoke_wrapped<__function>, __invoke_indirect<__function>>>;
};

template <class _Fn, class... _Args>
using __invoke_dispatch_t _CCCL_NODEBUG = typename __invoke_dispatch<remove_cvref_t<_Fn>, _Args...>::type;

template <class _Fn, class... _Args>
using __invoke_result_t _CCCL_NODEBUG =
  decltype(__invoke_dispatch_t<_Fn, _Args...>::__call(::cuda::std::declval<_Fn>(), ::cuda::std::declval<_Args>()...));

// Share the result of substitution across invoke_result and the invocability traits.
template <class, class _Fn, class... _Args>
struct __invoke_result
{
  static constexpr bool __is_valid   = false;
  static constexpr bool __is_nothrow = false;

  template <class _Ret>
  static constexpr bool __is_valid_r = false;
};

template <class _Fn, class... _Args>
struct __invoke_result<void_t<__invoke_result_t<_Fn, _Args...>>, _Fn, _Args...>
{
  using type _CCCL_NODEBUG         = __invoke_result_t<_Fn, _Args...>;
  static constexpr bool __is_valid = true;
  static constexpr bool __is_nothrow =
    noexcept(__invoke_dispatch_t<_Fn, _Args...>::__call(::cuda::std::declval<_Fn>(), ::cuda::std::declval<_Args>()...));

  template <class _Ret>
  static constexpr bool __is_valid_r = is_void_v<_Ret> || __is_core_convertible<type, _Ret>::value;
};

template <class _Fp, class... _Args>
struct _CCCL_TYPE_VISIBILITY_DEFAULT invoke_result : __invoke_result<void, _Fp, _Args...>
{
#if _CCCL_CUDA_COMPILER(NVCC) && defined(__CUDACC_EXTENDED_LAMBDA__) && !_CCCL_DEVICE_COMPILATION()
#  if _CCCL_CUDACC_BELOW(12, 3)
  static_assert(!__nv_is_extended_device_lambda_closure_type(remove_cvref_t<_Fp>),
                "Attempt to use an extended __device__ lambda in a context "
                "that requires querying its return type in host code. Use a "
                "named function object, an extended __host__ __device__ lambda, or "
                "cuda::proclaim_return_type instead.");
#  else // ^^^ _CCCL_CUDACC_BELOW(12, 3) ^^^ / vvv _CCCL_CUDACC_AT_LEAST(12, 3) vvv
  static_assert(
    !__nv_is_extended_device_lambda_closure_type(remove_cvref_t<_Fp>)
      || __nv_is_extended_host_device_lambda_closure_type(remove_cvref_t<_Fp>)
      || __nv_is_extended_device_lambda_with_preserved_return_type(remove_cvref_t<_Fp>),
    "Attempt to use an extended __device__ lambda in a context "
    "that requires querying its return type in host code. Use a "
    "named function object, an extended __host__ __device__ lambda, "
    "cuda::proclaim_return_type, or an extended __device__ lambda "
    "with a trailing return type instead ([] __device__ (...) -> RETURN_TYPE {...}).");
#  endif // _CCCL_CUDACC_AT_LEAST(12, 3)
#endif
};

// is_invocable

template <class _Fn, class... _Args>
inline constexpr bool is_invocable_v = __invoke_result<void, _Fn, _Args...>::__is_valid;

template <class _Ret, class _Fn, class... _Args>
inline constexpr bool is_invocable_r_v = __invoke_result<void, _Fn, _Args...>::template __is_valid_r<_Ret>;

template <class _Fn, class... _Args>
struct _CCCL_TYPE_VISIBILITY_DEFAULT is_invocable : bool_constant<is_invocable_v<_Fn, _Args...>>
{};

template <class _Ret, class _Fn, class... _Args>
struct _CCCL_TYPE_VISIBILITY_DEFAULT is_invocable_r : bool_constant<is_invocable_r_v<_Ret, _Fn, _Args...>>
{};

// is_nothrow_invocable

template <class _Tp>
_CCCL_API constexpr void __cccl_test_noexcept_conversion(_Tp) noexcept;

template <class _Fp, class... _Args>
inline constexpr bool is_nothrow_invocable_v = __invoke_result<void, _Fp, _Args...>::__is_nothrow;

template <bool _IsInvocable, bool _IsCVVoid, class _Ret, class _Fp, class... _Args>
inline constexpr bool __nothrow_invocable_r_imp = false;

template <class _Ret, class _Fp, class... _Args>
inline constexpr bool __nothrow_invocable_r_imp<true, false, _Ret, _Fp, _Args...> =
  noexcept(::cuda::std::__cccl_test_noexcept_conversion<_Ret>(
    __invoke_dispatch_t<_Fp, _Args...>::__call(::cuda::std::declval<_Fp>(), ::cuda::std::declval<_Args>()...)));

template <class _Ret, class _Fp, class... _Args>
inline constexpr bool __nothrow_invocable_r_imp<true, true, _Ret, _Fp, _Args...> =
  is_nothrow_invocable_v<_Fp, _Args...>;

template <class _Ret, class _Fp, class... _Args>
inline constexpr bool is_nothrow_invocable_r_v =
  __nothrow_invocable_r_imp<is_invocable_r_v<_Ret, _Fp, _Args...>, is_void_v<_Ret>, _Ret, _Fp, _Args...>;

template <class _Fn, class... _Args>
struct _CCCL_TYPE_VISIBILITY_DEFAULT is_nothrow_invocable : bool_constant<is_nothrow_invocable_v<_Fn, _Args...>>
{};

template <class _Ret, class _Fn, class... _Args>
struct _CCCL_TYPE_VISIBILITY_DEFAULT
is_nothrow_invocable_r : bool_constant<is_nothrow_invocable_r_v<_Ret, _Fn, _Args...>>
{};

// Internal callers such as proclaim_return_type bypass the extended lambda checks in invoke_result.
// Evaluate the selected expression here to avoid an extra call when inlining is limited.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Fn, class... _Args)
_CCCL_REQUIRES(is_same_v<__invoke_dispatch_t<_Fn, _Args...>, __invoke_callable>)
_CCCL_TRIVIAL_API constexpr __invoke_result_t<_Fn, _Args...>
__invoke(_Fn&& __f, _Args&&... __args) noexcept(is_nothrow_invocable_v<_Fn, _Args...>)
{
  return static_cast<_Fn&&>(__f)(static_cast<_Args&&>(__args)...);
}

// Tile code does not support pointers to members.
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Fn, class _Arg, class... _Args, class _Dispatch = __invoke_dispatch_t<_Fn, _Arg, _Args...>)
_CCCL_REQUIRES((!is_same_v<_Dispatch, __invoke_callable>) )
_CCCL_TRIVIAL_HOST_DEVICE_API constexpr __invoke_result_t<_Fn, _Arg, _Args...>
__invoke(_Fn&& __f, _Arg&& __arg, _Args&&... __args) noexcept(is_nothrow_invocable_v<_Fn, _Arg, _Args...>)
{
  if constexpr (is_same_v<_Dispatch, __invoke_direct<true>>)
  {
    return (static_cast<_Arg&&>(__arg).*__f)(static_cast<_Args&&>(__args)...);
  }
  else if constexpr (is_same_v<_Dispatch, __invoke_wrapped<true>>)
  {
    return (__arg.get().*__f)(static_cast<_Args&&>(__args)...);
  }
  else if constexpr (is_same_v<_Dispatch, __invoke_indirect<true>>)
  {
    return ((*static_cast<_Arg&&>(__arg)).*__f)(static_cast<_Args&&>(__args)...);
  }
  else if constexpr (is_same_v<_Dispatch, __invoke_direct<false>>)
  {
    return static_cast<_Arg&&>(__arg).*__f;
  }
  else if constexpr (is_same_v<_Dispatch, __invoke_wrapped<false>>)
  {
    // MSVC can crash during constant evaluation of __arg.get().*__f.
    auto& __ref = __arg.get();
    return __ref.*__f;
  }
  else
  {
    return (*static_cast<_Arg&&>(__arg)).*__f;
  }
}

template <class _Fn, class... _Args>
using invoke_result_t = typename invoke_result<_Fn, _Args...>::type;

_CCCL_EXEC_CHECK_DISABLE
template <class _Fn, class... _Args>
_CCCL_TRIVIAL_API constexpr invoke_result_t<_Fn, _Args...>
invoke(_Fn&& __f, _Args&&... __args) noexcept(is_nothrow_invocable_v<_Fn, _Args...>)
{
  if constexpr (is_same_v<__invoke_dispatch_t<_Fn, _Args...>, __invoke_callable>)
  {
    return static_cast<_Fn&&>(__f)(static_cast<_Args&&>(__args)...);
  }
  else
  {
    return ::cuda::std::__invoke(static_cast<_Fn&&>(__f), static_cast<_Args&&>(__args)...);
  }
}

_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Ret, class _Fn, class... _Args)
_CCCL_REQUIRES(is_invocable_r_v<_Ret, _Fn, _Args...>)
_CCCL_TRIVIAL_API constexpr _Ret
invoke_r(_Fn&& __f, _Args&&... __args) noexcept(is_nothrow_invocable_r_v<_Ret, _Fn, _Args...>)
{
  if constexpr (is_void_v<_Ret>)
  {
    ::cuda::std::__invoke(static_cast<_Fn&&>(__f), static_cast<_Args&&>(__args)...);
  }
  else
  {
    return ::cuda::std::__invoke(static_cast<_Fn&&>(__f), static_cast<_Args&&>(__args)...);
  }
}

/// The type of intermediate accumulator (according to P2322R6)
template <typename _Invocable, typename _InputT, typename _InitT = _InputT>
using __accumulator_t _CCCL_NODEBUG = decay_t<invoke_result_t<_Invocable, _InitT, _InputT>>;

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FUNCTIONAL_INVOKE_H
