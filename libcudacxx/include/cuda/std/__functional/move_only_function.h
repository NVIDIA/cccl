//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___FUNCTIONAL_MOVE_ONLY_FUNCTION_H
#define _CUDA_STD___FUNCTIONAL_MOVE_ONLY_FUNCTION_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__functional/unwrap_ref.h>
#include <cuda/std/__memory/builtin_new_allocator.h>
#include <cuda/std/__new_>
#include <cuda/std/__type_traits/add_pointer.h>
#include <cuda/std/__type_traits/copy_cvref.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/is_constructible.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_member_pointer.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__type_traits/is_pointer.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/reference_converts_from_temporary.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/in_place.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/initializer_list>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD

//! @brief A move-only wrapper for callable objects with a specified call signature.
//! Construct, invoke and destroy the wrapper in the same execution space.
//!
//! @note For a reference-returning signature, compilers without the temporary-reference
//! builtin accept direct reference bindings and reference_wrapper conversions. To use a
//! proxy portably, adapt the callable to return a reference to the live object directly.
template <class... _Signatures>
class move_only_function;

namespace __move_only_function
{
template <class _Tp>
inline constexpr bool __is_wrapper = false;

template <class... _Signatures>
inline constexpr bool __is_wrapper<move_only_function<_Signatures...>> = true;

template <class _Wrapper, class _Result, bool _Noexcept, class _Qual, class _InvQual, class... _Args>
class __impl
{
  using _Call   = _Result (*)(void*, _Args&&...) noexcept(_Noexcept);
  using _Manage = void (*)(void*, void*) noexcept;

  // Moving the wrapper is noexcept, so a potentially throwing move (or an
  // immovable target) must be handled by transferring ownership of a pointer.
  alignas(void*) mutable unsigned char __data_[2 * sizeof(void*)];
  _Call __call_     = nullptr;
  _Manage __manage_ = nullptr;

  template <class _Tp>
  static constexpr bool __local =
    sizeof(_Tp) <= 2 * sizeof(void*) && alignof(_Tp) <= alignof(void*) && is_nothrow_move_constructible_v<_Tp>;

#ifndef _CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY
  // Without the builtin, accept direct reference bindings and reference_wrapper.
  // Other user-defined conversions cannot reliably be distinguished from temporaries.
  template <class _From>
  static constexpr bool __direct_binding =
    is_reference_v<_From> && is_convertible_v<add_pointer_t<_From>, add_pointer_t<_Result>>;
#endif // !_CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY

  template <class _Fn>
  [[nodiscard]] _CCCL_HOST_DEVICE_API static _CCCL_CONSTEVAL bool __invocable() noexcept
  {
    if constexpr (!is_invocable_r_v<_Result, _Fn, _Args...>)
    {
      return false;
    }
#ifdef _CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY
    else if constexpr (reference_converts_from_temporary_v<_Result, invoke_result_t<_Fn, _Args...>>)
#else // ^^^ has builtin ^^^ / vvv no builtin vvv
    else if constexpr (is_reference_v<_Result> && !__direct_binding<invoke_result_t<_Fn, _Args...>>
                       && !__direct_binding<unwrap_ref_decay_t<invoke_result_t<_Fn, _Args...>>>)
#endif // _CCCL_BUILTIN_REFERENCE_CONVERTS_FROM_TEMPORARY
    {
      return false;
    }
    else
    {
      return !_Noexcept || is_nothrow_invocable_r_v<_Result, _Fn, _Args...>;
    }
  }

  template <class _Tp>
  static constexpr bool __callable =
    __invocable<__copy_cvref_t<_Qual, _Tp>>() && __invocable<__copy_cvref_t<_InvQual, _Tp>>();

  template <class _Tp>
  [[nodiscard]] _CCCL_HOST_DEVICE_API static _Tp* __get(void* __data) noexcept
  {
    if constexpr (__local<_Tp>)
    {
      return ::cuda::std::launder(static_cast<_Tp*>(__data));
    }
    else
    {
      return *::cuda::std::launder(static_cast<_Tp**>(__data));
    }
  }

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp>
  _CCCL_HOST_DEVICE_API static _Result __invoke(void* __data, _Args&&... __args) noexcept(_Noexcept)
  {
    return ::cuda::std::invoke_r<_Result>(
      static_cast<__copy_cvref_t<_InvQual, _Tp>>(*__get<_Tp>(__data)), ::cuda::std::forward<_Args>(__args)...);
  }

  // A null destination destroys the object. Otherwise relocate it into the destination.
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp>
  _CCCL_HOST_DEVICE_API static void __manage(void* __src, void* __dst) noexcept
  {
    auto* const __ptr = __get<_Tp>(__src);
    if constexpr (__local<_Tp>)
    {
      if (__dst)
      {
        ::new (__dst) _Tp(::cuda::std::move(*__ptr));
      }
      __ptr->~_Tp();
    }
    else if (__dst)
    {
      ::new (__dst) _Tp*(__ptr);
    }
    else
    {
      __ptr->~_Tp();
      ::cuda::std::__builtin_new_allocator::__deallocate_type<_Tp>(__ptr, 1);
    }
  }

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Tp, class... _CtorArgs>
  _CCCL_HOST_DEVICE_API void __construct(_CtorArgs&&... __args)
  {
    if constexpr (__local<_Tp>)
    {
      ::new (static_cast<void*>(__data_)) _Tp(::cuda::std::forward<_CtorArgs>(__args)...);
    }
    else
    {
      // Keep ownership of the aligned storage until the target constructor succeeds.
      auto __storage = ::cuda::std::__builtin_new_allocator::__allocate_type<_Tp>(1);
      auto* __target = ::new (__storage.get()) _Tp(::cuda::std::forward<_CtorArgs>(__args)...);
      ::new (static_cast<void*>(__data_)) _Tp*(__target);
      (void) __storage.release();
    }
    __call_   = &__invoke<_Tp>;
    __manage_ = &__manage<_Tp>;
  }

  _CCCL_HOST_DEVICE_API void __reset() noexcept
  {
    if (__call_)
    {
      __call_ = nullptr;
      __manage_(__data_, nullptr);
    }
  }

  _CCCL_HOST_DEVICE_API void __take(__impl& __other) noexcept
  {
    if (__other.__call_)
    {
      __other.__manage_(__other.__data_, __data_);
      __call_         = __other.__call_;
      __manage_       = __other.__manage_;
      __other.__call_ = nullptr;
    }
  }

protected:
  _CCCL_HOST_DEVICE_API _Result __call(_Args&&... __args) const noexcept(_Noexcept)
  {
    _CCCL_ASSERT(__call_ != nullptr, "calling an empty move_only_function");
    return __call_(__data_, ::cuda::std::forward<_Args>(__args)...);
  }

public:
  using result_type = _Result;

  _CCCL_HIDE_FROM_ABI __impl() noexcept = default;
  _CCCL_HOST_DEVICE_API __impl(nullptr_t) noexcept {}
  _CCCL_HOST_DEVICE_API __impl(__impl&& __other) noexcept
  {
    __take(__other);
  }

  _CCCL_TEMPLATE(class _Fn, class _Tp = decay_t<_Fn>)
  _CCCL_REQUIRES((!is_same_v<remove_cvref_t<_Fn>, _Wrapper>) _CCCL_AND(
    !__is_cuda_std_inplace_type_v<remove_cvref_t<_Fn>>) _CCCL_AND __callable<_Tp>)
  _CCCL_HOST_DEVICE_API __impl(_Fn&& __fn)
  {
    static_assert(is_constructible_v<_Tp, _Fn>, "the target must be constructible from the argument");
    if constexpr (is_pointer_v<remove_cvref_t<_Fn>> || is_member_pointer_v<_Tp> || __is_wrapper<_Tp>)
    {
      if (__fn == nullptr)
      {
        return;
      }
    }
    __construct<_Tp>(::cuda::std::forward<_Fn>(__fn));
  }

  _CCCL_TEMPLATE(class _Tp, class... _CtorArgs)
  _CCCL_REQUIRES(is_constructible_v<decay_t<_Tp>, _CtorArgs...> _CCCL_AND __callable<decay_t<_Tp>>)
  _CCCL_HOST_DEVICE_API explicit __impl(in_place_type_t<_Tp>, _CtorArgs&&... __args)
  {
    static_assert(is_same_v<_Tp, decay_t<_Tp>>, "a move_only_function target must be a decayed type");
    __construct<_Tp>(::cuda::std::forward<_CtorArgs>(__args)...);
  }

  _CCCL_TEMPLATE(class _Tp, class _Up, class... _CtorArgs)
  _CCCL_REQUIRES(
    is_constructible_v<decay_t<_Tp>, initializer_list<_Up>&, _CtorArgs...> _CCCL_AND __callable<decay_t<_Tp>>)
  _CCCL_HOST_DEVICE_API explicit __impl(in_place_type_t<_Tp>, initializer_list<_Up> __il, _CtorArgs&&... __args)
  {
    static_assert(is_same_v<_Tp, decay_t<_Tp>>, "a move_only_function target must be a decayed type");
    __construct<_Tp>(__il, ::cuda::std::forward<_CtorArgs>(__args)...);
  }

  _CCCL_HOST_DEVICE_API ~__impl()
  {
    __reset();
  }

  _CCCL_HOST_DEVICE_API __impl& operator=(__impl&& __other) noexcept
  {
    if (this != &__other)
    {
      __reset();
      __take(__other);
    }
    return *this;
  }

  _CCCL_HOST_DEVICE_API _Wrapper& operator=(nullptr_t) noexcept
  {
    __reset();
    return static_cast<_Wrapper&>(*this);
  }

  _CCCL_TEMPLATE(class _Fn)
  _CCCL_REQUIRES((!is_same_v<remove_cvref_t<_Fn>, _Wrapper>) _CCCL_AND is_constructible_v<_Wrapper, _Fn>)
  _CCCL_HOST_DEVICE_API _Wrapper& operator=(_Fn&& __fn)
  {
    auto& __self = static_cast<_Wrapper&>(*this);
    _Wrapper(::cuda::std::forward<_Fn>(__fn)).swap(__self);
    return __self;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API explicit operator bool() const noexcept
  {
    return __call_ != nullptr;
  }

  _CCCL_HOST_DEVICE_API void swap(_Wrapper& __other) noexcept
  {
    __impl __tmp(::cuda::std::move(*this));
    __take(__other);
    __other.__take(__tmp);
  }

  _CCCL_HOST_DEVICE_API friend void swap(_Wrapper& __lhs, _Wrapper& __rhs) noexcept
  {
    __lhs.swap(__rhs);
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend bool operator==(const _Wrapper& __fn, nullptr_t) noexcept
  {
    return !__fn;
  }

#if _CCCL_STD_VER <= 2017
  [[nodiscard]] _CCCL_HOST_DEVICE_API friend bool operator==(nullptr_t, const _Wrapper& __fn) noexcept
  {
    return !__fn;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend bool operator!=(const _Wrapper& __fn, nullptr_t) noexcept
  {
    return static_cast<bool>(__fn);
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend bool operator!=(nullptr_t, const _Wrapper& __fn) noexcept
  {
    return static_cast<bool>(__fn);
  }
#endif // _CCCL_STD_VER <= 2017
};
} // namespace __move_only_function

// With no ref-qualifier, both lvalue and rvalue calls must be valid, but
// invocation always uses an lvalue target. Other signatures preserve the qualifier.
#define _CCCL_MOVE_ONLY_FUNCTION(_Cv, _Ref, _InvRef)                                                                 \
  template <class _Result, bool _Noexcept, class... _Args>                                                           \
  class move_only_function<_Result(_Args...) _Cv _Ref noexcept(_Noexcept)>                                           \
      : private __move_only_function::__impl<move_only_function<_Result(_Args...) _Cv _Ref noexcept(_Noexcept)>,     \
                                             _Result,                                                                \
                                             _Noexcept,                                                              \
                                             int _Cv _Ref,                                                           \
                                             int _Cv _InvRef,                                                        \
                                             _Args...>                                                               \
  {                                                                                                                  \
    using __base =                                                                                                   \
      __move_only_function::__impl<move_only_function, _Result, _Noexcept, int _Cv _Ref, int _Cv _InvRef, _Args...>; \
    friend __base;                                                                                                   \
                                                                                                                     \
  public:                                                                                                            \
    using typename __base::result_type;                                                                              \
    using __base::operator bool;                                                                                     \
    using __base::swap;                                                                                              \
    using __base::__base;                                                                                            \
    using __base::operator=;                                                                                         \
    _CCCL_HOST_DEVICE_API _Result operator()(_Args... __args) _Cv _Ref noexcept(_Noexcept)                           \
    {                                                                                                                \
      return this->__call(::cuda::std::forward<_Args>(__args)...);                                                   \
    }                                                                                                                \
  };

_CCCL_MOVE_ONLY_FUNCTION(, , &)
_CCCL_MOVE_ONLY_FUNCTION(, &, &)
_CCCL_MOVE_ONLY_FUNCTION(, &&, &&)
_CCCL_MOVE_ONLY_FUNCTION(const, , &)
_CCCL_MOVE_ONLY_FUNCTION(const, &, &)
_CCCL_MOVE_ONLY_FUNCTION(const, &&, &&)

#undef _CCCL_MOVE_ONLY_FUNCTION

_CCCL_END_NAMESPACE_CUDA_STD

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___FUNCTIONAL_MOVE_ONLY_FUNCTION_H
