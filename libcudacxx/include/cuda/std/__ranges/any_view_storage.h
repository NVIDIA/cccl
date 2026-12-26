//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_STD___RANGES_ANY_VIEW_STORAGE_H
#define _CUDA_STD___RANGES_ANY_VIEW_STORAGE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__new_>
#include <cuda/std/__type_traits/is_constant_evaluated.h>
#include <cuda/std/__type_traits/is_copy_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/__utility/unreachable.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

namespace __any_view
{
// Use the same owning storage for the erased view, iterator and sentinel.
// During constant evaluation use a typed new-expression instead of raw storage.
template <class _Interface>
class __storage
{
  alignas(void*) unsigned char __buffer_[3 * sizeof(void*)] = {};
  _Interface* __ptr_                                        = nullptr;
  bool __local_                                             = false;

  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __reset() noexcept
  {
    if (__local_)
    {
      __ptr_->~_Interface();
    }
    else
    {
      delete __ptr_;
    }
    __ptr_   = nullptr;
    __local_ = false;
  }

  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __take(__storage& __other) noexcept
  {
    if (__other.__local_)
    {
      __other.__ptr_->__relocate(*this);
      __other.__reset();
    }
    else
    {
      __ptr_         = __other.__ptr_;
      __other.__ptr_ = nullptr;
    }
  }

public:
  _CCCL_HIDE_FROM_ABI __storage() noexcept = default;

  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __storage(const __storage& __other)
  {
    if (__other.__ptr_)
    {
      __other.__ptr_->__clone(*this);
    }
  }

  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __storage(__storage&& __other) noexcept
  {
    __take(__other);
  }

  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 ~__storage()
  {
    __reset();
  }

  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __storage& operator=(const __storage& __other)
  {
    return *this = __storage(__other);
  }

  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 __storage& operator=(__storage&& __other) noexcept
  {
    if (this != &__other)
    {
      __reset();
      __take(__other);
    }
    return *this;
  }

  template <class _Model, class... _Args>
  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __emplace(_Args&&... __args)
  {
    if constexpr (sizeof(_Model) <= sizeof(__buffer_) && alignof(_Model) <= alignof(void*)
                  && is_nothrow_move_constructible_v<_Model>)
    {
      if (!::cuda::std::is_constant_evaluated())
      {
        __ptr_   = ::new (static_cast<void*>(__buffer_)) _Model(::cuda::std::forward<_Args>(__args)...);
        __local_ = true;
        return;
      }
    }
    __ptr_ = new _Model(::cuda::std::forward<_Args>(__args)...);
  }

  template <class _Model>
  _CCCL_HOST_DEVICE_API _CCCL_CONSTEXPR_CXX20 void __copy(const _Model& __other)
  {
    if constexpr (is_copy_constructible_v<_Model>)
    {
      __emplace<_Model>(__other);
    }
    else
    {
      ::cuda::std::unreachable();
    }
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr _Interface* __get() const noexcept
  {
    return __ptr_;
  }
};

template <class _Interface>
struct __erased
{
  _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 ~__erased() {}
  _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 void __clone(__storage<_Interface>&) const       = 0;
  _CCCL_HOST_DEVICE_API virtual _CCCL_CONSTEXPR_CXX20 void __relocate(__storage<_Interface>&) noexcept = 0;
};

template <bool>
struct __copy_control
{};

template <>
struct __copy_control<false>
{
  _CCCL_HIDE_FROM_ABI __copy_control()                            = default;
  _CCCL_HIDE_FROM_ABI __copy_control(__copy_control&&)            = default;
  _CCCL_HIDE_FROM_ABI __copy_control& operator=(__copy_control&&) = default;
};
} // namespace __any_view

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_ANY_VIEW_STORAGE_H
