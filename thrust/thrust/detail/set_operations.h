// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__type_traits/is_function.h>
#include <cuda/std/__type_traits/remove_pointer.h>
#include <cuda/std/__type_traits/void_t.h>

THRUST_NAMESPACE_BEGIN

namespace detail
{
template <typename T, typename = void>
inline constexpr bool is_set_op_iterator_v = false;

template <typename T>
inline constexpr bool
  is_set_op_iterator_v<T, ::cuda::std::void_t<typename ::cuda::std::iterator_traits<T>::iterator_category>> =
    !::cuda::std::is_function_v<::cuda::std::remove_pointer_t<T>>;
} // namespace detail

THRUST_NAMESPACE_END
