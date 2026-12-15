// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/util_namespace.cuh>

#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/__type_traits/is_callable.h>

CUB_NAMESPACE_BEGIN
#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
/******************************************************************************
 * Typedef-detection
 ******************************************************************************/

namespace detail
{
/**
 * \brief Determine whether or not BinaryOp's functor is of the form <tt>bool operator()(const T& a, const T&b)</tt> or
 * <tt>bool operator()(const T& a, const T&b, unsigned int idx)</tt>
 */
template <typename T, typename BinaryOp, typename = void>
struct binary_op_has_idx_param : ::cuda::std::false_type
{};

template <typename T, typename BinaryOp>
struct binary_op_has_idx_param<T, BinaryOp, ::cuda::std::enable_if_t<::cuda::std::__is_callable_v<BinaryOp, T, T, int>>>
    : ::cuda::std::true_type
{};
} // namespace detail

//! Deprecated [Since 3.7]
template <typename T, typename BinaryOp>
using BinaryOpHasIdxParam CCCL_DEPRECATED_BECAUSE("Use cuda::std::is_invocable<BinaryOp, T, T, int> instead") =
  detail::binary_op_has_idx_param<T, BinaryOp>;
#endif // _CCCL_DOXYGEN_INVOKED
CUB_NAMESPACE_END
