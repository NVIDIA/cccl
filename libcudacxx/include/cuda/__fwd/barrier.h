//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___FWD_BARRIER_H
#define _CUDA___FWD_BARRIER_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__atomic/scopes.h>
#include <cuda/std/__barrier/empty_completion.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA

template <thread_scope _Sco, class _CompletionF = ::cuda::std::__empty_completion>
class barrier;

#if _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC) && _CCCL_CUDACC_AT_LEAST(13, 4)
template <thread_scope _Scope = thread_scope_block>
class shared_memory_barrier;
#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC) && _CCCL_CUDACC_AT_LEAST(13, 4)

template <class _Tp>
inline constexpr bool __is_cuda_barrier_v = false;
template <thread_scope _Sco, class _ComplFn>
inline constexpr bool __is_cuda_barrier_v<barrier<_Sco, _ComplFn>> = true;
#if _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC) && _CCCL_CUDACC_AT_LEAST(13, 4)
template <thread_scope _Scope>
inline constexpr bool __is_cuda_barrier_v<shared_memory_barrier<_Scope>> = true;
#endif // _CCCL_CUDA_COMPILATION() && !_CCCL_CUDA_COMPILER(NVRTC) && _CCCL_CUDACC_AT_LEAST(13, 4)

_CCCL_END_NAMESPACE_CUDA

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___FWD_BARRIER_H
