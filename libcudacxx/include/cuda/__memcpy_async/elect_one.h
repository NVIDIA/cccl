// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___MEMCPY_ASYNC_ELECT_ONE_H_
#define _CUDA___MEMCPY_ASYNC_ELECT_ONE_H_

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__memcpy_async/group_traits.h>
#include <cuda/__ptx/instructions/elect_sync.h> // IWYU pragma: keep
#include <cuda/__ptx/instructions/get_sreg.h> // IWYU pragma: keep

#include <cuda/std/__cccl/prologue.h>

#if _CCCL_CUDA_COMPILATION()

_CCCL_BEGIN_NAMESPACE_CUDA_DEVICE

//! Elects a single leader thread from the calling warp. For SM90+ will use ptx::elect_sync(), otherwise just selects
//! lane 0. If the returned value is used as condition for an if statement, the compiler will emit a uniform data path
//! for the branch.
//!
//! @pre The warp must be full, i.e. consist of 32 threads.
//! @pre All threads of the warp must call this function together.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __warp_elect_one() noexcept
{
  NV_IF_ELSE_TARGET(
    NV_PROVIDES_SM_90, (return ::cuda::ptx::elect_sync(0xFFFFFFFF);), (return ::cuda::ptx::get_sreg_laneid() == 0;));
}

//! Elects a single leader thread from a one dimensional thread block. For SM90+ will use ptx::elect_sync() etc.,
//! otherwise just selects the thread with ID 0. If the returned value is used as condition for an if statement, the
//! compiler will emit a uniform data path for the branch.
//!
//! @pre The block must be one dimensional and its size must be a multiple of 32, so that all its warps are full.
//! @pre All threads of the block must call this function together.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __block_elect_one() noexcept
{
  _CCCL_ASSERT(blockDim.y == 1 && blockDim.z == 1, "The block must by one dimensional");
  _CCCL_ASSERT(blockDim.x % 32 == 0, "The block size must be a multiple of 32");

  // Every thread votes whether it belongs to warp 0, which makes the result uniform across the warp.
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90,
                    (return ::__any_sync(0xFFFFFFFF, threadIdx.x < 32) != 0 && ::cuda::device::__warp_elect_one();),
                    (return threadIdx.x == 0;));
}

//! Elects a single leader thread from a cooperative group.
//!
//! @pre A thread block or warp group must consist of full warps, i.e. its size must be a multiple of 32.
//! @pre All threads of the group must call this function together.
template <typename _Group>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __group_elect_one(const _Group& __g) noexcept
{
  NV_IF_TARGET(NV_PROVIDES_SM_90,
               (
                 if constexpr (is_thread_block_group_v<_Group>) {
                   // cooperative groups maps a multidimensional thread id into the thread rank the same way as warps
                   // do. Every thread votes whether it belongs to warp 0. The group must consist of full warps.
                   return ::__any_sync(0xFFFFFFFF, __g.thread_rank() < 32u) != 0 && ::cuda::device::__warp_elect_one();
                 } else if constexpr (is_warp_group_v<_Group>) { return ::cuda::device::__warp_elect_one(); }));

  return __g.thread_rank() == 0;
}

#endif // _CCCL_CUDA_COMPILATION()

_CCCL_END_NAMESPACE_CUDA_DEVICE

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___MEMCPY_ASYNC_ELECT_ONE_H_
