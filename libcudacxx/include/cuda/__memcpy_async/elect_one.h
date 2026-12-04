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
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

#if _CCCL_CUDA_COMPILATION()

_CCCL_BEGIN_NAMESPACE_CUDA_DEVICE

//! Moves a value that is identical in all threads of the warp into a uniform register. This is a code generation hint:
//! the compiler cannot prove on its own that a value computed per thread is the same across the warp, so it would
//! otherwise emit per-thread instructions and non-uniform branches for everything derived from it.
//!
//! For 32-bit values on SM90+, this uses a warp reduction (CREDUX), which is coupled and has a constant latency.
//! 64-bit values are broadcast from lane 0. Before SM90, 32-bit values are returned unchanged.
//!
//! @pre All threads of the warp must call this function together and pass the same value.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE int __make_warp_uniform(int __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90, (return ::__reduce_min_sync(~0u, __x);), (return __x;));
}

//! @copydoc __make_warp_uniform(int)
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t
__make_warp_uniform(::cuda::std::uint32_t __x) noexcept
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90, (return ::__reduce_min_sync(~0u, __x);), (return __x;));
}

//! @copydoc __make_warp_uniform(int)
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint64_t
__make_warp_uniform(::cuda::std::uint64_t __x) noexcept
{
  return ::__shfl_sync(~0u, __x, 0);
}

//! Elects a single leader thread from the calling warp. For SM90+ will use ptx::elect_sync(), otherwise just selects
//! lane 0. If the returned value is used as condition for an if statement, the compiler will emit a uniform data path
//! for the branch.
//!
//! @pre All threads of the warp must call this function together.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __warp_elect_one() noexcept
{
  NV_IF_ELSE_TARGET(
    NV_PROVIDES_SM_90, (return ::cuda::ptx::elect_sync(~0);), (return ::cuda::ptx::get_sreg_laneid() == 0;));
}

//! Elects a single leader thread from a one dimensional thread block. For SM90+ will use ptx::elect_sync() etc.,
//! otherwise just selects the thread with ID 0. If the returned value is used as condition for an if statement, the
//! compiler will emit a uniform data path for the branch.
//!
//! @pre All threads of the block must call this function together.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __block_elect_one() noexcept
{
  _CCCL_ASSERT(blockDim.y == 1 && blockDim.z == 1, "The block must by one dimensional");

  NV_IF_ELSE_TARGET(
    NV_PROVIDES_SM_90,
    (const auto __uniform_warp_id = ::cuda::device::__make_warp_uniform(threadIdx.x / 32);
     return __uniform_warp_id == 0 && ::cuda::device::__warp_elect_one(); // elect a leader thread among warp 0
     ),
    (return threadIdx.x == 0;));
}

template <typename _Group>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __group_elect_one(const _Group& __g) noexcept
{
  NV_IF_TARGET(NV_PROVIDES_SM_90,
               (
                 if constexpr (is_thread_block_group_v<_Group>) {
                   // cooperative groups maps a multidimensional thread id into the thread rank the same way as warps do
                   const unsigned __uniform_warp_id = ::cuda::device::__make_warp_uniform(__g.thread_rank() / 32u);
                   // elect a leader thread among warp 0
                   return __uniform_warp_id == 0 && ::cuda::device::__warp_elect_one();
                 } else if constexpr (is_warp_group_v<_Group>) { return ::cuda::device::__warp_elect_one(); }));

  return __g.thread_rank() == 0;
}

#endif // _CCCL_CUDA_COMPILATION()

_CCCL_END_NAMESPACE_CUDA_DEVICE

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___MEMCPY_ASYNC_ELECT_ONE_H_
