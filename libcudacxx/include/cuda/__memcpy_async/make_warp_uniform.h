// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___MEMCPY_ASYNC_MAKE_WARP_UNIFORM_H_
#define _CUDA___MEMCPY_ASYNC_MAKE_WARP_UNIFORM_H_

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/cstdint>

#include <nv/target>

#include <cuda/std/__cccl/prologue.h>

#if _CCCL_CUDA_COMPILATION()

_CCCL_BEGIN_NAMESPACE_CUDA_DEVICE

//! Tells the compiler that a value is identical across the warp, so that branches and uniform-only instructions
//! depending on it need no per-lane handling. Whether the value physically sits in a uniform register is the compiler's
//! choice.
//!
//! @pre All threads of the warp must call this function together and pass the same value.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE int __make_warp_uniform(int __x) noexcept
{
  // SM100, SM103 and SM107 reduce with the coupled CREDUX instruction, which is the fastest way there. The other SM90+
  // architectures only have the slower, decoupled REDUX, so we broadcast the value from lane 0 instead.
  // The targets are listed from the newest architecture downwards, each covering all architectures down to the next.
  //
  // Do not replace the shuffle by `__ballot_sync(0xFFFFFFFF, __x & lanemask_eq)`, where each lane votes on its own bit
  // of the value. It is faster, but it requires a full warp: a warp with fewer than 32 threads loses the bits of the
  // missing lanes. Lane 0 exists in every warp.
  NV_DISPATCH_TARGET(
    NV_PROVIDES_SM_110,
    (return ::__shfl_sync(0xFFFFFFFF, __x, 0);),
    NV_PROVIDES_SM_100,
    (return ::__reduce_min_sync(0xFFFFFFFF, __x);),
    NV_PROVIDES_SM_90,
    (return ::__shfl_sync(0xFFFFFFFF, __x, 0);),
    NV_ANY_TARGET,
    (return __x;));
}

//! @copydoc __make_warp_uniform(int)
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t
__make_warp_uniform(::cuda::std::uint32_t __x) noexcept
{
  // see the overload for int
  NV_DISPATCH_TARGET(
    NV_PROVIDES_SM_110,
    (return ::__shfl_sync(0xFFFFFFFF, __x, 0);),
    NV_PROVIDES_SM_100,
    (return ::__reduce_min_sync(0xFFFFFFFF, __x);),
    NV_PROVIDES_SM_90,
    (return ::__shfl_sync(0xFFFFFFFF, __x, 0);),
    NV_ANY_TARGET,
    (return __x;));
}

//! @copydoc __make_warp_uniform(int)
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint64_t
__make_warp_uniform(::cuda::std::uint64_t __x) noexcept
{
  return ::__shfl_sync(0xFFFFFFFF, __x, 0);
}

_CCCL_END_NAMESPACE_CUDA_DEVICE

#endif // _CCCL_CUDA_COMPILATION()

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___MEMCPY_ASYNC_MAKE_WARP_UNIFORM_H_
