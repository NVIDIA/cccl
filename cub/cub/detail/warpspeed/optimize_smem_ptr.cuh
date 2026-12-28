// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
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

#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::warpspeed
{
template <typename Tp>
[[nodiscard]] _CCCL_DEVICE_API Tp* optimizeSmemPtr(const Tp* smemGeneric)
{
  // See https://nvbugspro.nvidia.com/bug/4907996

  // 1. Convert to 32-bit shared memory pointer
  ::cuda::std::uint32_t smem32 = ::__cvta_generic_to_shared(smemGeneric);
  // 2. Pretend to NVVM that the 32-bit pointer is modified. This is required to avoid NVVM constant
  // propagation from pulling the smem32 definition into loops and branches in subsequent code.
  asm("" : "+r"(smem32));
  // 3. Make a generic pointer to smem that is constructed using `__cvta_shared_to_generic`. This
  // benefits from an
  //    optimization pass in NVVM that performs the following simplification:
  //    __cvta_generic_to_shared(__cvta_shared_to_generic(x))    => x.
  //    In our case, `x` is smem32, which is exactly what we want.
  return reinterpret_cast<Tp*>(::__cvta_shared_to_generic(smem32));
}
} // namespace detail::warpspeed

CUB_NAMESPACE_END
