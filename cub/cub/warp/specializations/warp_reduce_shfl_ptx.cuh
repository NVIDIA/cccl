// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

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

#include <cuda/__functional/operator_properties.h>
#include <cuda/__ptx/instructions/shfl_sync.h>
#include <cuda/std/__bit/bit_cast.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN
namespace detail
{
template <typename ReductionOp, typename T>
inline constexpr bool is_shfl_down_op_supported_v =
  ::cuda::__is_cuda_std_plus_v<ReductionOp, T>
  && (::cuda::std::is_same_v<T, unsigned> //
      || ::cuda::std::is_same_v<T, float> //
      || ::cuda::std::is_same_v<T, unsigned long long> //
      || ::cuda::std::is_same_v<T, long long> //
      || ::cuda::std::is_same_v<T, double>);

// Use the predicate set by SHFL to guard against invalid peers.
template <typename T, typename ReductionOp>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE T shfl_down_op(
  const T input,
  const ReductionOp /*reduction_op*/,
  const int offset,
  const int shfl_c,
  const ::cuda::std::uint32_t member_mask)
{
  static_assert(is_shfl_down_op_supported_v<ReductionOp, T>, "Unsupported shuffle reduction operator");
  const auto delta = static_cast<::cuda::std::uint32_t>(offset);
  const auto clamp = static_cast<::cuda::std::uint32_t>(shfl_c);
  bool is_valid_peer;
  T peer;
  if constexpr (sizeof(T) == sizeof(::cuda::std::uint32_t))
  {
    peer = ::cuda::ptx::shfl_sync_down(input, is_valid_peer, delta, clamp, member_mask);
  }
  else
  {
    const auto bits = ::cuda::std::bit_cast<::cuda::std::uint64_t>(input);
    const auto lo =
      ::cuda::ptx::shfl_sync_down(static_cast<::cuda::std::uint32_t>(bits), is_valid_peer, delta, clamp, member_mask);
    const auto hi = ::cuda::ptx::shfl_sync_down(
      static_cast<::cuda::std::uint32_t>(bits >> 32), is_valid_peer, delta, clamp, member_mask);
    peer = ::cuda::std::bit_cast<T>((::cuda::std::uint64_t{hi} << 32) | lo);
  }
  return is_valid_peer ? input + peer : input;
}
} // namespace detail
CUB_NAMESPACE_END
