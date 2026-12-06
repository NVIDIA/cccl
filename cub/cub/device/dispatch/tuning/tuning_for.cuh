// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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

#include <cub/agent/agent_for.cuh>
#include <cub/detail/chained_policy.cuh>
#include <cub/detail/policy_selector_concept.cuh>
#include <cub/util_device.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__device/compute_capability.h>
#include <cuda/std/__host_stdlib/iosfwd>

CUB_NAMESPACE_BEGIN

//! The tuning policy for all algorithms in @ref DeviceFor.
struct ForPolicy
{
  int threads_per_block; //!< Number of threads in a CUDA block. If smaller than 1, this number will be determined at
                         //!< runtime based on the maximum occupancy of the kernel.
  int items_per_thread; //!< Number of items processed per thread

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const ForPolicy& lhs, const ForPolicy& rhs) noexcept
  {
    return lhs.threads_per_block == rhs.threads_per_block && lhs.items_per_thread == rhs.items_per_thread;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const ForPolicy& lhs, const ForPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const ForPolicy& policy)
  {
    return os << "ForPolicy { .threads_per_block = " << policy.threads_per_block
              << ", .items_per_thread = " << policy.items_per_thread << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail::for_each
{
#if _CCCL_HAS_CONCEPTS()
template <typename T>
concept for_policy_selector = policy_selector<T, ForPolicy>;
#endif // _CCCL_HAS_CONCEPTS()

struct policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability) const -> ForPolicy
  {
    return ForPolicy{256, 2};
  }
};

// TODO(bgruber): remove once we publish the tuning API
struct policy_hub_t
{
  struct policy_500_t : detail::chained_policy<500, policy_500_t, policy_500_t>
  {
    using for_policy_t = policy_t<256, 2>;
  };

  using MaxPolicy = policy_500_t;
};
} // namespace detail::for_each

CUB_NAMESPACE_END
