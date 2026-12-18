// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/device/device_radix_sort.cuh>

#include <cuda/argument>
#include <cuda/execution>
#include <cuda/std/cstdint>

struct multi_pass_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const
    -> cub::RadixSortPolicy
  {
    auto policy =
      cub::detail::radix_sort::policy_selector_from_types<int, cub::NullType, cuda::std::uint32_t, true>{}(cc);
    _CCCL_SUPPRESS_DEPRECATED_PUSH
    policy.algorithm = cub::RadixSortAlgorithm::multi_pass;
    _CCCL_SUPPRESS_DEPRECATED_POP
    return policy;
  }
};

int main()
{
  cub::DoubleBuffer<int> keys;
  int* d_num_items = nullptr;
  const auto count = cuda::args::deferred{d_num_items, cuda::args::bounds<0, 1 << 20>()};
  const auto env   = cuda::execution::tune(multi_pass_policy_selector{});
  // expected-error {{"cub::DeviceRadixSort with a deferred num_items requires a tuning policy selecting"}}
  const auto error = cub::DeviceRadixSort::SortKeys(keys, count, 0, 32, env);
  return error == cudaSuccess ? 0 : 1;
}
