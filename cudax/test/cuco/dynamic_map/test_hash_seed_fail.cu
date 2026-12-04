// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a hash function that cannot be constructed from a seed is rejected.

#include <cuda/__cccl_config>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

#include <cuda/experimental/__cuco/dynamic_map.cuh>

namespace cudax = cuda::experimental;

struct unseeded_hash
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint64_t operator()(int key) const noexcept
  {
    return static_cast<cuda::std::uint64_t>(key);
  }
};

int main()
{
  using map_t = cudax::cuco::dynamic_map<int, int, cuda::std::equal_to<int>, unseeded_hash>;
  // expected-error {{"The hash function must be constructible from a cuda::std::uint64_t seed"}}
  static_assert(sizeof(map_t) > 0);
  return 0;
}
