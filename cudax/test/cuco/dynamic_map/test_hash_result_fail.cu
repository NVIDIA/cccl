// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a hash function whose result is not a `cuda::std::uint64_t` is rejected.

#include <cuda/__cccl_config>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

#include <cuda/experimental/__cuco/dynamic_map.cuh>

namespace cudax = cuda::experimental;

struct narrow_hash
{
  _CCCL_HOST_DEVICE_API explicit constexpr narrow_hash(cuda::std::uint64_t) noexcept {}

  [[nodiscard]] _CCCL_HOST_DEVICE_API cuda::std::uint32_t operator()(int key) const noexcept
  {
    return static_cast<cuda::std::uint32_t>(key);
  }
};

int main()
{
  using map_t = cudax::cuco::dynamic_map<int, int, cuda::std::equal_to<int>, narrow_hash>;
  // expected-error {{"The hash function must return a cuda::std::uint64_t"}}
  static_assert(sizeof(map_t) > 0);
  return 0;
}
