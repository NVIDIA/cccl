// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a key-value pair of at most 8 bytes that has padding bytes is rejected. A pair of a `uint8_t`
// and a `uint32_t` has 8 bytes, of which 3 are padding.

#include <cuda/std/cstdint>

#include <cuda/experimental/__cuco/dynamic_map.cuh>

namespace cudax = cuda::experimental;

int main()
{
  using map_t = cudax::cuco::dynamic_map<cuda::std::uint8_t, cuda::std::uint32_t>;
  // expected-error {{"A key-value pair of at most 8 bytes must have no padding bytes"}}
  static_assert(sizeof(map_t) > 0);
  return 0;
}
