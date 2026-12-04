// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a key type whose size is not 1, 2, 4, or 8 bytes is rejected.

#include <cuda/std/cstdint>

#include <cuda/experimental/__cuco/dynamic_map.cuh>

namespace cudax = cuda::experimental;

struct byte3
{
  unsigned char a, b, c;
};

int main()
{
  using map_t = cudax::cuco::dynamic_map<byte3, cuda::std::uint8_t>;
  // expected-error {{"Key type size must be 1, 2, 4, or 8 bytes"}}
  static_assert(sizeof(map_t) > 0);
  return 0;
}
