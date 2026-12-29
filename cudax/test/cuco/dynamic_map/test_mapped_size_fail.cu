// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a mapped type whose size is not a power of two is rejected, also when the size of the key-value
// pair is one. A pair of a `uint8_t` and 3 bytes has 4.

#include <cuda/std/cstdint>

#include <cuda/experimental/__cuco/dynamic_map.cuh>

namespace cudax = cuda::experimental;

struct byte3
{
  unsigned char a, b, c;
};

int main()
{
  using map_t = cudax::cuco::dynamic_map<cuda::std::uint8_t, byte3>;
  // expected-error {{"Mapped type size must be 1, 2, 4, or 8 bytes"}}
  static_assert(sizeof(map_t) > 0);
  return 0;
}
