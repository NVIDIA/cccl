// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a mapped type of more than 8 bytes is rejected, also when the size of the key-value pair is a
// power of two. A pair of an `int64_t` and 24 bytes has 32.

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
