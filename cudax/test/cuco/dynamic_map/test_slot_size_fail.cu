// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a key-value pair whose size is not a power of two is rejected. A pair of a `uint8_t` and five
// bytes has six.

#include <cuda/std/cstdint>

#include <cuda/experimental/__cuco/dynamic_map.cuh>

namespace cudax = cuda::experimental;

// Eight bytes that are aligned to one byte: with a 1-byte mapped value the pair has nine bytes.
struct byte8
{
  unsigned char bytes[8];
};

int main()
{
  using map_t = cudax::cuco::dynamic_map<byte8, cuda::std::uint8_t>;
  // expected-error {{"The size of a key-value pair must be a power of two"}}
  static_assert(sizeof(map_t) > 0);
  return 0;
}
