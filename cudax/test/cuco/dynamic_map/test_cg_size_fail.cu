// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a cooperative group size that does not divide the slots of a probe step is rejected. A probe
// step reads 16 slots of 8 bytes; 3 threads cannot share them.

#include <cuda/functional>
#include <cuda/std/functional>

#include <cuda/experimental/__cuco/dynamic_map.cuh>

namespace cudax = cuda::experimental;

int main()
{
  using map_t = cudax::cuco::dynamic_map<int, int, cuda::std::equal_to<int>, cuda::hash<int>, 3>;
  // expected-error {{"The cooperative group size must divide the number of slots that one probe step reads"}}
  static_assert(sizeof(map_t) > 0);
  return 0;
}
