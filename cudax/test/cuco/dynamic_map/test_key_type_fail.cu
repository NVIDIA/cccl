// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a key type that is not bitwise comparable is rejected. `float` is not.

#include <cuda/experimental/__cuco/dynamic_map.cuh>

namespace cudax = cuda::experimental;

int main()
{
  using map_t = cudax::cuco::dynamic_map<float, int>;
  // expected-error {{"Key type must have unique object representations"}}
  static_assert(sizeof(map_t) > 0);
  return 0;
}
