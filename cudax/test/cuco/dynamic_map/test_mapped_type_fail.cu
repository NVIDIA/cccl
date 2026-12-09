// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static error check: a mapped type that is not bitwise comparable is rejected. `float` is not, unless it is opted in
// with `CUDAX_CUCO_DECLARE_BITWISE_COMPARABLE`.

#include <cuda/experimental/__cuco/dynamic_map.cuh>

namespace cudax = cuda::experimental;

int main()
{
  using map_t = cudax::cuco::dynamic_map<int, float>;
  // expected-error {{"Mapped type must have unique object representations"}}
  static_assert(sizeof(map_t) > 0);
  return 0;
}
