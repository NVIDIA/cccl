// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// %PARAM% TEST_ERR err 0:1:2

#include <cub/warp/warp_bitonic_sort.cuh>

#include <cuda/std/functional>

// Verifies that the keys-only Sort overloads of cub::detail::WarpBitonicSort are rejected at compile time if the class
// is instantiated with a value type. They have no values to hand to the sorting network.

__global__ void kernel(int* d_keys)
{
  using warp_sort_t = cub::detail::WarpBitonicSort<int, 1, 32, int>;
  __shared__ warp_sort_t::TempStorage temp_storage;

  int keys[1] = {d_keys[threadIdx.x]};
#if TEST_ERR == 0
  warp_sort_t{temp_storage}.Sort(keys, cuda::std::less<>{});
  // expected-error-0 {{"The keys-only overloads of Sort require ValueT to be NullType"}}
#elif TEST_ERR == 1
  warp_sort_t{temp_storage}.Sort(keys, cuda::std::less<>{}, 16, 2147483647);
  // expected-error-1 {{"The keys-only overloads of Sort require ValueT to be NullType"}}
#elif TEST_ERR == 2
  warp_sort_t{temp_storage}.Sort(keys, cuda::std::less<>{}, 16);
  // expected-error-2 {{"The keys-only overloads of Sort require ValueT to be NullType"}}
#endif
  d_keys[threadIdx.x] = keys[0];
}

int main()
{
  kernel<<<1, 32>>>(nullptr);
}
