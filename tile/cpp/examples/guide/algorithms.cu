// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Scan and reduce a tile with an algorithm named in each call, and check that
// the results equal those of the default algorithms.

#include <cuda/coop/tile.cuh>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;

// Store a tile of any shape at the start of an array.
template <typename T, typename Shape>
__tile__ void store_flat(ct::tile<T, Shape> value, T* output)
{
  using flat = ct::shape<ct::tile_size_v<ct::tile<T, Shape>>>;
  auto view  = ct::partition_view{ct::tensor_span{output, flat{}}, flat{}};
  view.store(ct::reshape(value, flat{}), 0);
}

__tile_global__ void algorithms_kernel(const int* source, int first, int* scans, int* total_out, int* largest_out)
{
  auto source_span  = ct::tensor_span{source, ct::shape<tile_items>{}};
  const auto values = ct::partition_view{source_span, ct::shape<tile_items>{}}.load(0);
  // tile-compose-algorithms-begin
  const coop::scan_policy<coop::scan_algorithm::warp_scans> warp_scans{};
  const coop::scan_policy<coop::scan_algorithm::raking_memoize> memoize{};
  const coop::reduce_policy<coop::reduce_algorithm::raking> raking{};
  const coop::reduce_policy<coop::reduce_algorithm::raking_commutative_only> commutative{};

  const auto sums     = coop::exclusive_sum(values, warp_scans);
  const auto products = coop::exclusive_scan(values, cuda::std::multiplies<>{}, first, memoize);
  const auto total    = coop::sum<0>(values, raking);
  const auto largest  = coop::reduce<0>(values, cuda::maximum<>{}, commutative);
  // tile-compose-algorithms-end
  store_flat(sums, scans);
  store_flat(products, scans + tile_items);
  store_flat(total, total_out);
  store_flat(largest, largest_out);
}

__tile_global__ void defaults_kernel(const int* source, int first, int* scans, int* total_out, int* largest_out)
{
  auto source_span    = ct::tensor_span{source, ct::shape<tile_items>{}};
  const auto values   = ct::partition_view{source_span, ct::shape<tile_items>{}}.load(0);
  const auto sums     = coop::exclusive_sum(values);
  const auto products = coop::exclusive_scan(values, cuda::std::multiplies<>{}, first);
  const auto total    = coop::sum<0>(values);
  const auto largest  = coop::reduce<0>(values, cuda::maximum<>{});
  store_flat(sums, scans);
  store_flat(products, scans + tile_items);
  store_flat(total, total_out);
  store_flat(largest, largest_out);
}

bool check(cudaError_t status)
{
  if (status != cudaSuccess)
  {
    std::cerr << cudaGetErrorString(status) << '\n';
    return false;
  }
  return true;
}

bool launched()
{
  return check(cudaGetLastError()) && check(cudaDeviceSynchronize());
}

int* allocate(int items)
{
  int* data = nullptr;
  return check(cudaMallocManaged(&data, items * sizeof(int))) ? data : nullptr;
}

bool same(const char* name, const int* actual, const std::vector<int>& expected)
{
  for (std::size_t i = 0; i < expected.size(); ++i)
  {
    if (actual[i] != expected[i])
    {
      std::cerr << name << "[" << i << "]: expected " << expected[i] << '\n';
      return false;
    }
  }
  return true;
}

int main()
{
  constexpr int first = 7;
  int* source         = allocate(tile_items);
  int* scans          = allocate(2 * tile_items);
  int* total          = allocate(2);
  int* largest        = allocate(2);
  int* default_scans  = allocate(2 * tile_items);
  int* default_total  = allocate(2);
  int* default_large  = allocate(2);
  if (!source || !scans || !total || !largest || !default_scans || !default_total || !default_large)
  {
    return EXIT_FAILURE;
  }
  // Every value is 1 or -1, so a product that starts at 7 stays at 7 or -7.
  for (int i = 0; i < tile_items; ++i)
  {
    source[i] = i % 3 == 0 ? -1 : 1;
  }
  // Each reduction is one value: its store writes one position.
  total[0] = total[1] = largest[0] = largest[1] = -1;
  default_total[0] = default_total[1] = default_large[0] = default_large[1] = -1;

  algorithms_kernel<<<1, 1>>>(source, first, scans, total, largest);
  bool valid = launched();
  if (valid)
  {
    defaults_kernel<<<1, 1>>>(source, first, default_scans, default_total, default_large);
    valid = launched();
  }

  if (valid)
  {
    std::vector<int> expected(2 * tile_items);
    int sum     = 0;
    int product = first;
    for (int i = 0; i < tile_items; ++i)
    {
      expected[i]              = sum;
      expected[tile_items + i] = product;
      sum += source[i];
      product *= source[i];
    }
    const std::vector<int> one_sum{sum, -1};
    const std::vector<int> one_maximum{*std::max_element(source, source + tile_items), -1};
    valid = same("scans", scans, expected) && same("default scans", default_scans, expected);
    valid = valid && same("total", total, one_sum) && same("default total", default_total, one_sum);
    valid = valid && same("largest", largest, one_maximum) && same("default largest", default_large, one_maximum);
  }
  if (valid)
  {
    std::cout << "PASS: sums begin";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << scans[i];
    }
    std::cout << ", products begin";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << scans[tile_items + i];
    }
    std::cout << ", total " << total[0] << ", largest " << largest[0] << '\n';
  }
  bool freed = check(cudaFree(source)) && check(cudaFree(scans));
  freed      = check(cudaFree(total)) && check(cudaFree(largest)) && freed;
  freed      = check(cudaFree(default_scans)) && check(cudaFree(default_total)) && freed;
  freed      = check(cudaFree(default_large)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
