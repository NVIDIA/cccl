// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Keep the 16 largest scores of a tile with their ids, select two other ways,
// then sort a selection.

#include <cuda/coop/tile.cuh>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

// tile-topk-kernel-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;

__tile_global__ void topk_kernel(const int* scores, const int* ids, int* best)
{
  auto scores_span = ct::tensor_span{scores, ct::shape<tile_items>{}};
  auto ids_span    = ct::tensor_span{ids, ct::shape<tile_items>{}};
  auto best_span   = ct::tensor_span{best, ct::shape<32>{}};
  auto keys_view   = ct::partition_view{scores_span, ct::shape<tile_items>{}};
  auto values_view = ct::partition_view{ids_span, ct::shape<tile_items>{}};
  auto output      = ct::partition_view{best_span, ct::shape<16>{}};

  const auto keys                   = keys_view.load(0);
  const auto values                 = values_view.load(0);
  const auto [top_keys, top_values] = coop::topk_max_pairs(keys, values, 16);
  const auto first_keys             = ct::extract(top_keys, ct::shape<16>{}, 0);
  const auto first_values           = ct::extract(top_values, ct::shape<16>{}, 0);
  output.store(first_keys, 0);
  output.store(first_values, 1);
}
// tile-topk-kernel-end

__tile_global__ void variants_kernel(const int* scores, int count, int* smallest_out, int* largest_out)
{
  auto scores_span   = ct::tensor_span{scores, ct::shape<tile_items>{}};
  auto smallest_span = ct::tensor_span{smallest_out, ct::shape<tile_items>{}};
  auto largest_span  = ct::tensor_span{largest_out, ct::shape<tile_items>{}};
  auto keys_view     = ct::partition_view{scores_span, ct::shape<tile_items>{}};
  auto smallest_view = ct::partition_view{smallest_span, ct::shape<tile_items>{}};
  auto largest_view  = ct::partition_view{largest_span, ct::shape<tile_items>{}};

  const auto keys = keys_view.load(0);
  // tile-topk-calls-begin
  const auto smallest         = coop::topk_min_keys(keys, 16);
  const auto largest_of_first = coop::topk_max_keys(keys, count, 193);
  // tile-topk-calls-end
  smallest_view.store(smallest, 0);
  largest_view.store(largest_of_first, 0);
}

__tile_global__ void ranked_kernel(const int* scores, int* ranked)
{
  auto scores_span = ct::tensor_span{scores, ct::shape<tile_items>{}};
  auto ranked_span = ct::tensor_span{ranked, ct::shape<16>{}};
  auto keys_view   = ct::partition_view{scores_span, ct::shape<tile_items>{}};
  auto output      = ct::partition_view{ranked_span, ct::shape<16>{}};

  const auto keys = keys_view.load(0);
  // tile-topk-sorted-begin
  const auto top     = coop::topk_max_keys(keys, 16);
  const auto ordered = coop::merge_sort_keys(top, cuda::std::greater<>{}, 16, -1);
  // tile-topk-sorted-end
  output.store(ct::extract(ordered, ct::shape<16>{}, 0), 0);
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

// The values of one result in ascending order. A selection has no order.
std::vector<int> sorted(const int* first, int count)
{
  std::vector<int> values(first, first + count);
  std::sort(values.begin(), values.end());
  return values;
}

int main()
{
  constexpr int count = 5;
  int* scores         = allocate(tile_items);
  int* ids            = allocate(tile_items);
  int* best           = allocate(32);
  int* smallest       = allocate(tile_items);
  int* largest        = allocate(tile_items);
  int* ranked         = allocate(16);
  if (!scores || !ids || !best || !smallest || !largest || !ranked)
  {
    return EXIT_FAILURE;
  }
  // Every score from 0 to 255 once, in a scattered order. The nine largest
  // are at positions 193 and later.
  for (int i = 0; i < tile_items; ++i)
  {
    ids[i]    = i;
    scores[i] = i * 183 % tile_items;
  }

  topk_kernel<<<1, 1>>>(scores, ids, best);
  bool valid = launched();
  if (valid)
  {
    variants_kernel<<<1, 1>>>(scores, count, smallest, largest);
    valid = launched();
  }
  if (valid)
  {
    ranked_kernel<<<1, 1>>>(scores, ranked);
    valid = launched();
  }

  std::vector<int> expected = sorted(scores, 193);
  expected.erase(expected.begin(), expected.end() - count);
  const int* best_scores         = best;
  const int* best_ids            = best + 16;
  const std::vector<int> ordered = valid ? sorted(best_scores, 16) : std::vector<int>{};
  if (valid)
  {
    // The 16 results come in no particular order, each with its own id.
    for (int i = 0; i < 16; ++i)
    {
      const int id = best_ids[i];
      valid        = valid && ordered[i] == 240 + i && id >= 0 && id < tile_items && scores[id] == best_scores[i];
      valid        = valid && sorted(smallest, 16)[i] == i;
      // The sorted selection is in order, largest first.
      valid = valid && ranked[i] == 255 - i;
    }
    valid = valid && sorted(largest, count) == expected;
    if (!valid)
    {
      std::cerr << "a selection is wrong\n";
    }
  }
  if (valid)
  {
    std::cout << "PASS: best begin";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << ordered[i];
    }
    std::cout << ", largest of the first 193";
    for (const int value : expected)
    {
      std::cout << ' ' << value;
    }
    std::cout << ", ranked begin " << ranked[0] << ' ' << ranked[1] << ' ' << ranked[2] << '\n';
  }
  bool freed = check(cudaFree(scores)) && check(cudaFree(ids));
  freed      = check(cudaFree(best)) && freed;
  freed      = check(cudaFree(smallest)) && check(cudaFree(largest)) && freed;
  freed      = check(cudaFree(ranked)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
