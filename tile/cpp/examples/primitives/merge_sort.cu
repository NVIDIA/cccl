// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Sort the scores of each tile with their ids, sort scores alone in both
// directions, then sort the first scores of a tile.

#include <cuda/coop/tile.cuh>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

// tile-merge_sort-kernel-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;
constexpr int tile_count = 2;
constexpr int size       = tile_count * tile_items;

__tile_global__ void sort_kernel(const int* scores, const int* ids, int* sorted_scores, int* sorted_ids)
{
  auto scores_span        = ct::tensor_span{scores, ct::shape<size>{}};
  auto ids_span           = ct::tensor_span{ids, ct::shape<size>{}};
  auto sorted_scores_span = ct::tensor_span{sorted_scores, ct::shape<size>{}};
  auto sorted_ids_span    = ct::tensor_span{sorted_ids, ct::shape<size>{}};
  auto keys_view          = ct::partition_view{scores_span, ct::shape<tile_items>{}};
  auto values_view        = ct::partition_view{ids_span, ct::shape<tile_items>{}};
  auto keys_output        = ct::partition_view{sorted_scores_span, ct::shape<tile_items>{}};
  auto values_output      = ct::partition_view{sorted_ids_span, ct::shape<tile_items>{}};

  const auto tile_index                     = ct::bid().x;
  const auto keys                           = keys_view.load(tile_index);
  const auto values                         = values_view.load(tile_index);
  const auto [ordered_keys, ordered_values] = coop::merge_sort_pairs(keys, values);
  keys_output.store(ordered_keys, tile_index);
  values_output.store(ordered_values, tile_index);
}
// tile-merge_sort-kernel-end

// Store one tile at the start of an array.
__tile__ void store_first(ct::tile<int, ct::shape<tile_items>> value, int* output)
{
  auto span = ct::tensor_span{output, ct::shape<tile_items>{}};
  auto view = ct::partition_view{span, ct::shape<tile_items>{}};
  view.store(value, 0);
}

__tile_global__ void variants_kernel(const int* scores, int* smallest_first_out, int* largest_first_out)
{
  auto scores_span = ct::tensor_span{scores, ct::shape<tile_items>{}};
  const auto keys  = ct::partition_view{scores_span, ct::shape<tile_items>{}}.load(0);
  // tile-merge_sort-calls-begin
  const auto smallest_first = coop::merge_sort_keys(keys);
  const auto largest_first  = coop::merge_sort_keys(keys, cuda::std::greater<>{});
  // tile-merge_sort-calls-end
  store_first(smallest_first, smallest_first_out);
  store_first(largest_first, largest_first_out);
}

__tile_global__ void
partial_kernel(const int* scores, const int* ids, int count, int* first_out, int* ranked_out, int* ranked_ids_out)
{
  auto scores_span  = ct::tensor_span{scores, ct::shape<tile_items>{}};
  auto ids_span     = ct::tensor_span{ids, ct::shape<tile_items>{}};
  const auto keys   = ct::partition_view{scores_span, ct::shape<tile_items>{}}.load(0);
  const auto values = ct::partition_view{ids_span, ct::shape<tile_items>{}}.load(0);
  // tile-merge_sort-partial-begin
  const auto first                = coop::merge_sort_keys(keys, count, 2147483647);
  const auto [ranked, ranked_ids] = coop::merge_sort_pairs(keys, values, cuda::std::greater<>{}, count, -1);
  // tile-merge_sort-partial-end
  store_first(first, first_out);
  store_first(ranked, ranked_out);
  store_first(ranked_ids, ranked_ids_out);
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
  constexpr int count = 193;
  int* scores         = allocate(size);
  int* ids            = allocate(size);
  int* sorted_scores  = allocate(size);
  int* sorted_ids     = allocate(size);
  int* smallest_first = allocate(tile_items);
  int* largest_first  = allocate(tile_items);
  int* first          = allocate(tile_items);
  int* ranked         = allocate(tile_items);
  int* ranked_ids     = allocate(tile_items);
  if (!scores || !ids || !sorted_scores || !sorted_ids || !smallest_first || !largest_first || !first || !ranked
      || !ranked_ids)
  {
    return EXIT_FAILURE;
  }
  // Every score from 0 to 511 once, in a scattered order.
  for (int i = 0; i < size; ++i)
  {
    ids[i]    = i;
    scores[i] = i * 73 % size;
  }

  sort_kernel<<<tile_count, 1>>>(scores, ids, sorted_scores, sorted_ids);
  bool valid = launched();
  if (valid)
  {
    variants_kernel<<<1, 1>>>(scores, smallest_first, largest_first);
    valid = launched();
  }
  if (valid)
  {
    partial_kernel<<<1, 1>>>(scores, ids, count, first, ranked, ranked_ids);
    valid = launched();
  }

  if (valid)
  {
    // Each tile is sorted on its own, and each score keeps its id.
    std::vector<int> expected(scores, scores + size);
    std::vector<int> id_of(size);
    for (int tile = 0; tile < tile_count; ++tile)
    {
      std::sort(expected.begin() + tile * tile_items, expected.begin() + (tile + 1) * tile_items);
    }
    for (int i = 0; i < size; ++i)
    {
      id_of[scores[i]] = i;
    }
    std::vector<int> expected_ids(size);
    for (int i = 0; i < size; ++i)
    {
      expected_ids[i] = id_of[expected[i]];
    }
    const std::vector<int> ascending(expected.begin(), expected.begin() + tile_items);
    const std::vector<int> descending(ascending.rbegin(), ascending.rend());

    // oob_default sorts last both times and fills the other 63 positions.
    std::vector<int> head(scores, scores + count);
    std::sort(head.begin(), head.end());
    std::vector<int> expected_first(tile_items, 2147483647);
    std::copy(head.begin(), head.end(), expected_first.begin());
    std::vector<int> expected_ranked(tile_items, -1);
    std::copy(head.rbegin(), head.rend(), expected_ranked.begin());
    // A position that valid_items leaves out has the value 0.
    std::vector<int> expected_ranked_ids(tile_items, 0);
    for (int i = 0; i < count; ++i)
    {
      expected_ranked_ids[i] = id_of[expected_ranked[i]];
    }

    valid = same("sorted_scores", sorted_scores, expected);
    valid = valid && same("sorted_ids", sorted_ids, expected_ids);
    valid = valid && same("smallest_first", smallest_first, ascending);
    valid = valid && same("largest_first", largest_first, descending);
    valid = valid && same("first", first, expected_first);
    valid = valid && same("ranked", ranked, expected_ranked);
    valid = valid && same("ranked_ids", ranked_ids, expected_ranked_ids);
  }
  if (valid)
  {
    std::cout << "PASS: sorted scores begin";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << sorted_scores[i];
    }
    std::cout << ", their ids";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << sorted_ids[i];
    }
    std::cout << ", the first " << count << " sorted end " << first[count - 2] << ' ' << first[count - 1] << " before "
              << first[count] << '\n';
  }
  bool freed = check(cudaFree(scores)) && check(cudaFree(ids));
  freed      = check(cudaFree(sorted_scores)) && check(cudaFree(sorted_ids)) && freed;
  freed      = check(cudaFree(smallest_first)) && check(cudaFree(largest_first)) && freed;
  freed      = check(cudaFree(first)) && check(cudaFree(ranked)) && freed;
  freed      = check(cudaFree(ranked_ids)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
