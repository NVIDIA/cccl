// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Sort the keys of each tile, sort three other ways, rank the keys of a tile,
// and sort a tile of 32 keys.

#include <cuda/coop/tile.cuh>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>

#include <cuda_runtime.h>

// tile-radix_sort_rank-kernel-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;
constexpr int tile_count = 2;
constexpr int size       = tile_count * tile_items;

__tile_global__ void sort_kernel(const int* source, int* result)
{
  auto source_span = ct::tensor_span{source, ct::shape<size>{}};
  auto result_span = ct::tensor_span{result, ct::shape<size>{}};
  auto input       = ct::partition_view{source_span, ct::shape<tile_items>{}};
  auto output      = ct::partition_view{result_span, ct::shape<tile_items>{}};

  const auto tile_index = ct::bid().x;
  const auto keys       = input.load(tile_index);
  const auto ordered    = coop::radix_sort_keys(keys);
  output.store(ordered, tile_index);
}
// tile-radix_sort_rank-kernel-end

__tile_global__ void variants_kernel(const int* scores, const int* ids, const int* cells, int row_bit, int* results)
{
  auto scores_span  = ct::tensor_span{scores, ct::shape<tile_items>{}};
  auto ids_span     = ct::tensor_span{ids, ct::shape<tile_items>{}};
  auto cells_span   = ct::tensor_span{cells, ct::shape<tile_items>{}};
  auto results_span = ct::tensor_span{results, ct::shape<4 * tile_items>{}};
  auto keys_view    = ct::partition_view{scores_span, ct::shape<tile_items>{}};
  auto values_view  = ct::partition_view{ids_span, ct::shape<tile_items>{}};
  auto packed_view  = ct::partition_view{cells_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{results_span, ct::shape<tile_items>{}};

  const auto keys   = keys_view.load(0);
  const auto values = values_view.load(0);
  const auto packed = packed_view.load(0);
  // tile-radix_sort_rank-calls-begin
  const auto [best, best_ids] = coop::radix_sort_pairs(keys, values, cuda::std::greater<>{});
  const auto by_column        = coop::radix_sort_keys(packed, 0, 4);
  const auto by_row           = coop::radix_sort_keys(packed, row_bit, 32);
  // tile-radix_sort_rank-calls-end
  output.store(best, 0);
  output.store(best_ids, 1);
  output.store(by_column, 2);
  output.store(by_row, 3);
}

__tile_global__ void rank_kernel(const int* cells, int row_bit, int* ranks)
{
  auto cells_span = ct::tensor_span{cells, ct::shape<tile_items>{}};
  auto ranks_span = ct::tensor_span{ranks, ct::shape<2 * tile_items>{}};
  auto input      = ct::partition_view{cells_span, ct::shape<tile_items>{}};
  auto output     = ct::partition_view{ranks_span, ct::shape<tile_items>{}};

  const auto packed = input.load(0);
  // tile-radix_sort_rank-rank-begin
  const auto column_ranks = coop::radix_rank_keys(packed);
  const auto row_ranks    = coop::radix_rank_keys(packed, row_bit, coop::radix_rank_policy<4, true>{});
  // tile-radix_sort_rank-rank-end
  output.store(column_ranks, 0);
  output.store(row_ranks, 1);
}

// tile-radix_sort_rank-small-begin
[[cutile::hint(0, num_worker_warps_per_cta = 1)]]
__tile_global__ void small_kernel(const int* source, int* result)
{
  auto source_span = ct::tensor_span{source, ct::shape<32>{}};
  auto result_span = ct::tensor_span{result, ct::shape<32>{}};
  auto input       = ct::partition_view{source_span, ct::shape<32>{}};
  auto output      = ct::partition_view{result_span, ct::shape<32>{}};

  const auto keys    = input.load(0);
  const auto ordered = coop::radix_sort_keys(keys);
  output.store(ordered, 0);
}
// tile-radix_sort_rank-small-end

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

// The cells in the order of `before`. Cells that it does not order keep the
// order they have in the tile.
template <typename Before>
std::vector<int> sorted_by(const int* cells, Before before)
{
  std::vector<int> sorted(cells, cells + tile_items);
  std::stable_sort(sorted.begin(), sorted.end(), before);
  return sorted;
}

// For each cell, its position in `sorted`. Every cell is there once.
std::vector<int> positions_in(const std::vector<int>& sorted, const int* cells)
{
  std::vector<int> positions(tile_items);
  for (int i = 0; i < tile_items; ++i)
  {
    positions[i] = static_cast<int>(std::find(sorted.begin(), sorted.end(), cells[i]) - sorted.begin());
  }
  return positions;
}

void print_first(const char* name, const int* values)
{
  std::cout << name;
  for (int i = 0; i < 4; ++i)
  {
    std::cout << ' ' << values[i];
  }
}

int main()
{
  constexpr int row_bit = 4;
  int* keys             = allocate(size);
  int* ordered          = allocate(size);
  int* scores           = allocate(tile_items);
  int* ids              = allocate(tile_items);
  int* cells            = allocate(tile_items);
  int* results          = allocate(4 * tile_items);
  int* ranks            = allocate(2 * tile_items);
  int* small            = allocate(32);
  if (!keys || !ordered || !scores || !ids || !cells || !results || !ranks || !small)
  {
    return EXIT_FAILURE;
  }
  // Every key from -256 to 255 once, in a scattered order.
  for (int i = 0; i < size; ++i)
  {
    keys[i] = i * 73 % size - tile_items;
  }
  for (int i = 0; i < tile_items; ++i)
  {
    ids[i] = i;
    // Each score from 0 to 127 twice, at positions i and i + 128.
    scores[i] = i * 37 % 128;
    // Every cell of a grid of 16 rows and 16 columns once, in a scattered
    // order. A cell is row * 16 + column: bits 0 to 3 hold the column and
    // the bits from row_bit up hold the row.
    cells[i] = (i * 101 + 7) % tile_items;
  }

  sort_kernel<<<tile_count, 1>>>(keys, ordered);
  bool valid = launched();
  if (valid)
  {
    variants_kernel<<<1, 1>>>(scores, ids, cells, row_bit, results);
    valid = launched();
  }
  if (valid)
  {
    rank_kernel<<<1, 1>>>(cells, row_bit, ranks);
    valid = launched();
  }
  if (valid)
  {
    small_kernel<<<1, 1>>>(keys, small);
    valid = launched();
  }

  if (valid)
  {
    // Each tile is sorted on its own, with its negative keys first.
    std::vector<int> sorted(keys, keys + size);
    for (int tile = 0; tile < tile_count; ++tile)
    {
      std::sort(sorted.begin() + tile * tile_items, sorted.begin() + (tile + 1) * tile_items);
    }
    std::vector<int> small_sorted(keys, keys + 32);
    std::sort(small_sorted.begin(), small_sorted.end());

    // The largest score comes first. Of two equal scores, the one that comes
    // first in the tile stays first, and each id moves with its score.
    std::vector<int> order(tile_items);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [scores](int a, int b) {
      return scores[a] > scores[b];
    });
    std::vector<int> best(tile_items);
    for (int i = 0; i < tile_items; ++i)
    {
      best[i] = scores[order[i]];
    }

    // Cells of one column, or of one row, keep the order they have in the tile.
    const std::vector<int> by_column      = sorted_by(cells, [](int a, int b) {
      return a % 16 < b % 16;
    });
    const std::vector<int> by_row         = sorted_by(cells, [](int a, int b) {
      return a / 16 < b / 16;
    });
    const std::vector<int> last_row_first = sorted_by(cells, [](int a, int b) {
      return a / 16 > b / 16;
    });

    valid = same("ordered", ordered, sorted);
    valid = valid && same("best", results, best);
    valid = valid && same("best_ids", results + tile_items, order);
    valid = valid && same("by_column", results + 2 * tile_items, by_column);
    valid = valid && same("by_row", results + 3 * tile_items, by_row);
    // A rank is the position that a sort on the same bits gives the key.
    valid = valid && same("column_ranks", ranks, positions_in(by_column, cells));
    valid = valid && same("row_ranks", ranks + tile_items, positions_in(last_row_first, cells));
    valid = valid && same("small", small, small_sorted);
  }
  if (valid)
  {
    print_first("PASS: sorted begins", ordered);
    print_first(", best ids begin", results + tile_items);
    print_first(", by column begins", results + 2 * tile_items);
    print_first(", column ranks begin", ranks);
    std::cout << '\n';
  }
  bool freed = check(cudaFree(keys)) && check(cudaFree(ordered));
  freed      = check(cudaFree(scores)) && check(cudaFree(ids)) && freed;
  freed      = check(cudaFree(cells)) && check(cudaFree(results)) && freed;
  freed      = check(cudaFree(ranks)) && check(cudaFree(small)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
