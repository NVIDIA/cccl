// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Subtract from each reading the one before it, in each of two tiles, flag
// where the runs of equal readings begin and end, and flag a tile of 32
// readings.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>

#include <cuda_runtime.h>

// tile-adjacent_discontinuity-kernel-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;
constexpr int tile_count = 2;
constexpr int size       = tile_count * tile_items;

__tile_global__ void differences_kernel(const int* readings, int* changes)
{
  auto readings_span = ct::tensor_span{readings, ct::shape<size>{}};
  auto changes_span  = ct::tensor_span{changes, ct::shape<size>{}};
  auto input         = ct::partition_view{readings_span, ct::shape<tile_items>{}};
  auto output        = ct::partition_view{changes_span, ct::shape<tile_items>{}};

  const auto tile_index  = ct::bid().x;
  const auto values      = input.load(tile_index);
  const auto differences = coop::adjacent_difference_subtract_left(values);
  output.store(differences, tile_index);
}
// tile-adjacent_discontinuity-kernel-end

__tile_global__ void variants_kernel(const int* readings, int* right_out, int* heads_out, int* tails_out)
{
  auto readings_span = ct::tensor_span{readings, ct::shape<size>{}};
  auto right_span    = ct::tensor_span{right_out, ct::shape<size>{}};
  auto heads_span    = ct::tensor_span{heads_out, ct::shape<size>{}};
  auto tails_span    = ct::tensor_span{tails_out, ct::shape<size>{}};
  auto input         = ct::partition_view{readings_span, ct::shape<tile_items>{}};
  auto right_view    = ct::partition_view{right_span, ct::shape<tile_items>{}};
  auto heads_view    = ct::partition_view{heads_span, ct::shape<tile_items>{}};
  auto tails_view    = ct::partition_view{tails_span, ct::shape<tile_items>{}};

  const auto tile_index = ct::bid().x;
  const auto values     = input.load(tile_index);
  // tile-adjacent_discontinuity-calls-begin
  const auto right = coop::adjacent_difference_subtract_right(values);
  const auto heads = coop::discontinuity_flag_heads(values);
  const auto tails = coop::discontinuity_flag_tails(values);
  // tile-adjacent_discontinuity-calls-end
  right_view.store(right, tile_index);
  heads_view.store(heads, tile_index);
  tails_view.store(tails, tile_index);
}

__tile_global__ void run_ends_kernel(const int* readings, int* heads_out, int* tails_out)
{
  auto readings_span = ct::tensor_span{readings, ct::shape<size>{}};
  auto heads_span    = ct::tensor_span{heads_out, ct::shape<size>{}};
  auto tails_span    = ct::tensor_span{tails_out, ct::shape<size>{}};
  auto input         = ct::partition_view{readings_span, ct::shape<tile_items>{}};
  auto heads_view    = ct::partition_view{heads_span, ct::shape<tile_items>{}};
  auto tails_view    = ct::partition_view{tails_span, ct::shape<tile_items>{}};

  const auto tile_index = ct::bid().x;
  const auto values     = input.load(tile_index);
  // tile-adjacent_discontinuity-pair-begin
  const auto [heads, tails] = coop::discontinuity_flag_heads_and_tails(values);
  // tile-adjacent_discontinuity-pair-end
  heads_view.store(heads, tile_index);
  tails_view.store(tails, tile_index);
}

// tile-adjacent_discontinuity-small-begin
[[cutile::hint(0, num_worker_warps_per_cta = 1)]]
__tile_global__ void small_kernel(const int* readings, int* heads_out)
{
  auto readings_span = ct::tensor_span{readings, ct::shape<32>{}};
  auto heads_span    = ct::tensor_span{heads_out, ct::shape<32>{}};
  auto input         = ct::partition_view{readings_span, ct::shape<32>{}};
  auto output        = ct::partition_view{heads_span, ct::shape<32>{}};

  const auto values = input.load(0);
  const auto heads  = coop::discontinuity_flag_heads(values);
  output.store(heads, 0);
}
// tile-adjacent_discontinuity-small-end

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

int* allocate()
{
  int* data = nullptr;
  return check(cudaMallocManaged(&data, size * sizeof(int))) ? data : nullptr;
}

int main()
{
  int* readings   = allocate();
  int* changes    = allocate();
  int* right      = allocate();
  int* heads      = allocate();
  int* tails      = allocate();
  int* both_heads = allocate();
  int* both_tails = allocate();
  int* small      = allocate();
  if (!readings || !changes || !right || !heads || !tails || !both_heads || !both_tails || !small)
  {
    return EXIT_FAILURE;
  }
  // Two tiles of readings in runs of three: 10, 10, 10, 12, 12, 12, 14, ...
  // The run at positions 255 to 257 has one reading in the first tile and
  // two in the second.
  for (int i = 0; i < size; ++i)
  {
    readings[i] = 10 + (i / 3 * 7) % 5;
  }

  // One block for each tile.
  differences_kernel<<<tile_count, 1>>>(readings, changes);
  bool valid = launched();
  if (valid)
  {
    variants_kernel<<<tile_count, 1>>>(readings, right, heads, tails);
    valid = launched();
  }
  if (valid)
  {
    run_ends_kernel<<<tile_count, 1>>>(readings, both_heads, both_tails);
    valid = launched();
  }
  if (valid)
  {
    small_kernel<<<1, 1>>>(readings, small);
    valid = launched();
  }

  int runs[tile_count] = {};
  for (int i = 0; valid && i < size; ++i)
  {
    // Each tile on its own: its first position keeps its reading and begins
    // a run, also in the second tile, where the reading before it is the
    // same. Its last position keeps its reading and ends a run.
    const bool first         = i % tile_items == 0;
    const bool last          = i % tile_items == tile_items - 1;
    const int expected_left  = first ? readings[i] : readings[i] - readings[i - 1];
    const int expected_right = last ? readings[i] : readings[i] - readings[i + 1];
    const int expected_head  = first || readings[i] != readings[i - 1];
    const int expected_tail  = last || readings[i] != readings[i + 1];

    valid = changes[i] == expected_left && right[i] == expected_right;
    valid = valid && heads[i] == expected_head && tails[i] == expected_tail;
    // One call returns the same two sets of flags.
    valid = valid && both_heads[i] == expected_head && both_tails[i] == expected_tail;
    // The tile of 32 readings holds the first 32 of the first tile.
    valid = valid && (i >= 32 || small[i] == expected_head);
    runs[i / tile_items] += heads[i];
    if (!valid)
    {
      std::cerr << "a result is wrong at position " << i << '\n';
    }
  }
  if (valid)
  {
    std::cout << "PASS: differences begin";
    for (int tile = 0; tile < tile_count; ++tile)
    {
      const int* first = changes + tile * tile_items;
      std::cout << (tile == 0 ? " " : " and ");
      std::cout << first[0] << ' ' << first[1] << ' ' << first[2] << ' ' << first[3];
    }
    std::cout << ", runs " << runs[0] << " and " << runs[1] << '\n';
  }
  bool freed = check(cudaFree(readings)) && check(cudaFree(changes));
  freed      = check(cudaFree(right)) && check(cudaFree(heads)) && freed;
  freed      = check(cudaFree(tails)) && check(cudaFree(both_heads)) && freed;
  freed      = check(cudaFree(both_tails)) && check(cudaFree(small)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
