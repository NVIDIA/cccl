// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shift each tile so its smallest value is zero, reduce a tile and the rows
// of a matrix four other ways, and repeat the shift with the minimum of
// cuda::tiles.

#include <cuda/coop/tile.cuh>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

// tile-reduce-kernel-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;
constexpr int tile_count = 2;
constexpr int size       = tile_count * tile_items;

__tile_global__ void shift_kernel(const int* source, int* shifted)
{
  auto source_span  = ct::tensor_span{source, ct::shape<size>{}};
  auto shifted_span = ct::tensor_span{shifted, ct::shape<size>{}};
  auto input        = ct::partition_view{source_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{shifted_span, ct::shape<tile_items>{}};

  const auto tile_index = ct::bid().x;
  const auto values     = input.load(tile_index);
  const auto minimum    = coop::reduce(values, cuda::minimum<>{});
  output.store(values - minimum, tile_index);
}
// tile-reduce-kernel-end

__tile_global__ void native_shift_kernel(const int* source, int* shifted)
{
  auto source_span  = ct::tensor_span{source, ct::shape<size>{}};
  auto shifted_span = ct::tensor_span{shifted, ct::shape<size>{}};
  auto input        = ct::partition_view{source_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{shifted_span, ct::shape<tile_items>{}};

  const auto tile_index = ct::bid().x;
  const auto values     = input.load(tile_index);
  // tile-reduce-native-begin
  output.store(values - ct::reduce_min<0>(values), tile_index);
  // tile-reduce-native-end
}

constexpr int rows    = 8;
constexpr int columns = 128;
constexpr int cells   = rows * columns;

// Store a tile of any shape at the start of an array.
template <typename T, typename Shape>
__tile__ void store_flat(ct::tile<T, Shape> value, T* output)
{
  using flat = ct::shape<ct::tile_size_v<ct::tile<T, Shape>>>;
  auto view  = ct::partition_view{ct::tensor_span{output, flat{}}, flat{}};
  view.store(ct::reshape(value, flat{}), 0);
}

__tile_global__ void
variants_kernel(const int* source, const int* table, int* totals, int* repeated_out, int* sums_out, int* shifted_out)
{
  auto source_span  = ct::tensor_span{source, ct::shape<tile_items>{}};
  auto table_span   = ct::tensor_span{table, ct::shape<cells>{}};
  const auto values = ct::partition_view{source_span, ct::shape<tile_items>{}}.load(0);
  const auto flat   = ct::partition_view{table_span, ct::shape<cells>{}}.load(0);
  const auto matrix = ct::reshape(flat, ct::shape<rows, columns>{});
  // tile-reduce-calls-begin
  const coop::reduce_policy<coop::reduce_algorithm::raking> raking{};
  const auto total       = coop::sum<0>(values);
  const auto repeated    = coop::sum(values);
  const auto row_sums    = coop::sum<1>(matrix, raking);
  const auto row_minimum = coop::reduce<1>(matrix, cuda::minimum<>{}, raking);
  // tile-reduce-calls-end
  store_flat(total, totals);
  store_flat(repeated, repeated_out);
  store_flat(row_sums, sums_out);
  store_flat(matrix - row_minimum, shifted_out);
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
  int* source      = allocate(size);
  int* shifted     = allocate(size);
  int* native      = allocate(size);
  int* table       = allocate(cells);
  int* totals      = allocate(2);
  int* repeated    = allocate(tile_items);
  int* row_sums    = allocate(rows);
  int* row_shifted = allocate(cells);
  if (!source || !shifted || !native || !table || !totals || !repeated || !row_sums || !row_shifted)
  {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < size; ++i)
  {
    source[i] = i - 19;
  }
  // The smallest value of row r is r.
  for (int i = 0; i < cells; ++i)
  {
    table[i] = i % 11 + i / columns;
  }
  // The total is one value: the store writes one position.
  totals[0] = totals[1] = -1;

  shift_kernel<<<tile_count, 1>>>(source, shifted);
  bool valid = launched();
  if (valid)
  {
    native_shift_kernel<<<tile_count, 1>>>(source, native);
    valid = launched();
  }
  if (valid)
  {
    variants_kernel<<<1, 1>>>(source, table, totals, repeated, row_sums, row_shifted);
    valid = launched();
  }

  int total = 0;
  if (valid)
  {
    std::vector<int> expected(size);
    for (int tile = 0; tile < tile_count; ++tile)
    {
      const int* first  = source + tile * tile_items;
      const int minimum = *std::min_element(first, first + tile_items);
      for (int i = 0; i < tile_items; ++i)
      {
        expected[tile * tile_items + i] = first[i] - minimum;
      }
    }
    for (int i = 0; i < tile_items; ++i)
    {
      total += source[i];
    }
    std::vector<int> sums(rows);
    std::vector<int> centered(cells);
    for (int row = 0; row < rows; ++row)
    {
      const int* first  = table + row * columns;
      const int minimum = *std::min_element(first, first + columns);
      for (int column = 0; column < columns; ++column)
      {
        sums[row] += first[column];
        centered[row * columns + column] = first[column] - minimum;
      }
    }
    valid = same("shifted", shifted, expected);
    valid = valid && same("native", native, expected);
    valid = valid && same("totals", totals, {total, -1});
    valid = valid && same("repeated", repeated, std::vector<int>(tile_items, total));
    valid = valid && same("row_sums", row_sums, sums);
    valid = valid && same("row_shifted", row_shifted, centered);
  }
  if (valid)
  {
    std::cout << "PASS: shifted begins";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << shifted[i];
    }
    std::cout << ", total " << total << ", row sums begin";
    for (int i = 0; i < 3; ++i)
    {
      std::cout << ' ' << row_sums[i];
    }
    std::cout << '\n';
  }
  bool freed = check(cudaFree(source)) && check(cudaFree(shifted));
  freed      = check(cudaFree(native)) && freed;
  freed      = check(cudaFree(table)) && check(cudaFree(totals)) && freed;
  freed      = check(cudaFree(repeated)) && check(cudaFree(row_sums)) && freed;
  freed      = check(cudaFree(row_shifted)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
