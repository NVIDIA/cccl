// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Regroup a tile of 256 values for 128 threads both ways and put it back,
// regroup it for 64 threads, and shift tiles of 128 and of 256 values.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>

#include <cuda_runtime.h>

// tile-exchange_shuffle-kernel-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;

__tile_global__ void regroup_kernel(const int* source, int* results)
{
  auto source_span  = ct::tensor_span{source, ct::shape<tile_items>{}};
  auto results_span = ct::tensor_span{results, ct::shape<2 * tile_items>{}};
  auto input        = ct::partition_view{source_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{results_span, ct::shape<tile_items>{}};

  const auto values  = input.load(0);
  const auto blocked = coop::exchange_striped_to_blocked(values, coop::exchange_policy<128>{});
  const auto striped = coop::exchange_blocked_to_striped(values, coop::exchange_policy<128>{});
  output.store(blocked, 0);
  output.store(striped, 1);
}
// tile-exchange_shuffle-kernel-end

// tile-exchange-kernel-begin
__tile_global__ void exchange_kernel(const int* source, int* results)
{
  auto source_span  = ct::tensor_span{source, ct::shape<tile_items>{}};
  auto results_span = ct::tensor_span{results, ct::shape<2 * tile_items>{}};
  auto input        = ct::partition_view{source_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{results_span, ct::shape<tile_items>{}};

  const coop::exchange_policy<128> width{};
  const auto values   = input.load(0);
  const auto blocked  = coop::exchange_striped_to_blocked(values, width);
  const auto restored = coop::exchange_blocked_to_striped(blocked, width);
  output.store(blocked, 0);
  output.store(restored, 1);
}
// tile-exchange-kernel-end

// tile-exchange_shuffle-width-begin
[[cutile::hint(0, num_worker_warps_per_cta = 2)]]
__tile_global__ void width_kernel(const int* source, int* results)
{
  auto source_span  = ct::tensor_span{source, ct::shape<tile_items>{}};
  auto results_span = ct::tensor_span{results, ct::shape<tile_items>{}};
  auto input        = ct::partition_view{source_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{results_span, ct::shape<tile_items>{}};

  const auto values  = input.load(0);
  const auto blocked = coop::exchange_striped_to_blocked(values, coop::exchange_policy<64>{});
  output.store(blocked, 0);
}
// tile-exchange_shuffle-width-end

__tile_global__ void shuffle_kernel(const int* source, int distance, int* results)
{
  auto source_span  = ct::tensor_span{source, ct::shape<tile_items>{}};
  auto results_span = ct::tensor_span{results, ct::shape<4 * 128>{}};
  auto input        = ct::partition_view{source_span, ct::shape<128>{}};
  auto output       = ct::partition_view{results_span, ct::shape<128>{}};

  const auto values = input.load(0);
  // tile-exchange_shuffle-calls-begin
  const auto previous  = coop::shuffle_up(values);
  const auto following = coop::shuffle_down(values);
  const auto shifted   = coop::shuffle_offset(values, 3);
  const auto rotated   = coop::shuffle_rotate(values, distance);
  // tile-exchange_shuffle-calls-end
  output.store(previous, 0);
  output.store(following, 1);
  output.store(shifted, 2);
  output.store(rotated, 3);
}

// tile-exchange_shuffle-long-begin
[[cutile::hint(0, num_worker_warps_per_cta = 8)]]
__tile_global__ void long_kernel(const int* source, int* results)
{
  auto source_span  = ct::tensor_span{source, ct::shape<tile_items>{}};
  auto results_span = ct::tensor_span{results, ct::shape<2 * tile_items>{}};
  auto input        = ct::partition_view{source_span, ct::shape<tile_items>{}};
  auto output       = ct::partition_view{results_span, ct::shape<tile_items>{}};

  const auto values  = input.load(0);
  const auto shifted = coop::shuffle_offset(values, -3);
  const auto rotated = coop::shuffle_rotate(values, 3);
  output.store(shifted, 0);
  output.store(rotated, 1);
}
// tile-exchange_shuffle-long-end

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

// Whether each of `count` results holds the source value that `from` names.
template <typename From>
bool holds(const int* results, int count, const int* source, From from)
{
  for (int i = 0; i < count; ++i)
  {
    if (results[i] != source[from(i)])
    {
      std::cerr << "position " << i << " is wrong\n";
      return false;
    }
  }
  return true;
}

int main()
{
  constexpr int distance = 2;
  int* source            = allocate(tile_items);
  int* regrouped         = allocate(2 * tile_items);
  int* returned          = allocate(2 * tile_items);
  int* narrow            = allocate(tile_items);
  int* moved             = allocate(4 * 128);
  int* longer            = allocate(2 * tile_items);
  if (!source || !regrouped || !returned || !narrow || !moved || !longer)
  {
    return EXIT_FAILURE;
  }
  for (int i = 0; i < tile_items; ++i)
  {
    source[i] = i;
  }

  regroup_kernel<<<1, 1>>>(source, regrouped);
  bool valid = launched();
  if (valid)
  {
    exchange_kernel<<<1, 1>>>(source, returned);
    valid = launched();
  }
  if (valid)
  {
    width_kernel<<<1, 1>>>(source, narrow);
    valid = launched();
  }
  if (valid)
  {
    shuffle_kernel<<<1, 1>>>(source, distance, moved);
    valid = launched();
  }
  if (valid)
  {
    long_kernel<<<1, 1>>>(source, longer);
    valid = launched();
  }

  const int* blocked = regrouped;
  const int* striped = regrouped + tile_items;
  const int* shifted = moved + 2 * 128;
  const int* rotated = moved + 3 * 128;
  // Thread t of 128 holds the items at positions t and t + 128.
  const auto paired = [](int i) {
    return i % 2 * 128 + i / 2;
  };
  valid = valid && holds(blocked, tile_items, source, paired);
  // The other way, the pair at 2t and 2t + 1 goes to t and t + 128.
  valid = valid && holds(striped, tile_items, source, [](int i) {
            return i % 128 * 2 + i / 128;
          });
  valid = valid && holds(returned, tile_items, source, paired);
  valid = valid && holds(returned + tile_items, tile_items, source, [](int i) {
            return i;
          });
  // Thread t of 64 holds positions t, t + 64, t + 128 and t + 192.
  valid = valid && holds(narrow, tile_items, source, [](int i) {
            return i % 4 * 64 + i / 4;
          });
  valid = valid && holds(moved, 128, source, [](int i) {
            return i == 0 ? 0 : i - 1;
          });
  valid = valid && holds(moved + 128, 128, source, [](int i) {
            return i == 127 ? 127 : i + 1;
          });
  // The last three positions have no value three after them.
  valid = valid && holds(shifted, 128, source, [](int i) {
            return i + 3 < 128 ? i + 3 : i;
          });
  valid = valid && holds(rotated, 128, source, [](int i) {
            return (i + distance) % 128;
          });
  valid = valid && holds(longer, tile_items, source, [](int i) {
            return i < 3 ? i : i - 3;
          });
  valid = valid && holds(longer + tile_items, tile_items, source, [](int i) {
            return (i + 3) % tile_items;
          });
  if (valid)
  {
    std::cout << "PASS: blocked begins";
    for (int i = 0; i < 6; ++i)
    {
      std::cout << ' ' << blocked[i];
    }
    std::cout << ", striped begins";
    for (int i = 0; i < 4; ++i)
    {
      std::cout << ' ' << striped[i];
    }
    std::cout << ", shifted ends";
    for (int i = 124; i < 128; ++i)
    {
      std::cout << ' ' << shifted[i];
    }
    std::cout << ", rotated ends";
    for (int i = 124; i < 128; ++i)
    {
      std::cout << ' ' << rotated[i];
    }
    std::cout << '\n';
  }
  bool freed = check(cudaFree(source)) && check(cudaFree(regrouped));
  freed      = check(cudaFree(returned)) && check(cudaFree(narrow)) && freed;
  freed      = check(cudaFree(moved)) && check(cudaFree(longer)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
