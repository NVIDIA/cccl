// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Count the characters in each tile of a text, count two other ways, count a
// partly filled tile, and count a tile of 32 samples.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

// tile-histogram-kernel-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int tile_items = 256;
constexpr int tile_count = 2;
constexpr int size       = tile_count * tile_items;

__tile_global__ void counts_kernel(const unsigned char* text, int* counts_out)
{
  auto text_span   = ct::tensor_span{text, ct::shape<size>{}};
  auto counts_span = ct::tensor_span{counts_out, ct::shape<tile_count * 128>{}};
  auto input       = ct::partition_view{text_span, ct::shape<tile_items>{}};
  auto output      = ct::partition_view{counts_span, ct::shape<128>{}};

  const auto tile_index = ct::bid().x;
  const auto samples    = input.load(tile_index);
  const auto counts     = coop::histogram<128>(samples);
  output.store(counts, tile_index);
}
// tile-histogram-kernel-end

__tile_global__ void variants_kernel(const unsigned char* text, int* every_out, int* total_out)
{
  auto text_span  = ct::tensor_span{text, ct::shape<size>{}};
  auto every_span = ct::tensor_span{every_out, ct::shape<2 * 256>{}};
  auto total_span = ct::tensor_span{total_out, ct::shape<128>{}};
  auto input      = ct::partition_view{text_span, ct::shape<tile_items>{}};
  auto every      = ct::partition_view{every_span, ct::shape<256>{}};

  const auto first  = input.load(0);
  const auto second = input.load(1);
  // tile-histogram-calls-begin
  const auto every_byte  = coop::histogram_256(first);
  const auto same_counts = coop::histogram<256>(first);
  const auto total       = coop::histogram<128>(first) + coop::histogram<128>(second);
  // tile-histogram-calls-end
  every.store(every_byte, 0);
  every.store(same_counts, 1);
  ct::partition_view{total_span, ct::shape<128>{}}.store(total, 0);
}

constexpr int short_size = 456;

__tile_global__ void padded_kernel(const unsigned char* text, int* counts_out)
{
  auto text_span   = ct::tensor_span{text, ct::shape<short_size>{}};
  auto counts_span = ct::tensor_span{counts_out, ct::shape<tile_count * 128>{}};
  auto input       = ct::partition_view{text_span, ct::shape<tile_items>{}};
  auto output      = ct::partition_view{counts_span, ct::shape<128>{}};

  const auto tile_index = ct::bid().x;
  // tile-histogram-padded-begin
  const auto samples = input.load_masked(tile_index);
  const auto counts  = coop::histogram<128>(samples);
  // tile-histogram-padded-end
  output.store(counts, tile_index);
}

// tile-histogram-small-begin
[[cutile::hint(0, num_worker_warps_per_cta = 1)]]
__tile_global__ void small_kernel(const unsigned char* source, int* counts_out)
{
  auto source_span = ct::tensor_span{source, ct::shape<32>{}};
  auto counts_span = ct::tensor_span{counts_out, ct::shape<32>{}};
  auto input       = ct::partition_view{source_span, ct::shape<32>{}};
  auto output      = ct::partition_view{counts_span, ct::shape<32>{}};

  const auto samples = input.load(0);
  const auto counts  = coop::histogram<32>(samples);
  output.store(counts, 0);
}
// tile-histogram-small-end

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

template <typename T>
T* allocate(int items)
{
  T* data = nullptr;
  return check(cudaMallocManaged(&data, items * sizeof(T))) ? data : nullptr;
}

// How many of the samples equal each value below bins.
std::vector<int> counted(const unsigned char* samples, int items, int bins)
{
  std::vector<int> counts(bins);
  for (int i = 0; i < items; ++i)
  {
    if (samples[i] < bins)
    {
      ++counts[samples[i]];
    }
  }
  return counts;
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
  const char sentence[] = "the quick brown fox jumps over the lazy dog ";
  const int length      = sizeof(sentence) - 1;
  auto* text            = allocate<unsigned char>(size);
  auto* values          = allocate<unsigned char>(32);
  int* counts           = allocate<int>(tile_count * 128);
  // Two results of 256 counts: histogram_256, then histogram<256>.
  int* every_byte = allocate<int>(2 * 256);
  int* total      = allocate<int>(128);
  int* padded     = allocate<int>(tile_count * 128);
  int* small      = allocate<int>(64);
  if (!text || !values || !counts || !every_byte || !total || !padded || !small)
  {
    return EXIT_FAILURE;
  }
  // 512 characters, two tiles. The code of every character is below 128.
  for (int i = 0; i < size; ++i)
  {
    text[i] = static_cast<unsigned char>(sentence[i % length]);
  }
  for (int i = 0; i < 32; ++i)
  {
    values[i] = static_cast<unsigned char>(i * i % 32);
  }
  values[31] = 255;
  // The 32 counts sit at the front of a longer array, and the kernel must
  // leave the rest of it alone.
  for (int i = 32; i < 64; ++i)
  {
    small[i] = -1;
  }

  counts_kernel<<<tile_count, 1>>>(text, counts);
  bool valid = launched();
  if (valid)
  {
    variants_kernel<<<1, 1>>>(text, every_byte, total);
    valid = launched();
  }
  if (valid)
  {
    // 456 characters: the second tile holds 200 of them and 56 zeros.
    padded_kernel<<<tile_count, 1>>>(text, padded);
    valid = launched();
  }
  if (valid)
  {
    small_kernel<<<1, 1>>>(values, small);
    valid = launched();
  }

  if (valid)
  {
    // Each tile has its own 128 counts.
    valid = same("counts", counts, counted(text, tile_items, 128));
    valid = valid && same("counts", counts + 128, counted(text + tile_items, tile_items, 128));
    valid = valid && same("every_byte", every_byte, counted(text, tile_items, 256));
    valid = valid && same("same_counts", every_byte + 256, counted(text, tile_items, 256));
    valid = valid && same("total", total, counted(text, size, 128));
    // The text holds no zero, so bin 0 counts the padding and nothing else.
    std::vector<int> expected = counted(text + tile_items, short_size - tile_items, 128);
    valid                     = valid && expected[0] == 0;
    expected[0]               = size - short_size;
    valid                     = valid && same("padded", padded, counted(text, tile_items, 128));
    valid                     = valid && same("padded", padded + 128, expected);
    valid                     = valid && same("small", small, counted(values, 32, 32));
    valid                     = valid && same("small", small + 32, std::vector<int>(32, -1));
  }
  if (valid)
  {
    std::cout << "PASS: e occurs " << counts['e'] << " and " << counts[128 + 'e'] << " times, " << total['e']
              << " in both tiles, " << padded[128] << " padded positions, small counts begin";
    for (int i = 0; i < 5; ++i)
    {
      std::cout << ' ' << small[i];
    }
    std::cout << '\n';
  }
  bool freed = check(cudaFree(text)) && check(cudaFree(values));
  freed      = check(cudaFree(counts)) && check(cudaFree(every_byte)) && freed;
  freed      = check(cudaFree(total)) && check(cudaFree(padded)) && freed;
  freed      = check(cudaFree(small)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
