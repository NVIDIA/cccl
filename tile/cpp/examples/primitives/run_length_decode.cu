// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Decode 128 runs in windows of 256 values, one window in each block, decode
// one window two other ways, and decode a tile of 32 runs.

#include <cuda/coop/tile.cuh>

#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include <cuda_runtime.h>

// tile-run_length_decode-kernel-begin
namespace ct   = cuda::tiles;
namespace coop = cuda::coop::tile;

constexpr int runs    = 128;
constexpr int windows = 3;

__tile_global__ void decode_kernel(const int* values, const unsigned int* lengths, int* decoded)
{
  auto values_span  = ct::tensor_span{values, ct::shape<runs>{}};
  auto lengths_span = ct::tensor_span{lengths, ct::shape<runs>{}};
  auto decoded_span = ct::tensor_span{decoded, ct::shape<windows * 256>{}};
  auto values_view  = ct::partition_view{values_span, ct::shape<runs>{}};
  auto lengths_view = ct::partition_view{lengths_span, ct::shape<runs>{}};
  auto output       = ct::partition_view{decoded_span, ct::shape<256>{}};

  const auto run_values  = values_view.load(0);
  const auto run_lengths = lengths_view.load(0);
  const auto window      = ct::bid().x;
  const auto piece       = coop::run_length_decode<256>(run_values, run_lengths, window * 256);
  output.store(piece, window);
}
// tile-run_length_decode-kernel-end

__tile_global__ void variants_kernel(
  const int* values,
  const unsigned int* lengths,
  unsigned int start,
  int* first_out,
  int* tail_out,
  unsigned int* offsets_out)
{
  auto values_span  = ct::tensor_span{values, ct::shape<runs>{}};
  auto lengths_span = ct::tensor_span{lengths, ct::shape<runs>{}};
  auto first_span   = ct::tensor_span{first_out, ct::shape<256>{}};
  auto tail_span    = ct::tensor_span{tail_out, ct::shape<256>{}};
  auto offsets_span = ct::tensor_span{offsets_out, ct::shape<256>{}};
  auto values_view  = ct::partition_view{values_span, ct::shape<runs>{}};
  auto lengths_view = ct::partition_view{lengths_span, ct::shape<runs>{}};
  auto first_view   = ct::partition_view{first_span, ct::shape<256>{}};
  auto tail_view    = ct::partition_view{tail_span, ct::shape<256>{}};
  auto offsets_view = ct::partition_view{offsets_span, ct::shape<256>{}};

  const auto run_values  = values_view.load(0);
  const auto run_lengths = lengths_view.load(0);
  // tile-run_length_decode-calls-begin
  const auto first           = coop::run_length_decode<256>(run_values, run_lengths);
  const auto [tail, offsets] = coop::run_length_decode_with_offsets<256>(run_values, run_lengths, start);
  // tile-run_length_decode-calls-end
  first_view.store(first, 0);
  tail_view.store(tail, 0);
  offsets_view.store(offsets, 0);
}

// tile-run_length_decode-small-begin
[[cutile::hint(0, num_worker_warps_per_cta = 1)]]
__tile_global__ void small_kernel(const int* values, const unsigned int* lengths, int* decoded)
{
  auto values_span  = ct::tensor_span{values, ct::shape<32>{}};
  auto lengths_span = ct::tensor_span{lengths, ct::shape<32>{}};
  auto decoded_span = ct::tensor_span{decoded, ct::shape<64>{}};
  auto values_view  = ct::partition_view{values_span, ct::shape<32>{}};
  auto lengths_view = ct::partition_view{lengths_span, ct::shape<32>{}};
  auto output       = ct::partition_view{decoded_span, ct::shape<64>{}};

  const auto run_values  = values_view.load(0);
  const auto run_lengths = lengths_view.load(0);
  const auto piece       = coop::run_length_decode<64>(run_values, run_lengths);
  output.store(piece, 0);
}
// tile-run_length_decode-small-end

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

int main()
{
  constexpr unsigned int start = 500;
  int* values                  = allocate<int>(runs);
  unsigned int* lengths        = allocate<unsigned int>(runs);
  int* decoded                 = allocate<int>(windows * 256);
  int* first                   = allocate<int>(256);
  int* tail                    = allocate<int>(256);
  unsigned int* offsets        = allocate<unsigned int>(256);
  int* small                   = allocate<int>(64);
  if (!values || !lengths || !decoded || !first || !tail || !offsets || !small)
  {
    return EXIT_FAILURE;
  }
  // Run i holds the value i + 1. The first 120 runs have 1 to 9 items and
  // the last 8 have none, so the runs stand for 591 values.
  std::vector<int> sequence;
  // Where each value is in its own run, counted from 0.
  std::vector<unsigned int> within;
  for (int i = 0; i < runs; ++i)
  {
    values[i]  = i + 1;
    lengths[i] = i < 120 ? i % 9 + 1 : 0;
    for (unsigned int place = 0; place < lengths[i]; ++place)
    {
      sequence.push_back(values[i]);
      within.push_back(place);
    }
  }

  decode_kernel<<<windows, 1>>>(values, lengths, decoded);
  bool valid = launched();
  if (valid)
  {
    variants_kernel<<<1, 1>>>(values, lengths, start, first, tail, offsets);
    valid = launched();
  }
  if (valid)
  {
    small_kernel<<<1, 1>>>(values, lengths, small);
    valid = launched();
  }

  if (valid)
  {
    const int items = static_cast<int>(sequence.size());
    // Three blocks decode 768 positions: the 591 values, then zeros.
    for (int i = 0; i < windows * 256; ++i)
    {
      valid = valid && decoded[i] == (i < items ? sequence[i] : 0);
    }
    // 91 values are left from position 500 on. The other 165 positions hold
    // 0, with the largest unsigned int as their offset.
    constexpr unsigned int no_item = std::numeric_limits<unsigned int>::max();
    for (int i = 0; i < 256; ++i)
    {
      const int item  = static_cast<int>(start) + i;
      const bool held = item < items;
      valid           = valid && first[i] == sequence[i];
      valid           = valid && tail[i] == (held ? sequence[item] : 0);
      valid           = valid && offsets[i] == (held ? within[item] : no_item);
    }
    for (int i = 0; i < 64; ++i)
    {
      valid = valid && small[i] == sequence[i];
    }
    if (!valid)
    {
      std::cerr << "a decoded window is wrong\n";
    }
  }
  if (valid)
  {
    std::cout << "PASS: decoded begins";
    for (int i = 0; i < 6; ++i)
    {
      std::cout << ' ' << decoded[i];
    }
    std::cout << ", the window at " << start << " begins";
    for (int i = 0; i < 6; ++i)
    {
      std::cout << ' ' << tail[i];
    }
    std::cout << " with offsets";
    for (int i = 0; i < 6; ++i)
    {
      std::cout << ' ' << offsets[i];
    }
    std::cout << '\n';
  }
  bool freed = check(cudaFree(values)) && check(cudaFree(lengths));
  freed      = check(cudaFree(decoded)) && check(cudaFree(first)) && freed;
  freed      = check(cudaFree(tail)) && check(cudaFree(offsets)) && freed;
  freed      = check(cudaFree(small)) && freed;
  return freed && valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
