// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// [block-merge-global-example]
#include <cub/block/block_merge.cuh>
#include <cub/block/block_store.cuh>

// Each tile contains sixteen consecutive sorted runs of 32 keys in global memory.
__global__ void merge_global_runs(const int* input, int* output)
{
  using Merge = cub::BlockMerge<int, 128, 4, 16>;
  __shared__ Merge::TempStorage storage;
  __shared__ Merge::InputStorage staging;
  __shared__ int offsets[17];

  const int tid  = static_cast<int>(threadIdx.x);
  const int base = static_cast<int>(blockIdx.x) * 512;
  if (tid <= 16)
  {
    offsets[tid] = tid * 32;
  }
  ::__syncthreads();

  int items[4];
  Merge{storage, staging}.Merge(input + base, offsets, 16, items);
  ::__syncthreads(); // Before reusing shared storage.

  cub::StoreDirectBlocked(tid, output + base, items);
}
// [block-merge-global-example]

// [block-merge-example]
#include <cub/block/block_merge.cuh>
#include <cub/block/block_store.cuh>

// Each tile contains sixteen consecutive sorted runs of 32 keys.
__global__ void merge_sorted_runs(const int* input, int* output)
{
  using Merge = cub::BlockMerge<int, 128, 4, 16>;
  __shared__ Merge::TempStorage storage;
  __shared__ int keys[(128 * 4) + 1];
  __shared__ int offsets[17];

  const int tid  = static_cast<int>(threadIdx.x);
  const int base = static_cast<int>(blockIdx.x) * 512;

  for (int i = tid; i < 512; i += 128)
  {
    keys[i] = input[base + i];
  }
  if (tid <= 16)
  {
    offsets[tid] = tid * 32;
  }
  if (tid == 0)
  {
    keys[512] = 0; // Initialize the extra readable slot after the live keys.
  }
  ::__syncthreads();

  int items[4];
  Merge{storage}.Merge(keys, offsets, 16, items);
  ::__syncthreads(); // Before reusing shared storage.

  // Thread t owns merged ranks [t * 4, (t + 1) * 4).
  cub::StoreDirectBlocked(tid, output + base, items);
}
// [block-merge-example]

#include <cub/detail/null_type.cuh>
#include <cub/detail/uninitialized.cuh>

#include <thrust/detail/raw_pointer_cast.h>

#include <cuda/memory>
#include <cuda/std/algorithm>
#include <cuda/std/type_traits>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>

#include <cuda_runtime_api.h>

#include "cub_test_macros.h"
#include <c2h/generators.h>
#include <c2h/vector.h>

CUB_TEST("BlockMerge API example", "[block][merge][api]", CUB_SMALL)
{
  constexpr int tiles     = 3;
  constexpr int count     = 512;
  const bool global_input = GENERATE(false, true);
  c2h::device_vector<int> input(tiles * count, thrust::no_init);
  c2h::gen(C2H_SEED(2), input, -31, 31);
  c2h::host_vector<int> sorted_runs = input;

  for (int run = 0; run < tiles * 16; ++run)
  {
    std::sort(sorted_runs.begin() + run * 32, sorted_runs.begin() + (run + 1) * 32);
  }
  input = sorted_runs;

  c2h::host_vector<int> expected = sorted_runs;

  for (int tile = 0; tile < tiles; ++tile)
  {
    std::sort(expected.begin() + tile * count, expected.begin() + (tile + 1) * count);
  }
  c2h::device_vector<int> output(input.size(), thrust::no_init);

  if (global_input)
  {
    merge_global_runs<<<tiles, 128>>>(thrust::raw_pointer_cast(input.data()), thrust::raw_pointer_cast(output.data()));
  }
  else
  {
    merge_sorted_runs<<<tiles, 128>>>(thrust::raw_pointer_cast(input.data()), thrust::raw_pointer_cast(output.data()));
  }
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  REQUIRE(expected == output);
  REQUIRE(sorted_runs == input);
}

// No global key allocation or readable slack element is required for an empty input.
template <cub::BlockMergeAlgorithm Algorithm>
_CCCL_KERNEL_ATTRIBUTES void merge_empty_global(int* output, bool shared_output)
{
  using Merge = cub::BlockMerge<int, 32, 1, 2, Algorithm>;
  __shared__ typename Merge::TempStorage storage;
  __shared__ typename Merge::InputStorage staging;
  __shared__ int offsets[3];
  if (threadIdx.x < 3)
  {
    offsets[threadIdx.x] = 0;
  }
  ::__syncthreads();

  const int* input = nullptr;
  int item[1];
  if (shared_output)
  {
    const int* result   = Merge{storage, staging}.MergeToShared(input, offsets, 2);
    output[threadIdx.x] = cuda::device::is_address_from(result, cuda::device::address_space::shared);
  }
  else
  {
    Merge{storage, staging}.Merge(input, offsets, 2, item);
    output[threadIdx.x] = item[0];
  }
}

CUB_TEST("BlockMerge accepts empty global input without allocation",
         "[block][merge][api]",
         CUB_SMALL,
         c2h::enum_type_list<cub::BlockMergeAlgorithm,
                             cub::BlockMergeAlgorithm::PING_PONG,
                             cub::BlockMergeAlgorithm::REGISTER_STAGED>)
{
  constexpr auto algorithm = c2h::get<0, TestType>::value;
  const bool shared_output = GENERATE(false, true);
  c2h::device_vector<int> output(32, thrust::no_init);
  merge_empty_global<algorithm><<<1, 32>>>(thrust::raw_pointer_cast(output.data()), shared_output);
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  const c2h::host_vector<int> expected(32, shared_output ? 1 : 0);
  REQUIRE(expected == output);
}

// A nontrivial copy operation detects assignment into scratch whose key lifetime has not begun.
struct lifetime_key
{
  static constexpr uint32_t cookie = 0x6d657267u;
  int value;
  int position;
  uint32_t live;

  __host__ __device__ lifetime_key()
      : value{}
      , position{}
      , live{cookie}
  {}
  __host__ __device__ lifetime_key(int v, int p)
      : value{v}
      , position{p}
      , live{cookie}
  {}
  __host__ __device__ lifetime_key(const lifetime_key& other)
      : value{other.value}
      , position{other.position}
      , live{cookie}
  {
    _CCCL_ASSERT(other.live == cookie, "Copy source must be a live key");
  }
  __host__ __device__ lifetime_key(lifetime_key&&)            = delete;
  __host__ __device__ lifetime_key& operator=(lifetime_key&&) = delete;
  __host__ __device__ lifetime_key& operator=(const lifetime_key& other)
  {
    _CCCL_ASSERT(live == cookie && other.live == cookie, "Assignment requires live keys");
    value    = other.value;
    position = other.position;
    return *this;
  }
  __host__ __device__ friend bool operator<(const lifetime_key& lhs, const lifetime_key& rhs)
  {
    _CCCL_ASSERT(lhs.live == cookie && rhs.live == cookie, "Comparison requires live keys");
    return lhs.value < rhs.value;
  }
};

static_assert(cuda::std::is_trivially_destructible_v<lifetime_key>);
static_assert(cuda::std::is_convertible_v<const lifetime_key&, lifetime_key>);
static_assert(cuda::std::is_copy_assignable_v<lifetime_key>);
static_assert(!cuda::std::is_move_constructible_v<lifetime_key>);
static_assert(!cuda::std::is_move_assignable_v<lifetime_key>);

template <cub::BlockMergeAlgorithm Algorithm>
_CCCL_KERNEL_ATTRIBUTES void merge_nontrivial_keys(
  unsigned char* global_storage,
  int* output,
  int runs,
  int total,
  bool global_input,
  bool const_input,
  bool shared_output)
{
  using Merge = cub::BlockMerge<lifetime_key, 32, 2, 8, Algorithm>;
  struct scratch_storage
  {
    typename Merge::TempStorage temporary;
    typename Merge::InputStorage staging;
  };
  __shared__ scratch_storage scratch;
  __shared__ cub::Uninitialized<lifetime_key[65]> shared_input;
  __shared__ int offsets[9];
  const int tid     = static_cast<int>(threadIdx.x);
  auto* const bytes = reinterpret_cast<unsigned char*>(&scratch);
  for (std::size_t index = threadIdx.x; index < sizeof(scratch); index += 32)
  {
    bytes[index] = 0;
  }
  if (tid <= runs)
  {
    offsets[tid] = (total * tid) / runs;
  }
  ::__syncthreads();

  lifetime_key* const keys = global_input ? reinterpret_cast<lifetime_key*>(global_storage) : shared_input.Alias();
  for (int index = tid; index < total; index += 32)
  {
    const auto run = cuda::std::upper_bound(offsets, offsets + runs, index) - offsets - 1;
    ::new (static_cast<void*>(keys + index)) lifetime_key{(index - offsets[run]) / 2, index};
  }
  if (tid == 0)
  {
    ::new (static_cast<void*>(keys + total)) lifetime_key{};
  }
  ::__syncthreads();

  for (int iteration = 0; iteration < 2; ++iteration)
  {
    lifetime_key items[2];
    const lifetime_key* merged = nullptr;
    auto merge = global_input || const_input ? Merge{scratch.temporary, scratch.staging} : Merge{scratch.temporary};
    if (shared_output)
    {
      merged = const_input ? merge.MergeToShared(static_cast<const lifetime_key*>(keys), offsets, runs)
                           : merge.MergeToShared(keys, offsets, runs);
    }
    else if (const_input)
    {
      merge.Merge(static_cast<const lifetime_key*>(keys), offsets, runs, items);
    }
    else
    {
      merge.Merge(keys, offsets, runs, items);
    }
    for (int item = 0; item < 2; ++item)
    {
      const int rank = (tid * 2) + item;
      output[(iteration * 128) + (rank * 2)] =
        shared_output ? (rank < total ? merged[rank].value : 0) : items[item].value;
      output[(iteration * 128) + (rank * 2) + 1] =
        shared_output ? (rank < total ? merged[rank].position : 0) : items[item].position;
    }
    ::__syncthreads(); // All readers finish before the next call reuses the input or temporary storage.
  }
}

CUB_TEST("BlockMerge starts nontrivial key lifetimes in raw scratch",
         "[block][merge][api][lifetime]",
         CUB_SMALL,
         c2h::enum_type_list<cub::BlockMergeAlgorithm,
                             cub::BlockMergeAlgorithm::PING_PONG,
                             cub::BlockMergeAlgorithm::REGISTER_STAGED>)
{
  constexpr auto algorithm = c2h::get<0, TestType>::value;
  const int runs           = GENERATE(1, 2, 3, 4, 7, 8);
  const int total          = GENERATE(0, 1, 37, 64);
  const bool global_input  = GENERATE(false, true);
  const bool const_input   = GENERATE(false, true);
  const bool shared_output = GENERATE(false, true);
  c2h::host_vector<std::pair<int, int>> keys(total);
  for (int run = 0; run < runs; ++run)
  {
    const int begin = (total * run) / runs;
    const int end   = (total * (run + 1)) / runs;
    for (int index = begin; index < end; ++index)
    {
      keys[index] = {(index - begin) / 2, index};
    }
  }
  std::stable_sort(keys.begin(), keys.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.first < rhs.first;
  });
  c2h::host_vector<int> expected(256, 0);
  for (int index = 0; index < total; ++index)
  {
    expected[index * 2]             = keys[index].first;
    expected[(index * 2) + 1]       = keys[index].second;
    expected[128 + (index * 2)]     = keys[index].first;
    expected[128 + (index * 2) + 1] = keys[index].second;
  }
  c2h::device_vector<unsigned char> storage(65 * sizeof(lifetime_key), thrust::no_init);
  c2h::device_vector<int> actual(256, thrust::no_init);
  merge_nontrivial_keys<algorithm><<<1, 32>>>(
    thrust::raw_pointer_cast(storage.data()),
    thrust::raw_pointer_cast(actual.data()),
    runs,
    total,
    global_input,
    const_input,
    shared_output);
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  REQUIRE(expected == actual);
}

// The mutable input allocation contains only the valid prefix and its slack key, rather than a full tile.
template <cub::BlockMergeAlgorithm Algorithm>
_CCCL_KERNEL_ATTRIBUTES void merge_minimal_shared_input(int* output, int total, int runs, bool shared_output)
{
  using Merge                  = cub::BlockMerge<int, 32, 2, 4, Algorithm>;
  constexpr auto tile_bytes    = 65 * sizeof(int);
  constexpr auto scratch_bytes = Algorithm == cub::BlockMergeAlgorithm::PING_PONG ? tile_bytes : sizeof(cub::NullType);
  static_assert(sizeof(typename Merge::InputStorage) == tile_bytes);
  static_assert(sizeof(typename Merge::TempStorage) == scratch_bytes);
  static_assert(!cuda::std::is_same_v<typename Merge::TempStorage, typename Merge::InputStorage>);

  __shared__ typename Merge::TempStorage storage;
  __shared__ int keys[2];
  __shared__ int offsets[5];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 2)
  {
    keys[tid] = tid < total ? 7 : 0;
  }
  if (tid < 5)
  {
    offsets[tid] = tid <= runs ? (total * tid) / runs : -1;
  }
  ::__syncthreads();

  int items[2]{};
  if (shared_output)
  {
    const int* merged = Merge{storage}.MergeToShared(keys, offsets, runs);
    if (tid == 0 && total != 0)
    {
      items[0] = merged[0];
    }
  }
  else
  {
    Merge{storage}.Merge(keys, offsets, runs, items);
  }
  output[tid * 2]       = items[0];
  output[(tid * 2) + 1] = items[1];
  if (tid < 5)
  {
    output[64 + tid] = offsets[tid];
  }
}

CUB_TEST("BlockMerge supports minimal mutable shared allocations",
         "[block][merge][api][partial-tile]",
         CUB_SMALL,
         c2h::enum_type_list<cub::BlockMergeAlgorithm,
                             cub::BlockMergeAlgorithm::PING_PONG,
                             cub::BlockMergeAlgorithm::REGISTER_STAGED>)
{
  constexpr auto algorithm = c2h::get<0, TestType>::value;
  const int total          = GENERATE(0, 1);
  const int runs           = GENERATE(1, 2, 3, 4);
  const bool shared_output = GENERATE(false, true);
  c2h::device_vector<int> output(69, thrust::no_init);
  merge_minimal_shared_input<algorithm><<<1, 32>>>(thrust::raw_pointer_cast(output.data()), total, runs, shared_output);
  REQUIRE_CUDART(cudaPeekAtLastError());
  REQUIRE_CUDART(cudaDeviceSynchronize());
  c2h::host_vector<int> expected(69, 0);
  for (int run = 0; run < 5; ++run)
  {
    expected[64 + run] = run <= runs ? (total * run) / runs : -1;
  }
  if (total != 0)
  {
    expected[0] = 7;
  }
  REQUIRE(expected == output);
}
