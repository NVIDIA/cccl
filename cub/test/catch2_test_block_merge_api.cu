// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// [block-merge-global-example]
#include <cub/block/block_merge.cuh>

// Each tile contains sixteen consecutive sorted runs of 32 keys in global memory.
_CCCL_KERNEL_ATTRIBUTES void merge_global_runs(const int* input, int* output)
{
  using Merge = cub::BlockMerge<int, 128, 4, 16>;
  __shared__ Merge::TempStorage storage;
  __shared__ int offsets[17];

  const int tid  = static_cast<int>(threadIdx.x);
  const int base = static_cast<int>(blockIdx.x) * 512;
  if (tid <= 16)
  {
    offsets[tid] = tid * 32;
  }
  ::__syncthreads();

  int items[4];
  Merge{storage}.Merge(input + base, offsets, 16, items);
  ::__syncthreads(); // Before reusing shared storage.

  for (int i = 0; i < 4; ++i)
  {
    output[base + (tid * 4) + i] = items[i];
  }
}
// [block-merge-global-example]

// [block-merge-example]
#include <cub/block/block_merge.cuh>

// Each tile contains sixteen consecutive sorted runs of 32 keys.
_CCCL_KERNEL_ATTRIBUTES void merge_sorted_runs(const int* input, int* output)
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
  for (int i = 0; i < 4; ++i)
  {
    output[base + (tid * 4) + i] = items[i];
  }
}
// [block-merge-example]

#include <thrust/detail/raw_pointer_cast.h>

#include <cuda/memory>
#include <cuda/std/functional>

#include <nv/target>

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
  c2h::device_vector<int> input(tiles * count);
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
  c2h::device_vector<int> output(input.size());

  if (global_input)
  {
    merge_global_runs<<<tiles, 128>>>(thrust::raw_pointer_cast(input.data()), thrust::raw_pointer_cast(output.data()));
  }
  else
  {
    merge_sorted_runs<<<tiles, 128>>>(thrust::raw_pointer_cast(input.data()), thrust::raw_pointer_cast(output.data()));
  }
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(expected == output);
  REQUIRE(sorted_runs == input);
}

// No global key allocation or readable slack element is required for an empty input.
template <cub::BlockMergeAlgorithm Algorithm>
_CCCL_KERNEL_ATTRIBUTES void merge_empty_global(int* output, bool shared_output)
{
  using Merge = cub::BlockMerge<int, 32, 1, 2, Algorithm>;
  __shared__ typename Merge::TempStorage storage;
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
    const int* result   = Merge{storage}.MergeToShared(input, offsets, 2);
    output[threadIdx.x] = cuda::device::is_address_from(result, cuda::device::address_space::shared);
  }
  else
  {
    Merge{storage}.Merge(input, offsets, 2, item);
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
  c2h::device_vector<int> output(32, -1);
  merge_empty_global<algorithm><<<1, 32>>>(thrust::raw_pointer_cast(output.data()), shared_output);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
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
  int* references;

  __host__ __device__ void retain()
  {
    NV_IF_TARGET(NV_IS_DEVICE, (if (references != nullptr) { ::atomicAdd(references, 1); }))
  }
  __host__ __device__ void release()
  {
    NV_IF_TARGET(NV_IS_DEVICE, (if (references != nullptr) { ::atomicSub(references, 1); }))
  }

  __host__ __device__ lifetime_key()
      : value{}
      , position{}
      , live{cookie}
      , references{}
  {}
  __host__ __device__ lifetime_key(int v, int p, int* refs = nullptr)
      : value{v}
      , position{p}
      , live{cookie}
      , references{refs}
  {
    retain();
  }
  __host__ __device__ lifetime_key(const lifetime_key& other)
      : value{other.value}
      , position{other.position}
      , live{cookie}
      , references{other.references}
  {
    _CCCL_ASSERT(other.live == cookie, "Copy source must be a live key");
    retain();
  }
  __host__ __device__ lifetime_key& operator=(const lifetime_key& other)
  {
    _CCCL_ASSERT(live == cookie && other.live == cookie, "Assignment requires live keys");
    release();
    value      = other.value;
    position   = other.position;
    references = other.references;
    retain();
    return *this;
  }
  __host__ __device__ ~lifetime_key()
  {
    _CCCL_ASSERT(live == cookie, "Destruction requires a live key");
    release();
    live = 0;
  }
  __host__ __device__ friend bool operator<(const lifetime_key& lhs, const lifetime_key& rhs)
  {
    _CCCL_ASSERT(lhs.live == cookie && rhs.live == cookie, "Comparison requires live keys");
    return lhs.value < rhs.value;
  }
};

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
  using Merge       = cub::BlockMerge<lifetime_key, 32, 2, 8, Algorithm>;
  using key_storage = cub::detail::block_merge_storage<lifetime_key, 65>;
  __shared__ typename Merge::TempStorage temporary;
  __shared__ cub::Uninitialized<key_storage> shared_input;
  __shared__ int offsets[9];
  const int tid = static_cast<int>(threadIdx.x);
  auto* bytes   = reinterpret_cast<unsigned char*>(&temporary);
  for (std::size_t index = threadIdx.x; index < sizeof(temporary); index += 32)
  {
    bytes[index] = 0;
  }
  if (tid <= runs)
  {
    offsets[tid] = (total * tid) / runs;
  }
  ::__syncthreads();

  lifetime_key* keys = global_input ? reinterpret_cast<lifetime_key*>(global_storage) : shared_input.Alias().keys;
  for (int index = tid; index < total; index += 32)
  {
    int run = 0;
    while (run + 1 < runs && index >= offsets[run + 1])
    {
      ++run;
    }
    ::new (static_cast<void*>(keys + index)) lifetime_key{(index - offsets[run]) / 2, index};
  }
  if (tid == 0)
  {
    ::new (static_cast<void*>(keys + total)) lifetime_key{};
  }
  ::__syncthreads();

  lifetime_key items[2];
  const lifetime_key* merged = nullptr;
  Merge merge{temporary};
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
    const int rank         = (tid * 2) + item;
    output[rank * 2]       = shared_output ? (rank < total ? merged[rank].value : 0) : items[item].value;
    output[(rank * 2) + 1] = shared_output ? (rank < total ? merged[rank].position : 0) : items[item].position;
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
  c2h::host_vector<int> expected(128, 0);
  for (int index = 0; index < total; ++index)
  {
    expected[index * 2]       = keys[index].first;
    expected[(index * 2) + 1] = keys[index].second;
  }
  c2h::device_vector<unsigned char> storage(65 * sizeof(lifetime_key), 0);
  c2h::device_vector<int> actual(128, -1);
  merge_nontrivial_keys<algorithm><<<1, 32>>>(
    thrust::raw_pointer_cast(storage.data()),
    thrust::raw_pointer_cast(actual.data()),
    runs,
    total,
    global_input,
    const_input,
    shared_output);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(expected == actual);
}

// Exercise both schedulers directly so the test can destroy every constructed slot and check reference balance.
template <bool UseWarpPairs>
_CCCL_KERNEL_ATTRIBUTES void
merge_reference_counted_keys(int* output, int* references, int runs, int total, bool shared_output, bool skewed)
{
  using policy  = cub::detail::block_merge_policy<lifetime_key, 128, 2, UseWarpPairs>;
  using backend = cub::detail::block_merge_ping_pong<policy>;
  using storage = typename backend::storage_t;
  __shared__ cub::Uninitialized<storage> input_storage;
  __shared__ cub::Uninitialized<storage> scratch;
  __shared__ int offsets[33];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid <= runs)
  {
    offsets[tid] = skewed ? (tid == 0 ? 0 : total) : (total * tid) / runs;
  }
  auto* bytes = reinterpret_cast<unsigned char*>(&scratch);
  for (std::size_t index = threadIdx.x; index < sizeof(scratch); index += 128)
  {
    bytes[index] = 0;
  }
  ::__syncthreads();

  lifetime_key* keys = input_storage.Alias().keys;
  for (int index = tid; index < total; index += 128)
  {
    int run = 0;
    while (run + 1 < runs && index >= offsets[run + 1])
    {
      ++run;
    }
    ::new (static_cast<void*>(keys + index)) lifetime_key{(index - offsets[run]) / 2, index, references + index};
  }
  if (tid == 0)
  {
    ::new (static_cast<void*>(keys + total)) lifetime_key{};
  }
  ::__syncthreads();

  {
    lifetime_key items[2];
    backend merge{scratch.Alias(), threadIdx.x};
    const lifetime_key* merged = nullptr;
    if (shared_output)
    {
      merged = merge.merge_to_shared(keys, offsets, runs, cuda::std::less<>{});
    }
    else
    {
      merge.merge(keys, offsets, runs, items, cuda::std::less<>{});
    }
    for (int item = 0; item < 2; ++item)
    {
      const int rank = (tid * 2) + item;
      if (rank < total)
      {
        const lifetime_key& key = shared_output ? merged[rank] : items[item];
        output[rank * 2]        = key.value;
        output[(rank * 2) + 1]  = key.position;
      }
    }
    ::__syncthreads();
  }

  // Both tiles contain live prefixes after a multi-run merge, including when the result is returned in registers.
  for (int index = tid; index < total; index += 128)
  {
    keys[index].~lifetime_key();
    if (runs > 1)
    {
      scratch.Alias().keys[index].~lifetime_key();
    }
  }
  if (tid == 0)
  {
    keys[total].~lifetime_key();
    if (runs > 1)
    {
      scratch.Alias().keys[total].~lifetime_key();
    }
  }
}

CUB_TEST("BlockMerge ping-pong assigns to live keys without losing references",
         "[block][merge][api][lifetime][reference-counted]",
         CUB_SMALL)
{
  const int runs           = GENERATE(1, 2, 3, 4, 5, 8, 16, 32);
  const int total          = GENERATE(0, 1, 37, 256);
  const bool paired        = GENERATE(false, true);
  const bool shared_output = GENERATE(false, true);
  const bool skewed        = GENERATE(false, true);
  c2h::host_vector<std::pair<int, int>> keys(total);
  for (int run = 0; run < runs; ++run)
  {
    const int begin = skewed ? (run == 0 ? 0 : total) : (total * run) / runs;
    const int end   = skewed ? total : (total * (run + 1)) / runs;
    for (int index = begin; index < end; ++index)
    {
      keys[index] = {(index - begin) / 2, index};
    }
  }
  std::stable_sort(keys.begin(), keys.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.first < rhs.first;
  });
  c2h::host_vector<int> expected(total * 2);
  for (int index = 0; index < total; ++index)
  {
    expected[index * 2]       = keys[index].first;
    expected[(index * 2) + 1] = keys[index].second;
  }
  c2h::device_vector<int> actual(total * 2, -1);
  c2h::device_vector<int> references(256, 0);
  if (paired)
  {
    merge_reference_counted_keys<true><<<1, 128>>>(
      thrust::raw_pointer_cast(actual.data()),
      thrust::raw_pointer_cast(references.data()),
      runs,
      total,
      shared_output,
      skewed);
  }
  else
  {
    merge_reference_counted_keys<false><<<1, 128>>>(
      thrust::raw_pointer_cast(actual.data()),
      thrust::raw_pointer_cast(references.data()),
      runs,
      total,
      shared_output,
      skewed);
  }
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(expected == actual);
  const c2h::host_vector<int> released(256, 0);
  REQUIRE(released == references);
}
