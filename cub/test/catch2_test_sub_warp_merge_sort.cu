// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/agent/agent_sub_warp_merge_sort.cuh>

#include <thrust/memory.h>

#include <cuda/std/type_traits>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include <cuda_runtime_api.h>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/vector.h>

namespace
{
inline constexpr int block_threads = 64;

template <int WarpThreads, int Capacity, int SortedPrefix, bool Descending, typename KeyT, typename ValueT>
_CCCL_KERNEL_ATTRIBUTES void sort_segments(
  const KeyT* keys_input,
  KeyT* keys_output,
  const ValueT* values_input,
  ValueT* values_output,
  const int* lengths,
  int num_segments)
{
  using policy = cub::detail::agent_sub_warp_merge_sort_policy<
    block_threads,
    WarpThreads,
    Capacity / WarpThreads,
    cub::WARP_LOAD_TRANSPOSE,
    cub::LOAD_DEFAULT,
    cub::WARP_STORE_TRANSPOSE>;
  using agent = cub::detail::sub_warp_merge_sort::AgentSubWarpSort<Descending, policy, KeyT, ValueT, int, SortedPrefix>;
  constexpr int segments_per_block = block_threads / WarpThreads;
  __shared__ typename agent::TempStorage storage[segments_per_block];

  const int warp = threadIdx.x / WarpThreads;
  for (int segment = warp; segment < num_segments; segment += segments_per_block)
  {
    const int offset = segment * (Capacity + 3) + 1;
    agent(storage[warp])
      .ProcessSegment(lengths[segment],
                      keys_input + offset,
                      keys_output + offset,
                      agent::KEYS_ONLY ? nullptr : values_input + offset,
                      agent::KEYS_ONLY ? nullptr : values_output + offset);
  }
}

template <typename KeyT, bool Pairs, int WarpThreads, int Capacity, int SortedPrefix, bool Descending>
void test_sorted_prefix(bool in_place)
{
  using payload_t                 = std::uint64_t;
  using value_t                   = cuda::std::conditional_t<Pairs, payload_t, cub::NullType>;
  constexpr KeyT key_guard        = 77;
  constexpr payload_t value_guard = 0;
  constexpr int stride            = Capacity + 3;
  constexpr std::array lengths    = {
    0, 1, 2, SortedPrefix, SortedPrefix + (SortedPrefix < Capacity), 31, 32, 33, Capacity - 1, Capacity, 7, 35, 44};

  c2h::host_vector<KeyT> input_keys(lengths.size() * stride, key_guard);
  c2h::host_vector<KeyT> expected_keys = input_keys;
  c2h::host_vector<payload_t> input_values(Pairs ? input_keys.size() : 0, value_guard);
  c2h::host_vector<payload_t> expected_values = input_values;
  for (std::size_t segment = 0; segment < lengths.size(); ++segment)
  {
    const int size    = lengths[segment];
    const auto offset = segment * stride + 1;
    std::array<std::pair<KeyT, payload_t>, Capacity> records{};
    for (int item = 0; item < size; ++item)
    {
      const auto key =
        item % 5 == 0 ? (std::numeric_limits<KeyT>::max)() : static_cast<KeyT>((item * 17 + segment * 11) % 13);
      records[item] = {key, static_cast<payload_t>(offset + item)};
    }
    const auto compare = [](const auto& lhs, const auto& rhs) {
      return Descending ? lhs.first > rhs.first : lhs.first < rhs.first;
    };
    std::stable_sort(records.begin(), records.begin() + (std::min) (SortedPrefix, size), compare);
    for (int item = 0; item < size; ++item)
    {
      input_keys[offset + item] = records[item].first;
      if constexpr (Pairs)
      {
        input_values[offset + item] = records[item].second;
      }
    }
    std::stable_sort(records.begin(), records.begin() + size, compare);
    for (int item = 0; item < size; ++item)
    {
      expected_keys[offset + item] = records[item].first;
      if constexpr (Pairs)
      {
        expected_values[offset + item] = records[item].second;
      }
    }
  }

  c2h::device_vector<int> device_lengths(lengths.begin(), lengths.end());
  c2h::device_vector<KeyT> device_keys = input_keys;
  c2h::device_vector<KeyT> output_keys(in_place ? 0 : input_keys.size(), key_guard);
  c2h::device_vector<payload_t> device_values = input_values;
  c2h::device_vector<payload_t> output_values(in_place ? 0 : input_values.size(), value_guard);
  auto& result_keys        = in_place ? device_keys : output_keys;
  auto& result_values      = in_place ? device_values : output_values;
  const value_t* values_in = nullptr;
  value_t* values_out      = nullptr;
  if constexpr (Pairs)
  {
    values_in  = thrust::raw_pointer_cast(device_values.data());
    values_out = thrust::raw_pointer_cast(result_values.data());
  }

  sort_segments<WarpThreads, Capacity, SortedPrefix, Descending><<<1, block_threads>>>(
    thrust::raw_pointer_cast(device_keys.data()),
    thrust::raw_pointer_cast(result_keys.data()),
    values_in,
    values_out,
    thrust::raw_pointer_cast(device_lengths.data()),
    static_cast<int>(lengths.size()));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(expected_keys == result_keys);
  if constexpr (Pairs)
  {
    REQUIRE(expected_values == result_values);
  }
}
} // namespace

CUB_TEST("Subwarp merge sort uses a presorted prefix", "[merge_sort][warp]", CUB_SMALL)
{
  const bool in_place = GENERATE(false, true);
  CAPTURE(in_place);

  test_sorted_prefix<std::uint32_t, false, 8, 64, 32, false>(in_place);
  test_sorted_prefix<std::uint64_t, true, 16, 64, 32, false>(in_place);
  test_sorted_prefix<std::uint64_t, true, 16, 128, 32, true>(in_place);
  test_sorted_prefix<std::uint64_t, true, 32, 256, 32, false>(in_place);
  test_sorted_prefix<std::uint32_t, true, 8, 64, 5, false>(in_place);
  test_sorted_prefix<std::uint32_t, true, 8, 64, 64, false>(in_place);
  test_sorted_prefix<std::uint32_t, true, 8, 64, 0, false>(in_place);
}
