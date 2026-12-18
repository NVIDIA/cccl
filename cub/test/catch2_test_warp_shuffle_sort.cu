// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// %PARAM% WARP_SHUFFLE_ITEMS ipt 1:2:4:8:16:32

#include <cub/warp/warp_shuffle_sort.cuh>

#include <cuda/std/functional>
#include <cuda/std/type_traits>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/detail/catch2_seed.h>
#include <c2h/vector_generators.h>

inline constexpr int warp_threads    = 32;
inline constexpr int num_blocks      = 3;
inline constexpr int warps_per_block = 4;

enum class input_pattern
{
  random,
  ordered,
  reversed,
  duplicate_heavy,
  alternating_zeros
};

struct record_key
{
  int order;
  unsigned data;
};

template <typename T>
__host__ __device__ T compare_field(T key)
{
  return key;
}

__host__ __device__ inline int compare_field(record_key key)
{
  return key.order;
}

struct compare_keys
{
  bool descending;

  template <typename Key>
  __host__ __device__ bool operator()(Key lhs, Key rhs) const
  {
    return descending ? compare_field(rhs) < compare_field(lhs) : compare_field(lhs) < compare_field(rhs);
  }
};

template <typename Key, int Items, int LogicalWarpThreads, bool AllLanesActive, typename CompareOp>
__global__ void shuffle_sort_op_kernel(const Key* input, Key* output, CompareOp compare_op, bool skip_odd_warps)
{
  using warp_shuffle_sort = cub::detail::WarpShuffleSort<Key, Items, LogicalWarpThreads, AllLanesActive>;
  constexpr int tile_size = LogicalWarpThreads * Items;
  const int tid           = static_cast<int>(threadIdx.x);
  const int warp          = tid / LogicalWarpThreads;
  const int lane          = tid % LogicalWarpThreads;
  const int tile          = (static_cast<int>(blockIdx.x * blockDim.x) / LogicalWarpThreads) + warp;

  const warp_shuffle_sort warp_sort{};

  Key keys[Items];
  const int thread_offset = (tile * tile_size) + (lane * Items);
  for (int slot = 0; slot < Items; ++slot)
  {
    keys[slot] = input[thread_offset + slot];
  }
  if (AllLanesActive || !skip_odd_warps || tile % 2 == 0)
  {
    warp_sort.Sort(keys, compare_op);
  }
  for (int slot = 0; slot < Items; ++slot)
  {
    output[thread_offset + slot] = keys[slot];
  }
}

template <typename Key, int Items, int LogicalWarpThreads, bool AllLanesActive>
__global__ void shuffle_sort_kernel(const Key* input, Key* output, bool descending, bool skip_odd_warps)
{
  using warp_shuffle_sort = cub::detail::WarpShuffleSort<Key, Items, LogicalWarpThreads, AllLanesActive>;
  constexpr int tile_size = LogicalWarpThreads * Items;
  const int tid           = static_cast<int>(threadIdx.x);
  const int warp          = tid / LogicalWarpThreads;
  const int lane          = tid % LogicalWarpThreads;
  const int tile          = (static_cast<int>(blockIdx.x * blockDim.x) / LogicalWarpThreads) + warp;

  const warp_shuffle_sort warp_sort{};

  Key keys[Items];
  const int thread_offset = (tile * tile_size) + (lane * Items);
  for (int slot = 0; slot < Items; ++slot)
  {
    keys[slot] = input[thread_offset + slot];
  }
  if (AllLanesActive || !skip_odd_warps || tile % 2 == 0)
  {
    warp_sort.Sort(keys, compare_keys{descending});
  }
  for (int slot = 0; slot < Items; ++slot)
  {
    output[thread_offset + slot] = keys[slot];
  }
}

template <typename Key>
c2h::host_vector<Key> make_input(int num_items, int tile_size, input_pattern pattern)
{
  c2h::host_vector<Key> input(num_items);
  if constexpr (cuda::std::is_same_v<Key, record_key>)
  {
    const auto orders = make_input<int>(num_items, tile_size, pattern);
    for (int i = 0; i < num_items; ++i)
    {
      input[i] = {orders[i], static_cast<unsigned>(i % tile_size)};
    }
  }
  else if (pattern == input_pattern::random)
  {
    if constexpr (cuda::std::is_same_v<Key, bool>)
    {
      c2h::device_vector<int> values(num_items);
      c2h::gen(C2H_SEED(1), values, 0, 1);
      const c2h::host_vector<int> bits(values);
      std::transform(bits.begin(), bits.end(), input.begin(), [](int bit) {
        return bit != 0;
      });
    }
    else
    {
      c2h::device_vector<Key> values(num_items);
      c2h::gen(C2H_SEED(1), values);
      input = values;
    }
  }
  else if (pattern == input_pattern::duplicate_heavy)
  {
    // Generate integers so that floating-point keys also have only five possible values.
    c2h::device_vector<int> values(num_items);
    c2h::gen(C2H_SEED(1), values, 0, 4);
    const c2h::host_vector<int> orders(values);
    std::transform(orders.begin(), orders.end(), input.begin(), [](int order) {
      return static_cast<Key>(order);
    });
  }
  else
  {
    for (int i = 0; i < num_items; ++i)
    {
      const int rank = i % tile_size;
      if (pattern == input_pattern::ordered)
      {
        input[i] = static_cast<Key>(rank);
      }
      else if (pattern == input_pattern::reversed)
      {
        input[i] = static_cast<Key>(tile_size - rank);
      }
      else if constexpr (cuda::std::is_floating_point_v<Key>)
      {
        input[i] = rank % 2 ? Key{-0.0} : Key{0.0};
      }
      else
      {
        input[i] = static_cast<Key>(rank % 2);
      }
    }
  }
  return input;
}

// byte-level comparison for +-0 and structures
template <typename Key>
auto sorted_representations(const Key* keys, int size)
{
  using representation = std::array<unsigned char, sizeof(Key)>;
  std::vector<representation> result(size);
  for (int rank = 0; rank < size; ++rank)
  {
    std::memcpy(result[rank].data(), keys + rank, sizeof(Key));
  }
  std::sort(result.begin(), result.end());
  return result;
}

using key_types          = c2h::type_list<uint8_t, int, unsigned, int64_t, uint64_t, float, double, record_key>;
using logical_warp_sizes = c2h::enum_type_list<int, 1, 2, 8, 32>;
using active_lane_modes  = c2h::enum_type_list<bool, true, false>;

CUB_TEST("Warp shuffle warp_sort preserves blocked keys and permutations",
         "[warp_sort][warp][shuffle]",
         CUB_SMALL,
         key_types,
         logical_warp_sizes,
         active_lane_modes)
{
  using key_t                        = c2h::get<0, TestType>;
  constexpr int items                = WARP_SHUFFLE_ITEMS;
  constexpr int logical_warp_threads = c2h::get<1, TestType>::value;
  constexpr bool all_lanes_active    = c2h::get<2, TestType>::value;
  constexpr int tile_size            = logical_warp_threads * items;
  constexpr int block_size           = warp_threads * warps_per_block;
  constexpr int shuffle_sort_tiles   = num_blocks * block_size / logical_warp_threads;
  const auto pattern                 = GENERATE(
    input_pattern::random,
    input_pattern::ordered,
    input_pattern::reversed,
    input_pattern::duplicate_heavy,
    input_pattern::alternating_zeros);
  const bool descending     = GENERATE(false, true);
  const bool skip_odd_warps = !all_lanes_active && GENERATE(false, true);
  // Calling a predicate avoids MSVC C4127 when skip_odd_warps is constant
  const auto is_active_tile = [=](int tile) {
    return !skip_odd_warps || tile % 2 == 0;
  };
  CAPTURE(items, logical_warp_threads, all_lanes_active, pattern, descending, skip_odd_warps);

  const auto input = make_input<key_t>(shuffle_sort_tiles * tile_size, tile_size, pattern);
  auto reference   = input;
  for (int tile = 0; tile < shuffle_sort_tiles; ++tile)
  {
    if (is_active_tile(tile))
    {
      auto tile_start = reference.begin() + tile * tile_size;
      auto tile_end   = reference.begin() + (tile + 1) * tile_size;
      std::sort(tile_start, tile_end, compare_keys{descending});
    }
  }

  const c2h::device_vector<key_t> device_input(input);
  c2h::device_vector<key_t> device_output(input.size());

  shuffle_sort_kernel<key_t, items, logical_warp_threads, all_lanes_active><<<num_blocks, block_size>>>(
    thrust::raw_pointer_cast(device_input.data()),
    thrust::raw_pointer_cast(device_output.data()),
    descending,
    skip_odd_warps);
  REQUIRE(cudaSuccess == cudaGetLastError());
  const c2h::host_vector<key_t> output(device_output);

  for (int tile = 0; tile < shuffle_sort_tiles; ++tile)
  {
    const int tile_offset = tile * tile_size;
    const auto* actual    = thrust::raw_pointer_cast(output.data()) + tile_offset;
    const auto* expected  = thrust::raw_pointer_cast(reference.data()) + tile_offset;

    // Preserve +-0 and extra fields of structures
    if constexpr (cuda::std::is_floating_point_v<key_t> || cuda::std::is_same_v<key_t, record_key>)
    {
      if (is_active_tile(tile))
      {
        REQUIRE(std::is_sorted(actual, actual + tile_size, compare_keys{descending}));
      }
      REQUIRE(sorted_representations(actual, tile_size) == sorted_representations(expected, tile_size));
    }
    else
    {
      REQUIRE(std::equal(actual, actual + tile_size, expected));
    }
  }
}

struct low_byte_less
{
  __host__ __device__ bool operator()(uint32_t lhs, uint32_t rhs) const
  {
    return (lhs & 0xFFu) < (rhs & 0xFFu);
  }
};

template <typename Key, int Items, int LogicalWarpThreads, bool AllLanesActive, typename CompareOp>
void check_shuffle_sort_with_op(const c2h::host_vector<Key>& input, CompareOp compare_op, bool skip_odd_warps)
{
  constexpr int tile_size          = LogicalWarpThreads * Items;
  constexpr int block_size         = warp_threads * warps_per_block;
  constexpr int shuffle_sort_tiles = num_blocks * block_size / LogicalWarpThreads;
  const auto is_active_tile        = [=](int tile) {
    return !skip_odd_warps || tile % 2 == 0;
  };

  auto reference = input;
  for (int tile = 0; tile < shuffle_sort_tiles; ++tile)
  {
    if (is_active_tile(tile))
    {
      auto tile_start = reference.begin() + tile * tile_size;
      auto tile_end   = reference.begin() + (tile + 1) * tile_size;
      std::sort(tile_start, tile_end, compare_op);
    }
  }

  const c2h::device_vector<Key> device_input(input);
  c2h::device_vector<Key> device_output(input.size());

  shuffle_sort_op_kernel<Key, Items, LogicalWarpThreads, AllLanesActive><<<num_blocks, block_size>>>(
    thrust::raw_pointer_cast(device_input.data()),
    thrust::raw_pointer_cast(device_output.data()),
    compare_op,
    skip_odd_warps);
  REQUIRE(cudaSuccess == cudaGetLastError());
  const c2h::host_vector<Key> output(device_output);

  for (int tile = 0; tile < shuffle_sort_tiles; ++tile)
  {
    const int tile_offset = tile * tile_size;
    const auto* actual    = thrust::raw_pointer_cast(output.data()) + tile_offset;
    const auto* expected  = thrust::raw_pointer_cast(reference.data()) + tile_offset;

    if (is_active_tile(tile))
    {
      REQUIRE(std::is_sorted(actual, actual + tile_size, compare_op));
    }
    REQUIRE(sorted_representations(actual, tile_size) == sorted_representations(expected, tile_size));
  }
}

using std_key_types          = c2h::type_list<bool, int8_t, int16_t, int32_t, uint32_t, uint64_t, float>;
using std_logical_warp_sizes = c2h::enum_type_list<int, 8, 32>;

CUB_TEST("Warp shuffle warp_sort handles standard comparators",
         "[warp_sort][warp][shuffle]",
         CUB_SMALL,
         std_key_types,
         std_logical_warp_sizes,
         active_lane_modes)
{
  using key_t                        = c2h::get<0, TestType>;
  constexpr int items                = WARP_SHUFFLE_ITEMS;
  constexpr int logical_warp_threads = c2h::get<1, TestType>::value;
  constexpr bool all_lanes_active    = c2h::get<2, TestType>::value;
  constexpr int tile_size            = logical_warp_threads * items;
  constexpr int block_size           = warp_threads * warps_per_block;
  constexpr int shuffle_sort_tiles   = num_blocks * block_size / logical_warp_threads;
  const auto pattern =
    GENERATE(input_pattern::random, input_pattern::duplicate_heavy, input_pattern::alternating_zeros);
  const bool skip_odd_warps = !all_lanes_active && GENERATE(false, true);
  CAPTURE(items, logical_warp_threads, all_lanes_active, pattern, skip_odd_warps);

  const auto input = make_input<key_t>(shuffle_sort_tiles * tile_size, tile_size, pattern);
  check_shuffle_sort_with_op<key_t, items, logical_warp_threads, all_lanes_active>(
    input, cuda::std::less<>{}, skip_odd_warps);
  check_shuffle_sort_with_op<key_t, items, logical_warp_threads, all_lanes_active>(
    input, cuda::std::greater<>{}, skip_odd_warps);

  if constexpr (cuda::std::is_same_v<key_t, int32_t> || cuda::std::is_same_v<key_t, uint32_t>
                || cuda::std::is_same_v<key_t, uint64_t>)
  {
    check_shuffle_sort_with_op<key_t, items, logical_warp_threads, all_lanes_active>(
      input, cuda::std::less<key_t>{}, skip_odd_warps);
    check_shuffle_sort_with_op<key_t, items, logical_warp_threads, all_lanes_active>(
      input, cuda::std::greater<key_t>{}, skip_odd_warps);
  }
}

CUB_TEST("Warp shuffle warp_sort preserves equivalence classes for custom and mismatched comparators",
         "[warp_sort][warp][shuffle]",
         CUB_SMALL)
{
  constexpr int items                = WARP_SHUFFLE_ITEMS;
  constexpr int logical_warp_threads = warp_threads;
  constexpr int tile_size            = logical_warp_threads * items;
  constexpr int block_size           = warp_threads * warps_per_block;
  constexpr int shuffle_sort_tiles   = num_blocks * block_size / logical_warp_threads;
  constexpr int num_items            = shuffle_sort_tiles * tile_size;

  // Keys share low bytes (creating many equivalence classes for low_byte_less and less<uint8_t>) while carrying
  // unique upper bits and alternating sign bits (exercising less<int32_t>/greater<int32_t> on uint32_t).
  c2h::host_vector<uint32_t> input(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    const uint32_t rank    = static_cast<uint32_t>(i % tile_size);
    const uint32_t sign    = (rank & 1u) ? 0x80000000u : 0x00000000u;
    const uint32_t payload = (rank & 0x7FFFFFu) << 8;
    const uint32_t low     = (tile_size - 1u - rank) % 4u;
    input[i]               = sign | payload | low;
  }

  check_shuffle_sort_with_op<uint32_t, items, logical_warp_threads, true>(input, low_byte_less{}, false);
  check_shuffle_sort_with_op<uint32_t, items, logical_warp_threads, true>(input, cuda::std::less<int32_t>{}, false);
  check_shuffle_sort_with_op<uint32_t, items, logical_warp_threads, true>(input, cuda::std::greater<int32_t>{}, false);
  check_shuffle_sort_with_op<uint32_t, items, logical_warp_threads, true>(input, cuda::std::less<uint8_t>{}, false);
}
