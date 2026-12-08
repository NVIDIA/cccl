// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/agent/agent_sub_warp_merge_sort.cuh>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/memory.h>

#include <cuda/std/type_traits>

#include <cstdint>

#include <nvbench_helper.cuh>

namespace
{
inline constexpr int block_threads = 128;
inline constexpr int prefix_size   = 32;

template <typename KeyT, typename ValueT, int Capacity>
inline constexpr int warp_threads_per_segment =
  Capacity == 64 ? (sizeof(KeyT) + (cuda::std::is_same_v<ValueT, cub::NullType> ? 0 : sizeof(ValueT)) > 8 ? 16 : 8)
                 : Capacity / 8;

template <typename KeyT, typename ValueT, int Capacity, int SortedPrefix>
_CCCL_KERNEL_ATTRIBUTES void
sort_segments(const KeyT* keys, KeyT* output_keys, const ValueT* values, ValueT* output_values, int size)
{
  constexpr bool keys_only         = cuda::std::is_same_v<ValueT, cub::NullType>;
  constexpr int warp_threads       = warp_threads_per_segment<KeyT, ValueT, Capacity>;
  constexpr int segments_per_block = block_threads / warp_threads;
  using policy                     = cub::detail::agent_sub_warp_merge_sort_policy<
    block_threads,
    warp_threads,
    Capacity / warp_threads,
    cub::WARP_LOAD_TRANSPOSE,
    cub::LOAD_DEFAULT,
    cub::WARP_STORE_TRANSPOSE>;
  using agent = cub::detail::sub_warp_merge_sort::AgentSubWarpSort<false, policy, KeyT, ValueT, int, SortedPrefix>;
  __shared__ typename agent::TempStorage storage[segments_per_block];

  const int warp   = threadIdx.x / warp_threads;
  const int offset = (blockIdx.x * segments_per_block + warp) * Capacity;
  agent(storage[warp])
    .ProcessSegment(size,
                    keys + offset,
                    output_keys + offset,
                    keys_only ? nullptr : values + offset,
                    keys_only ? nullptr : output_values + offset);
}
} // namespace

template <typename KeyT, bool Pairs, int Capacity, int SortedPrefix>
void warp_presorted_prefix(
  nvbench::state& state,
  nvbench::type_list<KeyT, nvbench::enum_type<Pairs>, nvbench::enum_type<Capacity>, nvbench::enum_type<SortedPrefix>>)
{
  using value_t     = cuda::std::conditional_t<Pairs, KeyT, cub::NullType>;
  const auto length = state.get_string("Length");
  const int size    = length == "min" ? prefix_size + 1 : length == "mid" ? (prefix_size + Capacity) / 2 : Capacity;
  constexpr int warp_threads       = warp_threads_per_segment<KeyT, value_t, Capacity>;
  constexpr int segments_per_block = block_threads / warp_threads;
  constexpr int num_segments       = 1 << 15;
  constexpr int num_items          = num_segments * Capacity;

  thrust::host_vector<KeyT> host_keys(num_items);
  thrust::host_vector<value_t> host_values(Pairs ? num_items : 0);
  for (int segment = 0; segment < num_segments; ++segment)
  {
    for (int item = 0; item < size; ++item)
    {
      const int index       = segment * Capacity + item;
      const auto random_key = (static_cast<std::uint32_t>(index) * 0x9e3779b9u) ^ (segment * 0x85ebca6bu);
      host_keys[index]      = item < prefix_size ? static_cast<KeyT>(item * 2048) : static_cast<KeyT>(random_key >> 16);
      if constexpr (Pairs)
      {
        host_values[index] = static_cast<value_t>(index);
      }
    }
  }

  thrust::device_vector<KeyT> input_keys = host_keys;
  thrust::device_vector<KeyT> output_keys(num_items);
  thrust::device_vector<value_t> input_values = host_values;
  thrust::device_vector<value_t> output_values(Pairs ? num_items : 0);
  state.add_element_count(num_segments * size);
  state.add_global_memory_reads<KeyT>(num_segments * size);
  state.add_global_memory_writes<KeyT>(num_segments * size);
  if constexpr (Pairs)
  {
    state.add_global_memory_reads<value_t>(num_segments * size);
    state.add_global_memory_writes<value_t>(num_segments * size);
  }

  state.exec(nvbench::exec_tag::gpu, [&](nvbench::launch& launch) {
    sort_segments<KeyT, value_t, Capacity, SortedPrefix>
      <<<num_segments / segments_per_block, block_threads, 0, launch.get_stream()>>>(
        thrust::raw_pointer_cast(input_keys.data()),
        thrust::raw_pointer_cast(output_keys.data()),
        Pairs ? thrust::raw_pointer_cast(input_values.data()) : nullptr,
        Pairs ? thrust::raw_pointer_cast(output_values.data()) : nullptr,
        size);
  });
}

using key_types    = nvbench::type_list<std::uint32_t, std::uint64_t>;
using pairs        = nvbench::enum_type_list<false, true>;
using capacities   = nvbench::enum_type_list<64, 128, 256>;
using prefix_sizes = nvbench::enum_type_list<0, prefix_size>;

NVBENCH_BENCH_TYPES(warp_presorted_prefix, NVBENCH_TYPE_AXES(key_types, pairs, capacities, prefix_sizes))
  .set_type_axes_names({"KeyT", "Pairs", "Capacity", "SortedPrefix"})
  .add_string_axis("Length", {"min", "mid", "full"});
