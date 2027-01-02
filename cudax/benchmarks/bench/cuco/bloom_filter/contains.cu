//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>

#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/std/atomic>
#include <cuda/std/climits>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/stream>

#include <cuda/experimental/__cuco/bloom_filter.cuh>
#include <cuda/experimental/__cuco/bloom_filter_policy.cuh>

#include "../common/defaults.cuh"
#include <nvbench/nvbench.cuh>

namespace cudax = cuda::experimental;
namespace bench = cudax::cuco::benchmark;

// A benchmark evaluating `cudax::cuco::bloom_filter::contains_async` performance.
template <typename Key,
          nvbench::int32_t WordBytes,
          nvbench::int32_t BlockBits,
          nvbench::int32_t PatternBits,
          nvbench::int32_t HorizontalLayout,
          nvbench::int32_t VerticalLayout>
void bloom_filter_contains(
  nvbench::state& state,
  nvbench::type_list<Key,
                     nvbench::enum_type<WordBytes>,
                     nvbench::enum_type<BlockBits>,
                     nvbench::enum_type<PatternBits>,
                     nvbench::enum_type<HorizontalLayout>,
                     nvbench::enum_type<VerticalLayout>>)
{
  constexpr auto word_bits             = WordBytes * CHAR_BIT;
  constexpr auto words_per_block       = BlockBits / word_bits;
  constexpr auto pattern_bits_per_word = (words_per_block == 0) ? 0 : PatternBits / words_per_block;

  if constexpr (!cuda::is_power_of_two(BlockBits) || words_per_block == 0)
  {
    state.skip("Invalid filter block size");
  }
  else if constexpr (HorizontalLayout * VerticalLayout != words_per_block)
  {
    state.skip("Invalid vectorization layout");
  }
  else if constexpr (pattern_bits_per_word <= 0 || pattern_bits_per_word > word_bits
                     || pattern_bits_per_word * words_per_block > 64)
  {
    state.skip("Invalid pattern bits per word");
  }
  else
  {
    // `add` is fully horizontal so only the `contains` layout is swept here
    constexpr auto add_horizontal_layout = words_per_block;
    constexpr auto add_vertical_layout   = 1;

    using policy_type = cudax::cuco::bloom_filter_policy<
      Key,
      cuda::hash<Key, cuda::hash_algorithm::xxhash_64>,
      WordBytes,
      words_per_block,
      PatternBits,
      add_horizontal_layout,
      add_vertical_layout,
      HorizontalLayout,
      VerticalLayout>;
    using filter_type =
      cudax::cuco::bloom_filter<Key, cuda::std::dynamic_extent, cuda::thread_scope_device, policy_type>;

    const auto num_keys       = state.get_int64("NumInputs");
    const auto filter_size_mb = state.get_int64("FilterSizeMB");

    const auto num_blocks = static_cast<cuda::std::size_t>(filter_size_mb) * 1024 * 1024
                          / (policy_type::word_bytes * policy_type::words_per_block);

    if (num_blocks > policy_type::max_filter_blocks)
    {
      state.skip("num_blocks exceeds max_filter_blocks");
      return;
    }

    const auto device =
      cuda::device_ref{state.get_device().value().get_id()}; // NOLINT(bugprone-unchecked-optional-access)
    const cuda::stream stream{device};
    const cuda::device_memory_pool_ref mr = cuda::device_default_memory_pool(device);
    const auto exec_policy                = thrust::cuda::par_nosync.on(stream.get());

    filter_type filter{stream, mr, num_blocks};

    // Add the false-positive-rate-optimal number of keys
    const auto num_build_keys = static_cast<cuda::std::int64_t>(filter_size_mb) * 1024 * 1024 * 8 / (2 * PatternBits);
    const auto build_keys     = cuda::counting_iterator<Key>{0};
    filter.add(stream, build_keys, build_keys + num_build_keys);

    auto result = cuda::make_device_buffer<bool>(stream, device, num_keys, cuda::no_init);

    // Probe with keys that were not added, so the reported hits are exactly the false positives
    const auto probe_keys = build_keys + num_build_keys;
    filter.contains(stream, probe_keys, probe_keys + num_keys, result.begin());

    const auto false_positives = static_cast<double>(thrust::count(exec_policy, result.begin(), result.end(), true));

    auto& fpr_summary = state.add_summary("FalsePositiveRate");
    fpr_summary.set_string("hint", "FPR");
    fpr_summary.set_string("short_name", "FalsePositiveRate");
    fpr_summary.set_string("description", "False-positive rate of the Bloom filter.");
    fpr_summary.set_float64("value", false_positives / static_cast<double>(num_keys));

#if CCCL_CUDAX_CUCO_BLOOM_FILTER_ENABLE_PROFILING
    state.collect_dram_throughput();
    state.collect_l2_hit_rates();
#endif
    auto keys = cuda::make_device_buffer<Key>(stream, device, num_keys, cuda::no_init);
    thrust::sequence(exec_policy, keys.begin(), keys.end(), static_cast<Key>(num_build_keys));
    stream.sync();

    state.add_element_count(num_keys);
    state.add_global_memory_reads<char>(
      num_keys * static_cast<cuda::std::int64_t>((words_per_block * WordBytes) + sizeof(Key)));
    state.add_global_memory_writes<char>(num_keys * static_cast<cuda::std::int64_t>(sizeof(bool)));

    state.exec([&](nvbench::launch& launch) {
      filter.contains_async({launch.get_stream()}, keys.begin(), keys.end(), result.begin());
    });
  }
}

// Default benchmark: the single layout matching the default `cudax::cuco::bloom_filter_policy`
NVBENCH_BENCH_TYPES(
  bloom_filter_contains,
  NVBENCH_TYPE_AXES(
    nvbench::type_list<bench::defaults::bloom_filter_key_type>,
    nvbench::enum_type_list<4>, // WordBytes
    nvbench::enum_type_list<256>, // BlockBits
    nvbench::enum_type_list<8>, // PatternBits
    nvbench::enum_type_list<1>, // HorizontalLayout
    nvbench::enum_type_list<8> // VerticalLayout
    ))
  .set_name("bloom_filter_contains_unique_size")
  .set_type_axes_names({"Key", "WordBytes", "BlockBits", "PatternBits", "HorizontalLayout", "VerticalLayout"})
  .add_int64_axis("NumInputs", {bench::defaults::bloom_filter_n})
  .add_int64_axis("FilterSizeMB", bench::defaults::bloom_filter_size_mb_range_cache);
