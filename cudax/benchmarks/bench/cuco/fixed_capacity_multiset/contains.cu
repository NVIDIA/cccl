// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/execution_policy.h>

#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/std/cstddef>
#include <cuda/stream>

#include <cuda/experimental/__cuco/fixed_capacity_multiset.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include "../common/defaults.cuh"
#include "../common/key_generator.cuh"
#include <nvbench/nvbench.cuh>

namespace cudax = cuda::experimental;
namespace bench = cudax::cuco::benchmark;

template <typename Key, typename Dist>
void fixed_capacity_multiset_contains(nvbench::state& state, nvbench::type_list<Key, Dist>)
{
  const auto num_keys      = state.get_int64("NumInputs");
  const auto occupancy     = state.get_float64("Occupancy");
  const auto matching_rate = state.get_float64("MatchingRate");

  const cuda::stream_ref stream{state.get_cuda_stream().get_stream()};
  const auto mr          = cuda::device_default_memory_pool(stream.device());
  const auto exec_policy = thrust::cuda::par_nosync.on(stream.get());

  auto keys = cuda::make_buffer<Key>(stream, mr, num_keys, cuda::no_init);
  bench::key_generator gen{};
  gen.generate(bench::dist_from_state<Dist>(state), keys.begin(), keys.end(), exec_policy);

  cudax::cuco::fixed_capacity_multiset<Key> multiset{
    stream, mr, static_cast<cuda::std::size_t>(num_keys), occupancy, cudax::cuco::empty_key<Key>{-1}};
  multiset.insert(stream, keys.begin(), keys.end());

  // Replacement queries fall outside the range of inserted keys.
  gen.dropout(keys.begin(), keys.end(), matching_rate, exec_policy);
  auto results = cuda::make_buffer<bool>(stream, mr, num_keys, cuda::no_init);
  stream.sync();

  state.add_element_count(num_keys);
  state.exec([&](nvbench::launch& launch) {
    multiset.contains_async({launch.get_stream()}, keys.begin(), keys.end(), results.begin());
  });
}

NVBENCH_BENCH_TYPES(fixed_capacity_multiset_contains,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range, nvbench::type_list<bench::distribution::unique>))
  .set_name("fixed_capacity_multiset_contains_unique_capacity")
  .set_type_axes_names({"Key", "Distribution"})
  .add_int64_axis("NumInputs", bench::defaults::n_range_cache)
  .add_float64_axis("Occupancy", {bench::defaults::occupancy})
  .add_float64_axis("MatchingRate", {bench::defaults::matching_rate});

NVBENCH_BENCH_TYPES(fixed_capacity_multiset_contains,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range, nvbench::type_list<bench::distribution::unique>))
  .set_name("fixed_capacity_multiset_contains_unique_occupancy")
  .set_type_axes_names({"Key", "Distribution"})
  .add_int64_axis("NumInputs", {bench::defaults::n})
  .add_float64_axis("Occupancy", bench::defaults::occupancy_range)
  .add_float64_axis("MatchingRate", {bench::defaults::matching_rate});

NVBENCH_BENCH_TYPES(fixed_capacity_multiset_contains,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range, nvbench::type_list<bench::distribution::unique>))
  .set_name("fixed_capacity_multiset_contains_unique_matching_rate")
  .set_type_axes_names({"Key", "Distribution"})
  .add_int64_axis("NumInputs", {bench::defaults::n})
  .add_float64_axis("Occupancy", {bench::defaults::occupancy})
  .add_float64_axis("MatchingRate", bench::defaults::matching_rate_range);
