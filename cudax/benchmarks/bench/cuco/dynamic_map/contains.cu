// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/execution_policy.h>
#include <thrust/transform.h>

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cuda/experimental/__cuco/dynamic_map.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include "../common/defaults.cuh"
#include "../common/key_generator.cuh"
#include <nvbench/nvbench.cuh>

namespace cudax = cuda::experimental;
namespace bench = cudax::cuco::benchmark;

template <typename Key, typename Value>
struct key_to_pair
{
  [[nodiscard]] _CCCL_DEVICE_API cuda::std::pair<Key, Value> operator()(Key key) const noexcept
  {
    return {key, Value{}};
  }
};

template <typename Key, typename Value, typename Dist>
void dynamic_map_contains(nvbench::state& state, nvbench::type_list<Key, Value, Dist>)
{
  if constexpr (sizeof(Key) != sizeof(Value))
  {
    state.skip("Key and Value must have the same size.");
  }
  else
  {
    using pair_type = cuda::std::pair<Key, Value>;
    using map_type  = cudax::cuco::dynamic_map<Key, Value>;

    const auto num_keys      = state.get_int64("NumInputs");
    const auto matching_rate = state.get_float64("MatchingRate");

    const cuda::stream_ref stream{state.get_cuda_stream().get_stream()};
    const auto mr          = cuda::device_default_memory_pool(stream.device());
    const auto exec_policy = thrust::cuda::par_nosync.on(stream.get());

    auto keys = cuda::make_buffer<Key>(stream, mr, num_keys, cuda::no_init);
    bench::key_generator gen{};
    gen.generate(bench::dist_from_state<Dist>(state), keys.begin(), keys.end(), exec_policy);

    // The map grows from the smallest capacity, so the lookups run on storage that was added by doubling.
    map_type map{stream, mr, 0, cudax::cuco::empty_key<Key>{-1}, cudax::cuco::empty_value<Value>{-1}};
    {
      auto pairs = cuda::make_buffer<pair_type>(stream, mr, num_keys, cuda::no_init);
      thrust::transform(exec_policy, keys.begin(), keys.end(), pairs.begin(), key_to_pair<Key, Value>{});
      map.insert(stream, pairs.begin(), pairs.end());
    }

    // Misses are drawn from [num_keys, max_key], disjoint from the inserted [0, num_keys).
    gen.dropout(keys.begin(), keys.end(), matching_rate, exec_policy);
    auto results = cuda::make_buffer<bool>(stream, mr, num_keys, cuda::no_init);
    stream.sync();

    state.add_element_count(num_keys);
    state.exec([&](nvbench::launch& launch) {
      map.contains_async({launch.get_stream()}, keys.begin(), keys.end(), results.begin());
    });
  }
}

NVBENCH_BENCH_TYPES(dynamic_map_contains,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range,
                                      bench::defaults::value_type_range,
                                      nvbench::type_list<bench::distribution::unique>))
  .set_name("dynamic_map_contains_unique_capacity")
  .set_type_axes_names({"Key", "Value", "Distribution"})
  .add_int64_axis("NumInputs", bench::defaults::n_range_cache)
  .add_float64_axis("MatchingRate", {bench::defaults::matching_rate});

NVBENCH_BENCH_TYPES(dynamic_map_contains,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range,
                                      bench::defaults::value_type_range,
                                      nvbench::type_list<bench::distribution::unique>))
  .set_name("dynamic_map_contains_unique_matching_rate")
  .set_type_axes_names({"Key", "Value", "Distribution"})
  .add_int64_axis("NumInputs", {bench::defaults::n})
  .add_float64_axis("MatchingRate", bench::defaults::matching_rate_range);
