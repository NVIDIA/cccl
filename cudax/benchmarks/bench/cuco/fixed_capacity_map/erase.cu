// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/transform.h>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/cstddef>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cuda/experimental/__cuco/fixed_capacity_map.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include "../common/defaults.cuh"
#include "../common/key_generator.cuh"
#include <nvbench/nvbench.cuh>

namespace cudax = cuda::experimental;
namespace bench = cudax::cuco::benchmark;

template <typename Key, typename Value, typename Dist>
void fixed_capacity_map_erase(nvbench::state& state, nvbench::type_list<Key, Value, Dist>)
{
  if constexpr (sizeof(Key) != sizeof(Value))
  {
    state.skip("Key and Value must have the same size.");
  }
  else
  {
    using pair_type = cuda::std::pair<Key, Value>;

    const auto num_keys      = state.get_int64("NumInputs");
    const auto occupancy     = state.get_float64("Occupancy");
    const auto matching_rate = state.get_float64("MatchingRate");
    const auto capacity      = static_cast<cuda::std::size_t>(static_cast<double>(num_keys) / occupancy);

    const cuda::stream_ref stream{state.get_cuda_stream().get_stream()};
    const auto mr          = cuda::device_default_memory_pool(stream.device());
    const auto exec_policy = thrust::cuda::par_nosync.on(stream.get());

    auto keys = cuda::make_buffer<Key>(stream, mr, num_keys, cuda::no_init);
    bench::key_generator gen{};
    gen.generate(bench::dist_from_state<Dist>(state), keys.begin(), keys.end(), exec_policy);

    auto pairs = cuda::make_buffer<pair_type>(stream, mr, num_keys, cuda::no_init);
    thrust::transform(exec_policy, keys.begin(), keys.end(), pairs.begin(), [] __device__(const Key& key) {
      return pair_type{key, Value{}};
    });

    // Misses are drawn from [num_keys, max_key], disjoint from the inserted [0, num_keys).
    auto erased_keys = cuda::make_buffer<Key>(stream, mr, num_keys, cuda::no_init);
    thrust::copy(exec_policy, keys.begin(), keys.end(), erased_keys.begin());
    gen.dropout(erased_keys.begin(), erased_keys.end(), matching_rate, exec_policy);

    cudax::cuco::fixed_capacity_map<Key, Value> map{
      stream,
      mr,
      capacity,
      cudax::cuco::empty_key<Key>{-1},
      cudax::cuco::empty_value<Value>{-1},
      cudax::cuco::erased_key<Key>{-2}};
    stream.sync();

    state.add_element_count(num_keys);
    state.exec(nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
      // Fill and reset outside the timed interval so every sample erases from the same map.
      map.insert_async({launch.get_stream()}, pairs.begin(), pairs.end());
      timer.start();
      map.erase_async({launch.get_stream()}, erased_keys.begin(), erased_keys.end());
      timer.stop();
      map.clear_async({launch.get_stream()});
    });
  }
}

NVBENCH_BENCH_TYPES(fixed_capacity_map_erase,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range,
                                      bench::defaults::value_type_range,
                                      nvbench::type_list<bench::distribution::unique>))
  .set_name("fixed_capacity_map_erase_unique_capacity")
  .set_type_axes_names({"Key", "Value", "Distribution"})
  .add_int64_axis("NumInputs", bench::defaults::n_range_cache)
  .add_float64_axis("Occupancy", {bench::defaults::occupancy})
  .add_float64_axis("MatchingRate", {bench::defaults::matching_rate});

NVBENCH_BENCH_TYPES(fixed_capacity_map_erase,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range,
                                      bench::defaults::value_type_range,
                                      nvbench::type_list<bench::distribution::unique>))
  .set_name("fixed_capacity_map_erase_unique_occupancy")
  .set_type_axes_names({"Key", "Value", "Distribution"})
  .add_int64_axis("NumInputs", {bench::defaults::n})
  .add_float64_axis("Occupancy", bench::defaults::occupancy_range)
  .add_float64_axis("MatchingRate", {bench::defaults::matching_rate});

NVBENCH_BENCH_TYPES(fixed_capacity_map_erase,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range,
                                      bench::defaults::value_type_range,
                                      nvbench::type_list<bench::distribution::unique>))
  .set_name("fixed_capacity_map_erase_unique_matching_rate")
  .set_type_axes_names({"Key", "Value", "Distribution"})
  .add_int64_axis("NumInputs", {bench::defaults::n})
  .add_float64_axis("Occupancy", {bench::defaults::occupancy})
  .add_float64_axis("MatchingRate", bench::defaults::matching_rate_range);
