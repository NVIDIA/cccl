// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/execution_policy.h>
#include <thrust/transform.h>

#include <cuda/__cccl_config>
#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/algorithm>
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
void dynamic_map_insert(nvbench::state& state, nvbench::type_list<Key, Value, Dist>)
{
  if constexpr (sizeof(Key) != sizeof(Value))
  {
    state.skip("Key and Value must have the same size.");
  }
  else
  {
    using pair_type = cuda::std::pair<Key, Value>;
    using map_type  = cudax::cuco::dynamic_map<Key, Value>;

    const auto num_keys   = state.get_int64("NumInputs");
    const auto batch_size = state.get_int64("BatchSize");

    const cuda::stream_ref stream{state.get_cuda_stream().get_stream()};
    const auto mr          = cuda::device_default_memory_pool(stream.device());
    const auto exec_policy = thrust::cuda::par_nosync.on(stream.get());

    auto keys = cuda::make_buffer<Key>(stream, mr, num_keys, cuda::no_init);
    bench::key_generator gen{};
    gen.generate(bench::dist_from_state<Dist>(state), keys.begin(), keys.end(), exec_policy);

    auto pairs = cuda::make_buffer<pair_type>(stream, mr, num_keys, cuda::no_init);
    thrust::transform(exec_policy, keys.begin(), keys.end(), pairs.begin(), key_to_pair<Key, Value>{});
    stream.sync();

    state.add_element_count(num_keys);
    state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
      const cuda::stream_ref launch_stream{launch.get_stream()};
      // Every sample grows a new map from the smallest capacity. Its construction is not timed.
      map_type map{launch_stream, mr, 0, cudax::cuco::empty_key<Key>{-1}, cudax::cuco::empty_value<Value>{-1}};
      launch_stream.sync();

      timer.start();
      for (nvbench::int64_t first = 0; first < num_keys; first += batch_size)
      {
        const auto last = cuda::std::min(first + batch_size, num_keys);
        map.insert(launch_stream, pairs.begin() + first, pairs.begin() + last);
      }
      timer.stop();
    });
  }
}

NVBENCH_BENCH_TYPES(dynamic_map_insert,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range,
                                      bench::defaults::value_type_range,
                                      nvbench::type_list<bench::distribution::unique>))
  .set_name("dynamic_map_insert_unique_capacity")
  .set_type_axes_names({"Key", "Value", "Distribution"})
  .add_int64_axis("NumInputs", bench::defaults::n_range_cache)
  .add_int64_axis("BatchSize", {1'000'000});

NVBENCH_BENCH_TYPES(dynamic_map_insert,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range,
                                      bench::defaults::value_type_range,
                                      nvbench::type_list<bench::distribution::unique>))
  .set_name("dynamic_map_insert_unique_batch_size")
  .set_type_axes_names({"Key", "Value", "Distribution"})
  .add_int64_axis("NumInputs", {bench::defaults::n})
  .add_int64_axis("BatchSize", {1'000'000, 10'000'000, 100'000'000});

NVBENCH_BENCH_TYPES(dynamic_map_insert,
                    NVBENCH_TYPE_AXES(bench::defaults::key_type_range,
                                      bench::defaults::value_type_range,
                                      nvbench::type_list<bench::distribution::uniform>))
  .set_name("dynamic_map_insert_uniform_multiplicity")
  .set_type_axes_names({"Key", "Value", "Distribution"})
  .add_int64_axis("NumInputs", {bench::defaults::n})
  .add_int64_axis("BatchSize", {1'000'000})
  .add_float64_axis("Multiplicity", bench::defaults::multiplicity_range);
