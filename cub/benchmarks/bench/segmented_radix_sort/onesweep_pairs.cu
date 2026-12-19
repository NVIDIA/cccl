// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Compare a multi-CTA segmented radix backend with the stock segmented radix sort.

#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/device/dispatch/dispatch_segmented_radix_sort_onesweep.cuh>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <cuda/__runtime/api_wrapper.h>

#include <cstddef>
#include <cstdint>

#include <nvbench_helper.cuh>

template <typename KeyT>
void onesweep_pairs(nvbench::state& state, nvbench::type_list<KeyT>)
{
  using value_t           = KeyT;
  using offset_t          = std::int64_t;
  const auto count        = static_cast<offset_t>(state.get_int64("Elements{io}"));
  const auto distribution = state.get_string("Distribution");
  const bool use_onesweep = state.get_string("Algorithm") == "onesweep";
  const offset_t segments = distribution == "single" ? 1 : distribution == "skewed" ? 128 : count / 64;

  thrust::host_vector<offset_t> offsets(segments + 1, 0);
  for (offset_t segment = 1; segment <= segments; ++segment)
  {
    const offset_t large = count - count / 8;
    offsets[segment] =
      distribution == "skewed" ? large + (count - large) * (segment - 1) / (segments - 1) : count * segment / segments;
  }

  thrust::device_vector<offset_t> d_offsets = offsets;
  thrust::device_vector<KeyT> keys_in       = generate(count, bit_entropy::_1_000);
  thrust::device_vector<value_t> values_in  = generate(count, bit_entropy::_1_000);
  thrust::device_vector<KeyT> keys_out(count, thrust::no_init);
  thrust::device_vector<value_t> values_out(count, thrust::no_init);
  const auto* begins    = thrust::raw_pointer_cast(d_offsets.data());
  const auto* ends      = begins + 1;
  const auto* keys      = thrust::raw_pointer_cast(keys_in.data());
  auto* keys_result     = thrust::raw_pointer_cast(keys_out.data());
  const auto* values    = thrust::raw_pointer_cast(values_in.data());
  auto* values_result   = thrust::raw_pointer_cast(values_out.data());
  constexpr int end_bit = sizeof(KeyT) * 8;

  const auto invoke = [&](void* storage, std::size_t& bytes, cudaStream_t stream) {
    if (use_onesweep)
    {
      return cub::detail::segmented_radix_sort::onesweep::dispatch<false>(
        storage,
        bytes,
        keys,
        keys_result,
        values,
        values_result,
        count,
        segments,
        begins,
        ends,
        0,
        end_bit,
        false,
        stream);
    }
    return cub::DeviceSegmentedRadixSort::SortPairs(
      storage, bytes, keys, keys_result, values, values_result, count, segments, begins, ends, 0, end_bit, stream);
  };

  std::size_t bytes = 0;
  const auto status = invoke(nullptr, bytes, nullptr);
  if (use_onesweep && status == cudaErrorNotSupported)
  {
    state.skip("This architecture uses the multi-pass radix-sort policy.");
    return;
  }
  _CCCL_TRY_RUNTIME_API(
    [&] {
      return status;
    },
    "Segmented radix sort storage query");
  thrust::device_vector<unsigned char> scratch(bytes, thrust::no_init);
  state.add_element_count(count);
  state.add_global_memory_reads<KeyT>(count);
  state.add_global_memory_reads<value_t>(count);
  state.add_global_memory_writes<KeyT>(count);
  state.add_global_memory_writes<value_t>(count);
  state.exec(nvbench::exec_tag::gpu, [&](nvbench::launch& launch) {
    _CCCL_TRY_RUNTIME_API(
      invoke, "Segmented radix sort", thrust::raw_pointer_cast(scratch.data()), bytes, launch.get_stream());
  });
}

using keys = nvbench::type_list<std::uint32_t, std::uint64_t>;

NVBENCH_BENCH_TYPES(onesweep_pairs, NVBENCH_TYPE_AXES(keys))
  .set_type_axes_names({"KeyT"})
  .add_string_axis("Algorithm", {"stock", "onesweep"})
  .add_string_axis("Distribution", {"single", "skewed", "small"})
  .add_int64_power_of_two_axis("Elements{io}", {20, 22});
