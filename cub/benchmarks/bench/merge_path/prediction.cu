// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/block/block_merge_path.cuh>
#include <cub/block/block_merge_sort.cuh>

#include <thrust/detail/raw_pointer_cast.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <cuda/std/functional>

#include <cstddef>
#include <cstdint>
#include <string>

#include <nvbench_helper.cuh>

// Both methods include the same cooperative input load and block barrier.
template <typename KeyT, bool Proportional>
__global__ void search_shared(const KeyT* input, int count1, int count2, int iterations, int* output)
{
  extern __shared__ __align__(16) unsigned char shared_storage[];
  auto* keys      = reinterpret_cast<KeyT*>(shared_storage);
  const int count = count1 + count2;

  for (int item = threadIdx.x; item < count; item += blockDim.x)
  {
    keys[item] = input[item];
  }
  __syncthreads();

  int result = 0;
  for (int iteration = 0; iteration < iterations; ++iteration)
  {
    const int diagonal = (static_cast<int>(threadIdx.x) + iteration * blockDim.x) % (count + 1);
    if constexpr (Proportional)
    {
      result += cub::detail::block_merge_path(keys, keys + count1, count1, count2, diagonal, cuda::std::less<>{});
    }
    else
    {
      result += cub::MergePath(keys, keys + count1, count1, count2, diagonal, cuda::std::less<>{});
    }
  }
  output[blockIdx.x * blockDim.x + threadIdx.x] = result;
}

template <typename KeyT, typename Proportional>
void prediction(nvbench::state& state, nvbench::type_list<KeyT, Proportional>)
{
  constexpr int threads    = 256;
  constexpr int iterations = 128;
  const int count          = static_cast<int>(state.get_int64("Keys"));
  const int count1         = count * static_cast<int>(state.get_int64("FirstRunEighths")) / 8;
  const int count2         = count - count1;
  const auto distribution  = state.get_string("Distribution");
  thrust::host_vector<KeyT> input(count);

  const bool equal        = distribution == "equal";
  const bool interleaved  = distribution == "interleaved";
  const int first_origin  = distribution == "right-first" ? count : 0;
  const int second_origin = distribution == "left-first" ? count : 0;

  for (int item = 0; item < count1; ++item)
  {
    const int value = first_origin + (interleaved ? item * count / count1 : item);
    input[item]     = static_cast<KeyT>(equal ? 0 : value);
  }
  for (int item = 0; item < count2; ++item)
  {
    const int value      = second_origin + (interleaved ? item * count / count2 : item);
    input[count1 + item] = static_cast<KeyT>(equal ? 0 : value);
  }

  const thrust::device_vector<KeyT> device_input = input;
  const int blocks                               = 4 * state.get_device().value().get_number_of_sms();
  thrust::device_vector<int> output(blocks * threads);
  const auto* keys        = thrust::raw_pointer_cast(device_input.data());
  auto* results           = thrust::raw_pointer_cast(output.data());
  const auto shared_bytes = static_cast<std::size_t>(count) * sizeof(KeyT);
  const auto kernel       = search_shared<KeyT, Proportional::value>;

  NVBENCH_CUDA_CALL(
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared_bytes)));
  state.add_element_count(static_cast<std::size_t>(blocks) * threads * iterations);
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<blocks, threads, shared_bytes, launch.get_stream()>>>(keys, count1, count2, iterations, results);
  });
}

using key_types = nvbench::type_list<std::int32_t, std::int64_t, float>;
using methods   = nvbench::enum_type_list<false, true>;

NVBENCH_BENCH_TYPES(prediction, NVBENCH_TYPE_AXES(key_types, methods))
  .set_type_axes_names({"KeyT", "Proportional"})
  .add_int64_axis("Keys", {129, 1023, 4097, 8192})
  .add_int64_axis("FirstRunEighths", {1, 4})
  .add_string_axis("Distribution", {"interleaved", "left-first", "right-first", "equal"});
