//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/execution_policy.h>
#include <thrust/memory.h>
#include <thrust/sequence.h>

#include <cuda/__cccl_config>
#include <cuda/barrier>
#include <cuda/std/__new/launder.h>
#include <cuda/std/algorithm>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>

#include <new>

#include <cooperative_groups.h>
#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>

#include <nvbench/nvbench.cuh>

inline constexpr int threads_per_block = 128;

template <int Alignment, int TileBytes, bool Verify>
__launch_bounds__(threads_per_block)
  _CCCL_KERNEL_ATTRIBUTES void memcpy_async_kernel(const uint32_t* input, cuda::std::size_t num_tiles, uint32_t* output)
{
  constexpr int tile_words = TileBytes / sizeof(uint32_t);
  static_assert(TileBytes % Alignment == 0 && tile_words % threads_per_block == 0);
  alignas(16) __shared__ uint32_t tile[tile_words];

  // Construct the barrier explicitly: Clang rejects dynamic initialization in shared memory.
  using barrier_t = cuda::barrier<cuda::thread_scope_block>;
  alignas(barrier_t) __shared__ unsigned char storage[sizeof(barrier_t)];
  const auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    ::new (storage) barrier_t{threads_per_block};
  }
  block.sync();
  auto& bar = *cuda::std::launder(reinterpret_cast<barrier_t*>(storage));

  [[maybe_unused]] uint32_t checksum = 0;
  for (cuda::std::size_t t = blockIdx.x; t < num_tiles; t += gridDim.x)
  {
    const auto offset = t * tile_words;
    cuda::memcpy_async(block, tile, input + offset, cuda::aligned_size_t<Alignment>{TileBytes}, bar);
    bar.arrive_and_wait();

    for (int i = 0; i < tile_words; i += threads_per_block)
    {
      const auto index = i + threadIdx.x;
      if constexpr (Verify)
      {
        output[offset + index] = tile[index];
      }
      else
      {
        checksum += tile[index];
      }
    }
    // No warp may start overwriting the tile while another is still reading it.
    block.sync();
  }
  if constexpr (!Verify)
  {
    sink(checksum);
  }
}

template <int Alignment, int TileBytes>
void global_to_shared(nvbench::state& state,
                      nvbench::type_list<nvbench::enum_type<Alignment>, nvbench::enum_type<TileBytes>>)
{
  const auto bytes = state.get_int64("Bytes{io}");
  if (bytes <= 0 || bytes % TileBytes != 0)
  {
    state.skip("Expected a positive whole number of tiles.");
    return;
  }
  const auto num_tiles = static_cast<cuda::std::size_t>(bytes / TileBytes);
  const auto& kernel   = memcpy_async_kernel<Alignment, TileBytes, false>;
  int blocks_per_sm    = 0;
  NVBENCH_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads_per_block, 0));
  if (blocks_per_sm == 0)
  {
    state.skip("No resident blocks for this tile size.");
    return;
  }
  const int num_sms = state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)
  const auto resident_blocks = static_cast<cuda::std::size_t>(blocks_per_sm) * num_sms;
  const auto grid_size       = static_cast<unsigned int>((cuda::std::min) (num_tiles, resident_blocks));

  const cudaStream_t stream = state.get_cuda_stream();
  const auto policy         = thrust::cuda::par.on(stream);
  thrust::device_vector<uint32_t> input(static_cast<cuda::std::size_t>(bytes) / sizeof(uint32_t), thrust::no_init);
  thrust::sequence(policy, input.begin(), input.end(), 1u);
  const auto* src = thrust::raw_pointer_cast(input.data());

  // Check every word before timing. The measured specialization has no global output traffic.
  {
    // Zero initialization makes missing writes visible against the one-based sequence.
    thrust::device_vector<uint32_t> output(input.size());
    memcpy_async_kernel<Alignment, TileBytes, true>
      <<<grid_size, threads_per_block, 0, stream>>>(src, num_tiles, thrust::raw_pointer_cast(output.data()));
    NVBENCH_CUDA_CALL(cudaGetLastError());
    if (!thrust::equal(policy, input.begin(), input.end(), output.begin()))
    {
      state.skip("cuda::memcpy_async copied incorrect data.");
      return;
    }
  }

  state.add_element_count(num_tiles, "Copies");
  state.add_global_memory_reads<uint32_t>(input.size());
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<grid_size, threads_per_block, 0, launch.get_stream()>>>(src, num_tiles, nullptr);
  });
}

// Vary the alignment promised to memcpy_async, not the addresses of the buffers.
using alignments = nvbench::enum_type_list<4, 8, 16>;
using tile_sizes = nvbench::enum_type_list<512, 2048, 8192>;
NVBENCH_BENCH_TYPES(global_to_shared, NVBENCH_TYPE_AXES(alignments, tile_sizes))
  .set_name("base")
  .set_type_axes_names({"Alignment{ct}", "TileBytes{ct}"})
  .add_int64_power_of_two_axis("Bytes{io}", {22, 27});
