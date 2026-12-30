// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cub/warp/warp_reduce_broadcast.cuh>

#include <cuda/std/type_traits>

#include <cstdint>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>
#include <nvbench_helper.cuh>

template <typename T, int Width, int BlockSize, int Rounds>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES static void warp_reduce_broadcast_kernel()
{
  using WarpReduceBroadcast = cub::WarpReduceBroadcast<T, Width>;
  __shared__ typename WarpReduceBroadcast::TempStorage storage[BlockSize / Width];
  WarpReduceBroadcast reduce{storage[threadIdx.x / Width]};

  // Keep sums representable even for int8_t and give each lane two inputs to select from.
  const auto seed = generate_per_thread_data<uint32_t>();
  T first         = static_cast<T>(seed & 3u);
  T second        = static_cast<T>((seed >> 2) & 3u);
  if constexpr (detail::is_complex_v<T>)
  {
    using value_t = typename T::value_type;
    first.imag(static_cast<value_t>((seed >> 4) & 3u));
    second.imag(static_cast<value_t>((seed >> 6) & 3u));
  }
  T input = first;
  for (int i = 0; i < Rounds; ++i)
  {
    const T aggregate = reduce.Reduce(input, op_t<T>{});
    // Feeding the uniform aggregate straight back would let the compiler fold later collectives.
    input = aggregate == first ? second : first;
  }
  sink(input);
}

template <typename T, int Width>
_CCCL_HOST_API void warp_reduce_broadcast(nvbench::state& state, nvbench::type_list<T, nvbench::enum_type<Width>>)
{
  const auto& device = state.get_device().value(); // NOLINT(bugprone-unchecked-optional-access)
#if _CCCL_HAS_FLOAT128()
  if constexpr (cuda::std::is_same_v<T, __float128>)
  {
    if (device.get_ptx_version() < 1000)
    {
      state.skip("__float128 requires device code compiled for SM100 or later.");
      return;
    }
  }
#endif
  constexpr int block_size = 256;
  constexpr int rounds     = 128;
  const auto& kernel       = warp_reduce_broadcast_kernel<T, Width, block_size, rounds>;
  // Run one logical warp to measure the latency of the dependent reduction chain.
  const bool latency = state.get_string("Mode") == "latency";
  const int threads  = latency ? Width : block_size;
  int blocks         = 1;
  if (!latency)
  {
    int blocks_per_sm = 0;
    NVBENCH_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, block_size, 0));
    blocks = blocks_per_sm * device.get_number_of_sms();
  }
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<blocks, threads, 0, launch.get_stream()>>>();
  });
}

using widths = nvbench::enum_type_list<8, 32>;

NVBENCH_BENCH_TYPES(warp_reduce_broadcast, NVBENCH_TYPE_AXES(value_types, widths))
  .set_name("base")
  .set_type_axes_names({"T{ct}", "LogicalWarpThreads"})
  .add_string_axis("Mode", {"throughput", "latency"});
