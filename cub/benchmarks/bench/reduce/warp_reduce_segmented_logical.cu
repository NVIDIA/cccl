// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/warp/warp_reduce.cuh>

#include <cuda/std/functional>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>

#include <nvbench/nvbench.cuh>

template <int BlockSize, int Rounds>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES static void warp_segmented_logical_kernel(int segment_size)
{
  using warp_reduce_t = cub::WarpReduce<bool>;
  using storage_t     = warp_reduce_t::TempStorage;

  __shared__ storage_t storage[BlockSize / 32];

  const auto lane     = threadIdx.x % 32;
  const auto warp     = threadIdx.x / 32;
  const auto position = lane & static_cast<unsigned int>(segment_size - 1);
  const bool is_head  = position == 0;
  const bool flag     = position == static_cast<unsigned int>(segment_size - 1);
  bool data           = generate_per_thread_data<bool>();

  for (int i = 0; i < Rounds; ++i)
  {
    warp_reduce_t reduce(storage[warp]);
    const bool aggregate = reduce.TailSegmentedReduce(data, flag, cuda::std::logical_or<>{});

    // Only segment heads have a defined aggregate.
    data = is_head ? aggregate : data;
  }

  sink(data);
}

void warp_segmented_logical(nvbench::state& state)
{
  constexpr int block_size = 256;
  constexpr int rounds     = 128;

  const auto segment_size = static_cast<int>(state.get_int64("SegmentSize"));

  const auto& kernel = warp_segmented_logical_kernel<block_size, rounds>;

  // Keep the launch configuration identical between implementations.
  const int grid_size = state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)

  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<grid_size, block_size, 0, launch.get_stream()>>>(segment_size);
  });
}

NVBENCH_BENCH(warp_segmented_logical).set_name("base").add_int64_axis("SegmentSize", {1, 4, 8, 16, 32});
