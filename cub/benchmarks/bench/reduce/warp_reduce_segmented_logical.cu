// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/warp/warp_reduce.cuh>

#include <cuda/ptx>
#include <cuda/std/cstdint>
#include <cuda/std/functional>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>
#include <nvbench_helper.cuh>

template <int BlockSize, int Rounds, bool HeadSegmented, typename ReductionOp>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES static void warp_segmented_logical_kernel(int segment_size)
{
  using warp_reduce_t = cub::WarpReduce<bool>;
  using storage_t     = typename warp_reduce_t::TempStorage;

  __shared__ storage_t storage[BlockSize / 32];

  const auto lane = threadIdx.x % 32;
  const auto warp = threadIdx.x / 32;

  const auto position = lane & static_cast<unsigned int>(segment_size - 1);

  const bool is_head = position == 0;

  const bool flag = HeadSegmented ? is_head : position == static_cast<unsigned int>(segment_size - 1);

  const uint32_t seed = cuda::ptx::get_sreg_clock() ^ (threadIdx.x * 0x9e3779b9u);

  bool data = generate_per_thread_data<bool>();

#pragma unroll 1
  for (int i = 0; i < Rounds; ++i)
  {
    warp_reduce_t reduce(storage[warp]);

    bool aggregate;

    if constexpr (HeadSegmented)
    {
      aggregate = reduce.HeadSegmentedReduce(data, flag, ReductionOp{});
    }
    else
    {
      aggregate = reduce.TailSegmentedReduce(data, flag, ReductionOp{});
    }

    // Only segment heads have a defined aggregate.
    // Perturb the inputs to avoid an idempotent recurrence.
    const bool perturbation = ((seed >> (i & 31)) & 1u) != 0;

    data = (is_head ? aggregate : data) != perturbation;
  }

  sink(data);
}

template <bool HeadSegmented, typename ReductionOp>
void run_segmented_logical(nvbench::state& state)
{
  constexpr int block_size = 256;
  constexpr int rounds     = 128;

  const auto segment_size = static_cast<int>(state.get_int64("SegmentSize"));

  const auto& kernel = warp_segmented_logical_kernel<block_size, rounds, HeadSegmented, ReductionOp>;

  // Keep the launch configuration identical between implementations.
  const int grid_size = state.get_device().value().get_number_of_sms();

  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<grid_size, block_size, 0, launch.get_stream()>>>(segment_size);
  });
}

void warp_segmented_logical(nvbench::state& state)
{
  const bool head  = state.get_int64("HeadSegmented") != 0;
  const bool is_or = state.get_int64("LogicalOr") != 0;

  if (head)
  {
    if (is_or)
    {
      run_segmented_logical<true, cuda::std::logical_or<>>(state);
    }
    else
    {
      run_segmented_logical<true, cuda::std::logical_and<>>(state);
    }
  }
  else
  {
    if (is_or)
    {
      run_segmented_logical<false, cuda::std::logical_or<>>(state);
    }
    else
    {
      run_segmented_logical<false, cuda::std::logical_and<>>(state);
    }
  }
}

NVBENCH_BENCH(warp_segmented_logical)
  .set_name("base")
  .add_int64_axis("HeadSegmented", {0, 1})
  .add_int64_axis("LogicalOr", {0, 1})
  .add_int64_axis("SegmentSize", {1, 4, 8, 16, 32});
