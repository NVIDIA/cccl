// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cub/warp/warp_reduce.cuh>

#include <cuda/__cccl_config>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>
#include <nvbench_helper.cuh>

// A benchmark defines PARTIAL_REDUCE() as 1 before including this header to reduce only the first ValidItems lanes of
// each warp.
#ifndef PARTIAL_REDUCE
#  define PARTIAL_REDUCE() 0
#endif // !PARTIAL_REDUCE

struct benchmark_op_t
{
#if PARTIAL_REDUCE()
  int valid_items; // passed as kernel argument, so the compiler cannot know its value
#endif // PARTIAL_REDUCE()

  template <typename T>
  _CCCL_DEVICE_API
  __forceinline__ T operator()(typename cub::WarpReduce<T>::TempStorage& temp_storage, T thread_data) const
  {
#if PARTIAL_REDUCE()
    return cub::WarpReduce<T>{temp_storage}.Reduce(thread_data, op_t{}, valid_items);
#else // PARTIAL_REDUCE()
    return cub::WarpReduce<T>{temp_storage}.Reduce(thread_data, op_t{});
#endif // PARTIAL_REDUCE()
  }
};

template <int BlockSize, int Rounds, typename Action, typename T>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES static void warp_reduce_kernel(const Action action)
{
  using temp_storage_t = typename cub::WarpReduce<T>::TempStorage;
  __shared__ temp_storage_t temp_storage[BlockSize / 32]; // one per warp
  temp_storage_t& warp_temp_storage = temp_storage[threadIdx.x / 32];

  T data = generate_per_thread_data<T>();
  for (int i = 0; i < Rounds; ++i)
  {
    data = action(warp_temp_storage, data);
  }
  sink(data);
}

// A single warp finishes the Rounds reductions of the kernel above within a few ticks of the GPU timer, so this kernel
// repeats them. The reductions are unrolled, so no loop overhead delays them, and the repetitions are a loop of their
// own, because raising Rounds increases the compile time.
template <int Rounds, int Repetitions, typename Action, typename T>
__launch_bounds__(32) _CCCL_KERNEL_ATTRIBUTES static void warp_reduce_latency_kernel(const Action action)
{
  __shared__ typename cub::WarpReduce<T>::TempStorage temp_storage;

  T data = generate_per_thread_data<T>();
#pragma unroll 1
  for (int repetition = 0; repetition < Repetitions; ++repetition)
  {
#pragma unroll
    for (int i = 0; i < Rounds; ++i)
    {
      data = action(temp_storage, data);
    }
  }
  sink(data);
}

[[nodiscard]] _CCCL_HOST_API inline benchmark_op_t make_action([[maybe_unused]] const nvbench::state& state)
{
#if PARTIAL_REDUCE()
  return benchmark_op_t{static_cast<int>(state.get_int64("ValidItems"))};
#else // PARTIAL_REDUCE()
  return benchmark_op_t{};
#endif // PARTIAL_REDUCE()
}

template <typename T>
_CCCL_HOST_API void warp_reduce(nvbench::state& state, nvbench::type_list<T>)
{
  constexpr int block_size    = 256;
  constexpr int unroll_factor = 128; // compromise between compile time and noise
  const auto& kernel          = warp_reduce_kernel<block_size, unroll_factor, benchmark_op_t, T>;
  const auto action           = make_action(state);
  const int num_SMs     = state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)
  int max_blocks_per_SM = 0;
  NVBENCH_CUDA_CALL_NOEXCEPT(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_SM, kernel, block_size, 0));
  const int grid_size = max_blocks_per_SM * num_SMs;
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<grid_size, block_size, 0, launch.get_stream()>>>(action);
  });
}

// Launches a single warp per SM, so the warps do not compete for the resources of an SM and the time is determined by
// the dependency chain of the reductions
template <typename T>
_CCCL_HOST_API void warp_reduce_latency(nvbench::state& state, nvbench::type_list<T>)
{
  constexpr int block_size    = 32;
  constexpr int unroll_factor = 128; // same as the base benchmark
  constexpr int repetitions   = 32; // makes this benchmark take about as long as the base benchmark
  const auto& kernel          = warp_reduce_latency_kernel<unroll_factor, repetitions, benchmark_op_t, T>;
  const auto action           = make_action(state);
  const int num_SMs = state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<num_SMs, block_size, 0, launch.get_stream()>>>(action);
  });
}

NVBENCH_BENCH_TYPES(warp_reduce, NVBENCH_TYPE_AXES(value_types))
  .set_name("base")
  .set_type_axes_names({"T{ct}"})
#if PARTIAL_REDUCE()
  .add_int64_axis("ValidItems", {1, 16, 31, 32})
#endif // PARTIAL_REDUCE()
  ;

NVBENCH_BENCH_TYPES(warp_reduce_latency, NVBENCH_TYPE_AXES(value_types))
  .set_name("latency")
  .set_type_axes_names({"T{ct}"})
#if PARTIAL_REDUCE()
  .add_int64_axis("ValidItems", {1, 16, 31, 32})
#endif // PARTIAL_REDUCE()
  ;
