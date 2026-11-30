// SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#include <cuda/ptx>
#include <cuda/std/type_traits>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>
#include <nvbench_helper.cuh>

struct benchmark_op_t
{
  template <typename T>
  _CCCL_DEVICE_API __forceinline__ T operator()(T thread_data) const
  {
    using WarpReduce  = cub::WarpReduce<T>;
    using TempStorage = typename WarpReduce::TempStorage;
    __shared__ TempStorage temp_storage[32];
    auto warp_id = threadIdx.x / 32;
    return WarpReduce{temp_storage[warp_id]}.Reduce(thread_data, op_t{});
  }
};

template <typename T>
_CCCL_DEVICE_API __forceinline__ T warp_reduce_seed()
{
  const auto lane = threadIdx.x % 32;
  const auto bit  = [lane]() {
    return static_cast<int>((cuda::ptx::get_sreg_clock() >> lane) & 1u);
  };
  if constexpr (::cuda::std::is_same_v<T, bool>)
  {
    return bit() != 0;
  }
  else if constexpr (::cuda::std::is_same_v<T, complex32> || ::cuda::std::is_same_v<T, complex64>)
  {
    using component = typename T::value_type;
    return T{static_cast<component>((2 * bit()) - 1), static_cast<component>((2 * bit()) - 1)};
  }
  else
  {
    return static_cast<T>((2 * bit()) - 1);
  }
}

template <typename T>
_CCCL_DEVICE_API __forceinline__ T warp_reduce_flip(T value)
{
  if constexpr (::cuda::std::is_same_v<T, bool>)
  {
    return !value;
  }
  else
  {
    return static_cast<T>(-value);
  }
}

template <int Rounds, typename T, typename Action>
_CCCL_DEVICE_API __forceinline__ T warp_reduce_rounds(T seed, Action action)
{
  const auto lane = threadIdx.x % 32;
  T data          = seed;
  T contribution  = seed;
  for (int i = 0; i < Rounds; ++i)
  {
    const T aggregate = action(data);
    // Only lane zero owns the aggregate. Other lanes reuse their seed for round two, then flip it, so every round
    // reduces inputs that differ between lanes.
    data         = lane == 0 ? aggregate : contribution;
    contribution = warp_reduce_flip(contribution);
  }
  return data;
}

template <int BlockSize, int Rounds, typename Action, typename T>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES static void warp_reduce_kernel(const Action action)
{
  // Unit-magnitude seeds keep every partial sum within [-63, 63], even for int8_t.
  sink(warp_reduce_rounds<Rounds>(warp_reduce_seed<T>(), action));
}

template <typename T>
_CCCL_HOST_API void warp_reduce(nvbench::state& state, nvbench::type_list<T>)
{
  constexpr int block_size    = 256;
  constexpr int unroll_factor = 128; // compromise between compile time and noise
  const auto& kernel          = warp_reduce_kernel<block_size, unroll_factor, benchmark_op_t, T>;
  const int num_SMs     = state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)
  const int device      = state.get_device().value().get_id(); // NOLINT(bugprone-unchecked-optional-access)
  int max_blocks_per_SM = 0;
  NVBENCH_CUDA_CALL_NOEXCEPT(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_SM, kernel, block_size, 0));
  const int grid_size = max_blocks_per_SM * num_SMs;
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<grid_size, block_size, 0, launch.get_stream()>>>(benchmark_op_t{});
  });
}

NVBENCH_BENCH_TYPES(warp_reduce, NVBENCH_TYPE_AXES(value_types)).set_name("base").set_type_axes_names({"T{ct}"});
