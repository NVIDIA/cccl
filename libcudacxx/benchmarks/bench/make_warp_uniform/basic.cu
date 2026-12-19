//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__memcpy_async/make_warp_uniform.h>
#include <cuda/std/cstdint>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>

#include <nvbench/nvbench.cuh>

namespace
{
constexpr int iterations = 1 << 22;

// Zero at run time, but the compiler cannot know that, since the array is mutable.
__device__ cuda::std::uint32_t zeros[32];

// Adding a zero loaded from memory keeps the value identical in all threads, as `__make_warp_uniform` requires, but the
// compiler cannot prove it and has to emit the instruction.
template <typename T>
[[nodiscard]] __device__ __forceinline__ T load_zero()
{
  return zeros[threadIdx.x % 32];
}

// Dependent chain: each operation consumes the result of the previous one.
template <int BlockSize, typename T>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES void latency_kernel(int num_iterations)
{
  const T zero = load_zero<T>();
  T data       = 12345;
  for (int i = 0; i < num_iterations; ++i)
  {
    data = cuda::device::__make_warp_uniform(data + zero) * T{1664525} + T{1013904223};
  }
  sink(data);
}

// Independent operations: the input of an operation does not depend on the result of the previous one.
template <int BlockSize, typename T>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES void throughput_kernel(int num_iterations)
{
  const T zero = load_zero<T>();
  T data       = 12345;
  T sum        = 0;
  for (int i = 0; i < num_iterations; ++i)
  {
    data = data * T{1664525} + T{1013904223};
    sum += cuda::device::__make_warp_uniform(data + zero);
  }
  sink(sum);
}

constexpr int block_size = 256;

template <typename Kernel>
void run(nvbench::state& state, const Kernel& kernel)
{
  // "warp": a single warp, "block": a single block of 8 warps, "full": all SMs filled with blocks of 8 warps
  const auto load   = state.get_string("Load");
  const int threads = load == "warp" ? 32 : block_size;
  int blocks        = 1;
  if (load == "full")
  {
    const int num_SMs = state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)
    int max_blocks_per_SM = 0;
    NVBENCH_CUDA_CALL_NOEXCEPT(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_SM, kernel, block_size, 0));
    blocks = max_blocks_per_SM * num_SMs;
  }

  state.add_element_count(iterations);
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<blocks, threads, 0, launch.get_stream()>>>(iterations);
  });
}

template <typename T>
void latency(nvbench::state& state, nvbench::type_list<T>)
{
  run(state, latency_kernel<block_size, T>);
}

template <typename T>
void throughput(nvbench::state& state, nvbench::type_list<T>)
{
  run(state, throughput_kernel<block_size, T>);
}

using value_types = nvbench::type_list<nvbench::uint32_t, nvbench::uint64_t>;

NVBENCH_BENCH_TYPES(latency, NVBENCH_TYPE_AXES(value_types))
  .set_name("latency")
  .set_type_axes_names({"T{ct}"})
  .add_string_axis("Load", {"warp", "block", "full"});

NVBENCH_BENCH_TYPES(throughput, NVBENCH_TYPE_AXES(value_types))
  .set_name("throughput")
  .set_type_axes_names({"T{ct}"})
  .add_string_axis("Load", {"warp", "block", "full"});
} // namespace
