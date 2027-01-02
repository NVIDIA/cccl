//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__memcpy_async/elect_one.h>
#include <cuda/std/cstdint>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>

#include <nvbench/nvbench.cuh>

namespace
{
constexpr int iterations = 1 << 22;
constexpr int block_size = 256;

struct warp_elect_one_t
{
  [[nodiscard]] __device__ __forceinline__ bool operator()() const
  {
    return cuda::device::__warp_elect_one();
  }
};

struct block_elect_one_t
{
  [[nodiscard]] __device__ __forceinline__ bool operator()() const
  {
    return cuda::device::__block_elect_one();
  }
};

// Each iteration holds an election, and the elected thread advances its value.
template <int BlockSize, typename Elect>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES void elect_one_kernel(int num_iterations)
{
  cuda::std::uint32_t data = 12345;
  for (int i = 0; i < num_iterations; ++i)
  {
    if (Elect{}())
    {
      data = data * 1664525u + 1013904223u;
    }
  }
  sink(data);
}

template <typename Elect>
void run(nvbench::state& state)
{
  const auto& kernel = elect_one_kernel<block_size, Elect>;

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

void warp_elect_one(nvbench::state& state)
{
  run<warp_elect_one_t>(state);
}

void block_elect_one(nvbench::state& state)
{
  run<block_elect_one_t>(state);
}

NVBENCH_BENCH(warp_elect_one).set_name("warp").add_string_axis("Load", {"warp", "block", "full"});
NVBENCH_BENCH(block_elect_one).set_name("block").add_string_axis("Load", {"warp", "block", "full"});
} // namespace
