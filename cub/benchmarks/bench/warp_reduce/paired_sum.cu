// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/__cccl_config>

#if _CCCL_HAS_NVFP16() && _CCCL_HAS_NVBF16() && _CCCL_CTK_AT_LEAST(12, 2) && !defined(__CUDA_NO_HALF_OPERATORS__) \
  && !defined(__CUDA_NO_HALF2_OPERATORS__) && !defined(__CUDA_NO_BFLOAT16_OPERATORS__)                            \
  && !defined(__CUDA_NO_BFLOAT162_OPERATORS__)

#  include <cuda_bf16.h>
#  include <cuda_fp16.h>

#  include <cub/warp/warp_reduce.cuh>

#  include <cuda/std/__floating_point/cast.h>

#  include <cstddef>
#  include <cstdint>

#  include <cuda_runtime_api.h>
#  include <device_side_benchmark.cuh>

#  include <nvbench/nvbench.cuh>

NVBENCH_DECLARE_TYPE_STRINGS(__half2, "F16x2", "half2");
NVBENCH_DECLARE_TYPE_STRINGS(__nv_bfloat162, "BF16x2", "bfloat162");

template <typename Pair, int BlockSize>
struct paired_sum_op
{
  _CCCL_DEVICE_API __forceinline__ Pair operator()(Pair data) const
  {
    using reduce_t = cub::WarpReduce<Pair>;
    __shared__ typename reduce_t::TempStorage storage[BlockSize / 32];
    const Pair sum = reduce_t{storage[threadIdx.x / 32]}.Sum(data);
    // Only lane zero has a valid aggregate. All other lanes retain their input.
    return threadIdx.x % 32 == 0 ? sum : data;
  }
};

template <typename Pair, int BlockSize, int Rounds>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES void paired_sum_kernel()
{
  // Bounded, lane-varying inputs keep both components finite across all rounds.
  using scalar_t  = decltype(Pair::x);
  uint32_t seed   = (blockIdx.x * BlockSize) + threadIdx.x;
  const auto bits = generate_random_data<uint32_t>(seed);
  const auto x    = cuda::std::__fp_cast<scalar_t>(static_cast<float>((bits >> 8) & 3u));
  const auto y    = cuda::std::__fp_cast<scalar_t>(static_cast<float>((bits >> 16) & 3u));
  benchmark_loop<Rounds, false>(paired_sum_op<Pair, BlockSize>{}, Pair{x, y});
}

template <typename Pair>
_CCCL_HOST_API void paired_sum(nvbench::state& state, nvbench::type_list<Pair>)
{
  constexpr int block_size = 256;
  constexpr int rounds     = 128;
  const int grid_size =
    8 * state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)
  const auto& kernel = paired_sum_kernel<Pair, block_size, rounds>;
  // Count the two independent scalar contributions in each packed input.
  state.add_element_count(static_cast<std::size_t>(grid_size) * block_size * rounds * 2);
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<grid_size, block_size, 0, launch.get_stream()>>>();
  });
}

using pair_types = nvbench::type_list<__half2, __nv_bfloat162>;

NVBENCH_BENCH_TYPES(paired_sum, NVBENCH_TYPE_AXES(pair_types)).set_name("base").set_type_axes_names({"Pair{ct}"});

#endif // FP16 and BF16 packed sums
