// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/warp/warp_reduce.cuh>

#include <cuda/__cccl_config>
#include <cuda/std/__floating_point/cast.h>
#include <cuda/std/type_traits>

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>

#include <nvbench/nvbench.cuh>

#if _CCCL_HAS_NVFP16() && _CCCL_CTK_AT_LEAST(12, 2) && !defined(__CUDA_NO_HALF_OPERATORS__) \
  && !defined(__CUDA_NO_HALF2_OPERATORS__)
#  include <cuda_fp16.h>

NVBENCH_DECLARE_TYPE_STRINGS(__half2, "F16x2", "half2");
#  if _CCCL_HAS_NVBF16() && !defined(__CUDA_NO_BFLOAT16_OPERATORS__) && !defined(__CUDA_NO_BFLOAT162_OPERATORS__)
#    include <cuda_bf16.h>

NVBENCH_DECLARE_TYPE_STRINGS(__nv_bfloat162, "BF16x2", "bfloat162");
using pair_types = nvbench::type_list<__half2, __nv_bfloat162>;
#  else
using pair_types = nvbench::type_list<__half2>;
#  endif

template <typename Pair, bool Packed, int BlockSize, int Rounds>
__launch_bounds__(BlockSize) _CCCL_KERNEL_ATTRIBUTES void paired_sum_kernel()
{
  using scalar_t = decltype(Pair::x);
  using reduce_t = cub::WarpReduce<cuda::std::conditional_t<Packed, Pair, scalar_t>>;
  __shared__ typename reduce_t::TempStorage storage[BlockSize / 32][Packed ? 1 : 2];
  auto& temp        = storage[threadIdx.x / 32];
  const bool leader = threadIdx.x % 32 == 0;

  // Give both paths the same non-uniform, bounded inputs. Only lane zero carries the sum to the next round.
  uint32_t seed   = blockIdx.x * BlockSize + threadIdx.x;
  const auto bits = generate_random_data<uint32_t>(seed);
  scalar_t x      = cuda::std::__fp_cast<scalar_t>(static_cast<float>((bits >> 8) & 3u));
  scalar_t y      = cuda::std::__fp_cast<scalar_t>(static_cast<float>((bits >> 16) & 3u));

  if constexpr (Packed)
  {
    Pair data{x, y};
    for (int i = 0; i < Rounds; ++i)
    {
      const Pair sum = reduce_t{temp[0]}.Sum(data);
      data           = leader ? sum : data;
    }
    sink(data);
  }
  else
  {
    for (int i = 0; i < Rounds; ++i)
    {
      const auto sum_x = reduce_t{temp[0]}.Sum(x);
      const auto sum_y = reduce_t{temp[1]}.Sum(y);
      x                = leader ? sum_x : x;
      y                = leader ? sum_y : y;
    }
    sink(Pair{x, y});
  }
}

template <typename Pair, typename Packed>
_CCCL_HOST_API void paired_sum(nvbench::state& state, nvbench::type_list<Pair, Packed>)
{
  constexpr int block_size = 256;
  constexpr int rounds     = 128;
  // Occupancy can differ, so fix the number of warps rather than scaling it with each kernel's register use.
  const int grid_size =
    8 * state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)
  const auto& kernel = paired_sum_kernel<Pair, Packed::value, block_size, rounds>;
  // Report scalar inputs per second: each lane contributes two values per round.
  state.add_element_count(static_cast<std::size_t>(grid_size) * block_size * rounds * 2);
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<grid_size, block_size, 0, launch.get_stream()>>>();
  });
}

using packed_modes = nvbench::enum_type_list<false, true>;

NVBENCH_BENCH_TYPES(paired_sum, NVBENCH_TYPE_AXES(pair_types, packed_modes))
  .set_name("base")
  .set_type_axes_names({"Pair{ct}", "Packed{ct}"});

#endif // FP16 scalar and packed operators
