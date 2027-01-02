// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/block/block_radix_sort.cuh>

#include <cuda/__cccl_config>

#include <cstddef>

#include <cuda_runtime_api.h>
#include <device_side_benchmark.cuh>
#include <nvbench_helper.cuh>

namespace
{
template <int BlockSize>
struct benchmark_op_t
{
  template <typename Key, int Items>
  __device__ __forceinline__ void operator()(Key (&keys)[Items]) const
  {
    using block_sort = cub::BlockRadixSort<Key, BlockSize, Items>;
    __shared__ typename block_sort::TempStorage temp_storage;
    block_sort{temp_storage}.Sort(keys);
    // All threads must finish the last exchange before the next sort reuses shared storage.
    __syncthreads();
  }
};

template <typename Key, int BlockSize>
void block_radix_sort_keys(nvbench::state& state, nvbench::type_list<Key, nvbench::enum_type<BlockSize>>)
{
  constexpr int items_per_thread = 4;
  constexpr int iterations       = 128;
  using op_t                     = benchmark_op_t<BlockSize>;
  // The keys-only kernel generates a fresh tile on each iteration and consumes every sorted key.
  const auto& kernel = benchmark_kernel<items_per_thread, Key, void, op_t>;
  const int num_sms  = state.get_device().value().get_number_of_sms(); // NOLINT(bugprone-unchecked-optional-access)
  int blocks_per_sm  = 0;
  NVBENCH_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, BlockSize, 0));
  if (blocks_per_sm == 0)
  {
    state.skip("Skipping: no resident blocks for this configuration.");
    return;
  }
  const int blocks = blocks_per_sm * num_sms;

  state.add_element_count(static_cast<std::size_t>(blocks) * BlockSize * items_per_thread * iterations);
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    kernel<<<blocks, BlockSize, 0, launch.get_stream()>>>(iterations, op_t{});
  });
}

#if !defined(TUNE_T) && _CCCL_HAS_NVFP16() && _CCCL_CTK_AT_LEAST(12, 2)
#  if _CCCL_HAS_NVBF16()
using key_types = nvbench::tl::concat<fundamental_types, nvbench::type_list<__half, __nv_bfloat16>>;
#  else
using key_types = nvbench::tl::concat<fundamental_types, nvbench::type_list<__half>>;
#  endif
#else
using key_types = fundamental_types;
#endif
using block_sizes = nvbench::enum_type_list<128, 256>;

NVBENCH_BENCH_TYPES(block_radix_sort_keys, NVBENCH_TYPE_AXES(key_types, block_sizes))
  .set_name("base")
  .set_type_axes_names({"T{ct}", "BlockSize"});
} // namespace
