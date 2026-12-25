//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

//! @file
//! @brief Reconstruct a relaxed sum across distinct data places on one GPU.

#include <cuda/experimental/__stf/stream/interfaces/slice_reduction_ops.cuh>
#include <cuda/experimental/stf.cuh>

#include <cstdio>
#include <memory>
#include <optional>

using namespace cuda::experimental::stf;

#if _CCCL_CTK_AT_LEAST(12, 4)
_CCCL_KERNEL_ATTRIBUTES void store_value(int* ptr, int value)
{
  *ptr = value;
}

_CCCL_KERNEL_ATTRIBUTES void add_value(int* ptr, int value)
{
  *ptr += value;
}

void check_sum(const exec_place& gpu,
               const data_place& source,
               const data_place& target,
               std::optional<data_place> extra = std::nullopt)
{
  stream_ctx ctx;
  auto x         = ctx.logical_data(shape_of<slice<int>>(1));
  const auto sum = std::make_shared<slice_reduction_op_sum<int>>();

  // Leave stale data at the target. Only the second write contributes to the sum.
  ctx.task(gpu, x.write(target))->*[](cudaStream_t stream, auto s) {
    store_value<<<1, 1, 0, stream>>>(s.data_handle(), 17);
  };
  ctx.task(gpu, x.write(source))->*[](cudaStream_t stream, auto s) {
    store_value<<<1, 1, 0, stream>>>(s.data_handle(), 10);
  };

  // Always include one contribution on the ordinary device.
  ctx.task(gpu, x.relaxed(sum))->*[](cudaStream_t stream, auto s) {
    add_value<<<1, 1, 0, stream>>>(s.data_handle(), 3);
  };

  // Repeated contributions at the same green place must share a group.
  if (extra)
  {
    for (int i = 0; i < 2; ++i)
    {
      ctx.task(gpu, x.relaxed(*extra, sum))->*[](cudaStream_t stream, auto s) {
        add_value<<<1, 1, 0, stream>>>(s.data_handle(), 5);
      };
    }
  }

  int result = -1;
  ctx.task(gpu, x.read(target))->*[&](cudaStream_t stream, auto s) {
    cuda_safe_call(cudaMemcpyAsync(&result, s.data_handle(), sizeof(result), cudaMemcpyDeviceToHost, stream));
  };
  ctx.finalize();
  EXPECT(result == 10 + 3 + (extra ? 10 : 0));
}
#endif // _CCCL_CTK_AT_LEAST(12, 4)

int main()
{
#if _CCCL_CTK_BELOW(12, 4)
  std::fprintf(stderr, "Skipping test because green contexts require CUDA 12.4 or later.\n");
  return 0;
#else
  constexpr int partition_sms = 8;
  int sms;
  cuda_safe_call(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  if (sms < partition_sms)
  {
    std::fprintf(stderr, "Skipping test because the GPU has fewer than %d SMs.\n", partition_sms);
    return 0;
  }

  // The driver may lack green context support even when the toolkit has the API.
  std::optional<green_context_helper> helper;
  try
  {
    helper.emplace(partition_sms, 0);
  }
  catch (const cuda_exception& e)
  {
    std::fprintf(stderr, "Skipping test because green context setup failed. %s\n", e.what());
    return 0;
  }
  if (helper->get_count() == 0)
  {
    std::fprintf(stderr, "Skipping test because no green partition is available.\n");
    return 0;
  }

  const auto gpu      = exec_place::device(0);
  const auto ordinary = gpu.affine_data_place();
  const auto green    = exec_place::green_ctx(helper->get_view(0), true).affine_data_place();
  EXPECT(ordinary != green);
  EXPECT(device_ordinal(ordinary) == device_ordinal(green));

  // Copy the source to the target before adding the local contribution.
  check_sum(gpu, green, ordinary);
  // Reduce on the ordinary device before copying the sum to the green target.
  check_sum(gpu, ordinary, green);

  if (helper->get_count() >= 2)
  {
    const auto other = exec_place::green_ctx(helper->get_view(1), true).affine_data_place();
    EXPECT(other != green);

    // Exercise both map orders for the reference and the remote contributions.
    check_sum(gpu, green, ordinary, other);
    check_sum(gpu, other, ordinary, green);
    // The green target, the reference place and the ordinary device are all distinct.
    check_sum(gpu, green, other, green);
    check_sum(gpu, other, green, other);
  }
#endif // _CCCL_CTK_BELOW(12, 4)
}
