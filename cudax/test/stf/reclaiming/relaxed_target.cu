//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief Rebuilding a value locally must ignore stale copies in reclaimed slots.
 */

#include <cuda/experimental/__stf/allocators/uncached_allocator.cuh>
#include <cuda/experimental/__stf/stream/interfaces/slice_reduction_ops.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>

#include <cstddef>
#include <memory>

using namespace cuda::experimental::stf;

// Trigger reclaim on the first allocation of a separate datum without
// exhausting device memory. The negative size requests a retry after reclaim.
struct refuse_once : uncached_block_allocator
{
  int attempts = 0;

  void* allocate(backend_ctx_untyped& ctx, const data_place& place, ::std::ptrdiff_t& size, event_list& prereqs) override
  {
    if (++attempts == 1)
    {
      size = -size;
      return nullptr;
    }
    return ctx.get_uncached_allocator().allocate(ctx, place, size, prereqs);
  }
};

__global__ void store(int* ptr, int value)
{
  *ptr = value;
}

__global__ void add(int* ptr, int value)
{
  *ptr += value;
}

int main()
{
  stream_ctx ctx;
  const auto gpu = exec_place::device(0);
  auto x         = ctx.logical_data(shape_of<slice<int>>(1));
  auto y         = ctx.logical_data(shape_of<slice<int>>(1));
  auto sum       = ::std::make_shared<slice_reduction_op_sum<int>>();
  auto allocator = ::std::make_shared<refuse_once>();
  y.set_allocator(block_allocator_untyped(ctx, allocator));

  // The device instance precedes the host instance and becomes invalid.
  ctx.task(gpu, x.write())->*[](cudaStream_t stream, auto s) {
    store<<<1, 1, 0, stream>>>(s.data_handle(), 17);
  };
  ctx.host_launch(x.write())->*[](auto s) {
    s(0) = 10;
  };
  ctx.task(gpu, x.relaxed(sum))->*[](cudaStream_t stream, auto s) {
    add<<<1, 1, 0, stream>>>(s.data_handle(), 3);
    // Isolate target selection from the ordering of the device-to-host copy.
    cuda_safe_call(cudaStreamSynchronize(stream));
  };

  // Allocating y reclaims the invalid device instance of x. The first read
  // reuses its slot for a temporary host copy of the contribution 3.
  ctx.task(gpu, y.write())->*[](cudaStream_t stream, auto s) {
    store<<<1, 1, 0, stream>>>(s.data_handle(), 1);
  };
  int first = -1;
  ctx.host_launch(x.read())->*[&](auto s) {
    first = s(0);
  };

  // Both inputs are now local. Selecting the earlier, invalid temporary as
  // the target would add its old value 3 a second time and produce 116.
  ctx.host_launch(x.relaxed(sum))->*[](auto s) {
    s(0) += 100;
  };
  int second = -1;
  ctx.host_launch(x.read())->*[&](auto s) {
    second = s(0);
  };
  // The next ordinary lookup must still return the reconstructed instance.
  int third = -1;
  ctx.host_launch(x.read())->*[&](auto s) {
    third = s(0);
  };
  ctx.finalize();

  EXPECT(allocator->attempts == 2);
  EXPECT(first == 10 + 3);
  EXPECT(second == 10 + 3 + 100);
  EXPECT(third == second);
}
