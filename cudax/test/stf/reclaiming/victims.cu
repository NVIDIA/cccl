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
 * @brief Probe the reclaim victim passes with a single allocation refusal.
 */

#include <cuda/experimental/__places/exec/green_context.cuh>
#include <cuda/experimental/__stf/allocators/uncached_allocator.cuh>
#include <cuda/experimental/__stf/stream/interfaces/slice_reduction_ops.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>

#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>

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

#if _CCCL_CTK_AT_LEAST(12, 4)
// Record the exact storage identity of one allocation. Refuse to free
// with the wrong place to catch an ordinal-only comparison.
struct track_owner : uncached_block_allocator
{
  data_place owner = data_place::invalid();
  void* allocate(backend_ctx_untyped& ctx, const data_place& place, ::std::ptrdiff_t& size, event_list& prereqs) override
  {
    owner = place;
    return ctx.get_uncached_allocator().allocate(ctx, place, size, prereqs);
  }
  void deallocate(backend_ctx_untyped& ctx, const data_place& place, event_list& prereqs, void* ptr, size_t sz) override
  {
    EXPECT(place == owner);
    ctx.get_uncached_allocator().deallocate(ctx, place, prereqs, ptr, sz);
  }
};

#endif

enum class scenario
{
  duplicate,
  shape,
  relaxed,
  mixed,
  green
};

void check(scenario mode, const data_place& place = data_place::device(0))
{
  const bool shared = mode == scenario::mixed || mode == scenario::duplicate || mode == scenario::green;
  stream_ctx ctx;
  const auto gpu = exec_place::device(0);
  int host       = 10;
  auto x         = shared ? ctx.logical_data(make_slice(&host, 1)) : ctx.logical_data(shape_of<slice<int>>(1));
  auto y         = ctx.logical_data(shape_of<slice<int>>(mode == scenario::duplicate ? 2 : 1));
  auto allocator = std::make_shared<refuse_once>();
  y.set_allocator(block_allocator_untyped(ctx, allocator));
  auto sum = std::make_shared<slice_reduction_op_sum<int>>();
  if (mode == scenario::green)
  {
#if _CCCL_CTK_AT_LEAST(12, 4)
    x.set_allocator(block_allocator_untyped(ctx, std::make_shared<track_owner>()));
    ctx.task(gpu, x.read(place))->*[](cudaStream_t, auto) {};
#else
    (void) place;
#endif
  }
  else if (shared)
  {
    ctx.task(gpu, x.read())->*[](cudaStream_t, auto) {};
  }
  else if (mode == scenario::relaxed)
  {
    ctx.host_launch(x.write())->*[](auto s) {
      s(0) = 10;
    };
    ctx.task(gpu, x.relaxed(sum))->*[](cudaStream_t stream, auto s) {
      add<<<1, 1, 0, stream>>>(s.data_handle(), 3);
    };
  }
  else
  {
    ctx.task(gpu, x.write())->*[](cudaStream_t stream, auto s) {
      store<<<1, 1, 0, stream>>>(s.data_handle(), 17);
    };
  }
  if (mode == scenario::mixed)
  {
    // X has a shared reference and replica plus a reduction contribution.
    ctx.task(gpu, x.relaxed(sum))->*[](cudaStream_t stream, auto s) {
      add<<<1, 1, 0, stream>>>(s.data_handle(), 3);
    };
  }
  cuda_safe_call(cudaDeviceSynchronize());
  ctx.task(gpu, y.write())->*[](cudaStream_t stream, auto s) {
    store<<<1, 1, 0, stream>>>(s.data_handle(), 1);
  };
  int observed = -1;
  ctx.host_launch(x.read())->*[&](auto s) {
    observed = s(0);
  };
  ctx.finalize();
  int expected = mode == scenario::shape ? 17 : ((mode == scenario::relaxed || mode == scenario::mixed) ? 13 : 10);
  EXPECT(observed == expected);
  EXPECT(allocator->attempts == 2);
}

int main()
{
  // The only shared candidate is half the requested size, forcing both passes.
  check(scenario::duplicate);
  check(scenario::shape);
  check(scenario::relaxed);
  check(scenario::mixed);
#if _CCCL_CTK_AT_LEAST(12, 4)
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

  check(scenario::green, exec_place::green_ctx(helper->get_view(0), true).affine_data_place());
#endif
}
