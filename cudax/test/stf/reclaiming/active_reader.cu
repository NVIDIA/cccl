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
//! @brief Reclaim must leave an active task's storage alone until release.

#include <cuda/experimental/__stf/allocators/uncached_allocator.cuh>
#include <cuda/experimental/__stf/stream/stream_ctx.cuh>

#include <cstddef>
#include <memory>
#include <thread>

using namespace cuda::experimental::stf;

struct track_free : uncached_block_allocator
{
  bool active = false;
  int frees   = 0;

  void deallocate(backend_ctx_untyped& ctx, const data_place& p, event_list& deps, void* ptr, size_t sz) override
  {
    // Fail before forwarding an unsafe free.
    EXPECT(!active);
    ++frees;
    ctx.get_uncached_allocator().deallocate(ctx, p, deps, ptr, sz);
  }
};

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

void check(bool overlap)
{
  int host = 10;
  stream_ctx ctx;
  const auto gpu = exec_place::device(0);
  auto x         = ctx.logical_data(make_slice(&host, 1));
  auto y         = ctx.logical_data(shape_of<slice<int>>(1));
  auto owner     = std::make_shared<track_free>();
  x.set_allocator(block_allocator_untyped(ctx, owner));
  auto refused = std::make_shared<refuse_once>();
  y.set_allocator(block_allocator_untyped(ctx, refused));

  auto submit = [&] {
    ctx.task(gpu, y.write())->*[](cudaStream_t, auto) {};
  };
  ctx.task(gpu, x.read(), x.read())->*[&](cudaStream_t, auto, auto) {
    if (overlap)
    {
      // Creation and join order the host accesses to the test allocator.
      owner->active = true;
      std::thread other(submit);
      other.join();
      owner->active = false;
    }
  };
  if (!overlap)
  {
    std::thread other(submit);
    other.join();
  }
  EXPECT(refused->attempts == 2);
  // After release the duplicate inputs must have dropped both pins.
  EXPECT(owner->frees == (overlap ? 0 : 1));
  ctx.finalize();
  EXPECT(owner->frees == 1);
}

int main()
{
  check(true);
  check(false);
}
